import os
import json
import copy
import numpy as np
from shapely.geometry import LineString, Polygon, MultiLineString, Point

from utils_bev import BEVConverter
from utils_file import load_poses, get_img_files, get_pcd_files
from utils_calib import CalibManager


def load_line_labels(label_json, top_view_param_json):
    with open(top_view_param_json, "r") as f:
        top_view_param = json.load(f)
    resolution = top_view_param["resolution"]
    bounds = (top_view_param["bounds"]["min_x"], top_view_param["bounds"]["max_x"], 
              top_view_param["bounds"]["min_y"], top_view_param["bounds"]["max_y"])

    with open(label_json, "r") as f:
        line_data = json.load(f)
    
    line_shapes = []
    for line_item in line_data["shapes"]:
        line_points = np.array(line_item["points"])
        line_points_world = BEVConverter.pixel_to_world_coords(
            line_points, bounds=bounds, resolution=resolution)
        line_label = line_item["label"]
        line_shapes.append({"points": line_points_world, "label": line_label})
        
    return line_shapes


def rotation_to_quaternion(rotation_matrix):
    """
    将旋转矩阵转换为四元数（标准舒尔勒算法，无奇异值）
    
    参数:
        rotation_matrix: 3x3 旋转矩阵，shape为(3, 3)
    
    返回:
        四元数，shape为(4,): [w, x, y, z]
        格式：w为实部，x,y,z为虚部
    """
    # 输入校验
    assert rotation_matrix.shape == (3, 3), "旋转矩阵必须是3x3矩阵"
    
    # 提取旋转矩阵元素
    R = rotation_matrix
    r00, r01, r02 = R[0, 0], R[0, 1], R[0, 2]
    r10, r11, r12 = R[1, 0], R[1, 1], R[1, 2]
    r20, r21, r22 = R[2, 0], R[2, 1], R[2, 2]
    
    # 计算四元数四个分量的平方（用于判断最大值，避免数值不稳定）
    tr = r00 + r11 + r22  # 矩阵迹
    w_sq = 1 + tr
    x_sq = 1 + r00 - r11 - r22
    y_sq = 1 - r00 + r11 - r22
    z_sq = 1 - r00 - r11 + r22
    
    # 找到最大的分量，优先计算（避免除以0/数值不稳定）
    max_sq = max(w_sq, x_sq, y_sq, z_sq)
    
    if max_sq == w_sq:
        # 以w为最大分量计算
        w = np.sqrt(w_sq) * 0.5
        x = (r21 - r12) / (4 * w)
        y = (r02 - r20) / (4 * w)
        z = (r10 - r01) / (4 * w)
        
    elif max_sq == x_sq:
        # 以x为最大分量计算
        x = np.sqrt(x_sq) * 0.5
        w = (r21 - r12) / (4 * x)
        y = (r01 + r10) / (4 * x)
        z = (r02 + r20) / (4 * x)
        
    elif max_sq == y_sq:
        # 以y为最大分量计算
        y = np.sqrt(y_sq) * 0.5
        w = (r02 - r20) / (4 * y)
        x = (r01 + r10) / (4 * y)
        z = (r12 + r21) / (4 * y)
        
    else:
        # 以z为最大分量计算
        z = np.sqrt(z_sq) * 0.5
        w = (r10 - r01) / (4 * z)
        x = (r02 + r20) / (4 * z)
        y = (r12 + r21) / (4 * z)
    
    # 组装四元数 [w, x, y, z]
    quat = np.array([w, x, y, z], dtype=np.float64)
    return quat




def smooth_value(values, method='moving_average', window_size=5):
    """
    对值序列进行平滑处理
    
    参数:
        values: 原始z坐标序列，shape为(N,)或(N, 1)
        method: 平滑方法，可选 'moving_average', 'gaussian', 'median'
        window_size: 平滑窗口大小，应为奇数
    
    返回:
        平滑后的z坐标序列
    """
    values = np.asarray(values).flatten()
    n = len(values)
    
    if n <= window_size:
        return values
    
    # 确保窗口大小为奇数
    if window_size % 2 == 0:
        window_size += 1
    
    # 边缘填充（镜像填充以减少边界效应）
    pad_width = window_size // 2
    values_padded = np.pad(values, pad_width, mode='reflect')
    
    if method == 'moving_average':
        # 移动平均滤波
        smoothed = np.convolve(values_padded, np.ones(window_size)/window_size, mode='valid')
    
    elif method == 'gaussian':
        # 高斯滤波
        from scipy.ndimage import gaussian_filter1d
        sigma = window_size / 6  # 经验值，约为窗口大小的1/6
        smoothed = gaussian_filter1d(values, sigma=sigma)
    
    elif method == 'median':
        # 中值滤波
        from scipy.ndimage import median_filter
        smoothed = median_filter(values, size=window_size)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return smoothed

def get_line_z(line_shapes, poses, calib_manager):
    trajs = []
    for pose in poses:
        trajs.append(pose[:3, 3])
    trajs = np.array(trajs)
    # lidar_height = 1.136
    lidar_height = calib_manager.get_transform("lidar_f2base_link")[2, 3]
    print(f"lidar_height: {lidar_height}")
    
    for line in line_shapes:
        line_points_2d = line["points"]
        line_points_3d = np.column_stack([line_points_2d, np.zeros(len(line_points_2d))])

        for line_p in line_points_3d:
            close_traj_idx = np.argmin(np.linalg.norm(trajs[:, :2] - line_p[:2], axis=1))
            line_p_z = trajs[close_traj_idx, 2]
            line_p[2] = line_p_z - lidar_height

        line["points"] = line_points_3d
    
    return line_shapes



def load_cam_info(scene_out_dir, cams, calib_manager):
    cams_info = dict()
    for cam_name in cams:
        img_dir = os.path.join(scene_out_dir, cam_name)
        img_files = get_img_files(img_dir)
        img_files.sort()
        cams_info[cam_name] = {
            "img_files": img_files,
            "extrinsics": calib_manager.get_transform(f"lidar_f2{cam_name}"),
            "intrinsics": calib_manager.get_intrinsics()
        }
    return cams_info


def visualize_line_3d(line_shapes, global_map_pcd_path, poses):
    """可视化3D线段"""
    import open3d as o3d
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="vis", width=1280, height=720)

    # 可视化轨迹
    traj_list = []
    for pose in poses:
        traj_list.append(pose[:3, 3])
    traj_list = np.array(traj_list)
    traj_pcd = o3d.geometry.PointCloud()
    traj_pcd.points = o3d.utility.Vector3dVector(traj_list)
    traj_pcd.colors = o3d.utility.Vector3dVector(np.ones((len(traj_list), 3)) * [0, 0, 1])
    vis.add_geometry(traj_pcd)
    
    # # 可视化车道线
    z_offset = 0.3  # 抬高显示
    for line in line_shapes:
        line_points = line["points"]
        line_points[:, 2] += z_offset  # 抬高
        line_pcd = o3d.geometry.PointCloud()
        line_pcd.points = o3d.utility.Vector3dVector(line_points)
        vis.add_geometry(line_pcd)

    # 可视化全局地图
    global_map_pcd = o3d.io.read_point_cloud(global_map_pcd_path)
    global_map_pcd_points = np.array(global_map_pcd.points)
    global_map_pcd.points = o3d.utility.Vector3dVector(global_map_pcd_points)
    vis.add_geometry(global_map_pcd)

    vis.run()
    vis.destroy_window()


def visualize_each_frame(train_infos, root_dir):
    import open3d as o3d
    import cv2

    for info in train_infos[::10]:
        pcd_fpath = info["pcd_fpath"]
        pcd_path = os.path.join(root_dir, pcd_fpath)
        pcd = o3d.io.read_point_cloud(pcd_path)

        img_fpath = info["cams"]["pinhole_forward_mid"]["img_fpath"]
        img_path = os.path.join(root_dir, img_fpath)
        img = cv2.imread(img_path)
        ih, iw, _ = img.shape
        R = info["cams"]["pinhole_forward_mid"]["extrinsics"][:3, :3]
        T = info["cams"]["pinhole_forward_mid"]["extrinsics"][:3, 3].reshape(3, 1)
        K = info["cams"]["pinhole_forward_mid"]["intrinsics"]

        pts_xyz = np.array(pcd.points)
        pts_cam = np.dot(R, pts_xyz.T) + T # (3, N)
        points_proj = np.dot(K, pts_cam).T # (N, 3)
        points_proj = points_proj[points_proj[:, 2] > 0, :]
        points_proj = points_proj / points_proj[:, 2:3] # (N, 3)
        u = points_proj[:, 0].astype(np.int32)
        v = points_proj[:, 1].astype(np.int32)
        valid_mask = (u >= 0) & (u < iw) & (v >= 0) & (v < ih)
        img[v[valid_mask], u[valid_mask]] = (0, 255, 0)

        line_points = info["map_geom"][0] + info["map_geom"][1]
        line_points = np.concatenate(line_points, axis=0)
        line_points_cam = np.dot(R, line_points.T) + T # (3, N)
        line_points_proj = np.dot(K, line_points_cam).T # (N, 3)
        line_points_proj = line_points_proj[line_points_proj[:, 2] > 0, :]
        line_points_proj = line_points_proj / line_points_proj[:, 2:3] # (N, 3)
        line_u = line_points_proj[:, 0].astype(np.int32)
        line_v = line_points_proj[:, 1].astype(np.int32)
        line_valid_mask = (line_u >= 0) & (line_u < iw) & (line_v >= 0) & (line_v < ih)
        for i in range(len(line_valid_mask)):
            if line_valid_mask[i]:
                cv2.circle(img, (line_u[i], line_v[i]), 3, (0, 0, 255), -1)

        cv2.imshow(f"img", img)
        cv2.waitKey(0)
    
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="vis", width=1280, height=720)

        for line_arr in info["map_geom"][0]:
            line_pcd = o3d.geometry.PointCloud()
            line_pcd.points = o3d.utility.Vector3dVector(line_arr)
            line_pcd.colors = o3d.utility.Vector3dVector(np.ones((len(line_arr), 3)) * [0, 0, 1])
            vis.add_geometry(line_pcd)
        
        for line_arr in info["map_geom"][1]:
            line_pcd = o3d.geometry.PointCloud()
            line_pcd.points = o3d.utility.Vector3dVector(line_arr)
            line_pcd.colors = o3d.utility.Vector3dVector(np.ones((len(line_arr), 3)) * [1, 0, 0])
            vis.add_geometry(line_pcd)
        
        vis.add_geometry(pcd)

        vis.run()
        vis.destroy_window()


class LabelGenerator:
    def __init__(self, root_dir, scene_name, line_shapes, poses, bev_scope, calib_manager,
                 min_line_length=0.5, bound_min_dist=0.5):
        self.root_dir = root_dir
        self.scene_name = scene_name
        self.line_shapes = line_shapes
        self.poses = poses
        self.bev_scope = bev_scope
        self.calib_manager = calib_manager
        self.min_line_length = min_line_length  # 最小线段长度阈值
        self.bound_min_dist = bound_min_dist    # 边界线最小距离阈值

    def _get_roi_polygon(self, pose):
        """根据自车位姿计算ROI区域（全局坐标系）"""
        # 自车坐标系下的BEV区域顶点
        min_x, max_x = self.bev_scope['min_x'], self.bev_scope['max_x']
        min_y, max_y = self.bev_scope['min_y'], self.bev_scope['max_y']
        
        # 自车坐标系下的矩形顶点（按顺序），增加z=0维度
        corners_local = np.array([
            [min_x, min_y, 0],
            [max_x, min_y, 0],
            [max_x, max_y, 0],
            [min_x, max_y, 0]
        ])
        
        # 转换为齐次坐标
        corners_local_hom = np.column_stack([corners_local, np.ones(4)])
        
        # 使用4x4变换矩阵直接转换到全局坐标系
        corners_global_hom = (pose @ corners_local_hom.T).T
        
        # 提取x,y坐标
        corners_global = corners_global_hom[:, :2]
        
        # 创建Shapely多边形
        roi_polygon = Polygon(corners_global)
        return roi_polygon
    
    def _is_boundary_line(self, label):
        """判断是否为边界线（根据标签名）"""
        boundary_keywords = ['boundary', '边界', 'bound']
        return any(keyword.lower() in label.lower() for keyword in boundary_keywords)
    
    def generate_label_pipeline(self):
        lines = self.extract_lines()
        pass
    
    def get_map_geom(self, lines, pose):
        cls_id_map = {
            "center": 0,
            "boundary": 1,
        }
        map_geom = {
            0: [],
            1: [],
        }
        track_ids = {
            0: dict(),
            1: dict(),
        }
        for line in lines:
            line_label = line["label"]
            if line_label not in cls_id_map:
                print(f"line_label: {line_label} not in cls_id_map")
                continue
            points = line["points"]
            points = np.column_stack([points, np.ones(len(points))]) # 齐次坐标
            pose_global2local = np.linalg.inv(pose)
            points_3d_local = (pose_global2local @ points.T).T[:, :3]
            points_3d_local[:, 2] = smooth_value(points_3d_local[:, 2])

            track_ids[cls_id_map[line_label]].update({len(map_geom[cls_id_map[line_label]]): line["track_id"]})
            map_geom[cls_id_map[line_label]].append(points_3d_local)
        return map_geom, track_ids

    def get_cams_info(self, cam_info_all, idx, cams_map):
        cam_info = dict()
        for cam_name, map_name in cams_map.items():
            img_path = cam_info_all[cam_name]["img_files"][idx]
            rela_path = os.path.relpath(img_path, self.root_dir)
            cam_info[map_name] = {
                "extrinsics": cam_info_all[cam_name]["extrinsics"],
                "intrinsics": cam_info_all[cam_name]["intrinsics"],
                "img_fpath": rela_path
            }
        return cam_info
        

    def generate_train_pkl(self, lines, cam_info_all, cams_map, pcd_files):
        train_infos = []
        track_infos = {"sample_ids": [], 
                       "instance_ids": []}
        lidar2ego = self.calib_manager.get_transform("lidar_f2base_link")
        for idx, line in enumerate(lines):
            pose = self.poses[idx]
            map_geom, track_ids = self.get_map_geom(line["lines"], pose)
            cam_info = self.get_cams_info(cam_info_all, idx, cams_map)
            pcd_fpath = os.path.relpath(pcd_files[idx], self.root_dir)

            token = f"{self.scene_name}_{idx}"
            info = {
                "token": token, 
                "scene_name": self.scene_name,
                "cams": cam_info, 
                "map_geom": map_geom, 
                "lidar_path": pcd_fpath,
                "location": self.scene_name,
                "lidar2ego_rotation": rotation_to_quaternion(lidar2ego[:3, :3]),
                "lidar2ego_translation": lidar2ego[:3, 3],
                "e2g_rotation": rotation_to_quaternion(pose[:3, :3]),
                "e2g_translation": pose[:3, 3],
                "sample_idx": idx,
                "prev": idx - 1 if idx > 0 else -1,
                "next": idx + 1 if idx < len(lines) - 1 else -1,
            }
            track_infos["sample_ids"].append(idx)
            track_infos["instance_ids"].append(track_ids)

            train_infos.append(info)
        
        return train_infos, {self.scene_name: track_infos}
    
    @staticmethod
    def convert_to_base_frame(train_infos, calib_manager):
        """由于在激光雷达坐标系生成的点云和标签，需要转换为自车坐标系"""
        lidar2ego = calib_manager.get_transform("lidar_f2base_link")
        train_infos_new = []
        for info in train_infos:
            new_info = copy.deepcopy(info)

            map_geom = new_info["map_geom"]
            for cls_id, points_list in map_geom.items():
                new_points_list = []
                for points_arr in points_list:
                    points_arr = np.column_stack([points_arr, np.ones(len(points_arr))]) # 齐次坐标
                    points_arr = (lidar2ego @ points_arr.T).T[:, :3]
                    new_points_list.append(points_arr)
                map_geom[cls_id] = new_points_list
            new_info["map_geom"] = map_geom

            cam_info = new_info["cams"]
            for cam_name, cam in cam_info.items():
                cam["extrinsics"] = cam["extrinsics"] @ np.linalg.inv(lidar2ego)

            train_infos_new.append(new_info)

        return train_infos_new

    def extract_lines(self):
        """逐帧ROI线段提取主流程"""
        num_frames = len(self.poses)
        all_frame_results = []
        
        for frame_idx in range(num_frames):
            # 获取当前帧位姿
            pose = self.poses[frame_idx]
            
            # 计算ROI区域
            roi_polygon = self._get_roi_polygon(pose)
            
            # 获取自车位置（用于距离计算）
            ego_pos = np.array([pose[0, 3], pose[1, 3]])
            
            list_line = []  # 存储有效线段
            list_id = []    # 存储新索引到原始instance_id的映射
            
            for instance_id, line_shape in enumerate(self.line_shapes):
                line_points = line_shape['points']
                line_label = line_shape['label']
                
                # 创建Shapely LineString
                line = LineString(line_points)
                
                # 计算线段与ROI的交集
                intersection = line.intersection(roi_polygon)
                
                if intersection.is_empty:
                    continue
                
                # 处理交集结果
                if isinstance(intersection, MultiLineString):
                    # MultiLineString：选择最长的线段
                    max_length = 0
                    max_line = None
                    for geom in intersection.geoms:
                        length = geom.length
                        if length > max_length:
                            max_length = length
                            max_line = geom
                    
                    if max_length < self.min_line_length:
                        continue
                    
                    intersect_line = max_line
                elif isinstance(intersection, LineString):
                    # LineString：直接检查长度
                    if intersection.length < self.min_line_length:
                        continue
                    
                    intersect_line = intersection
                else:
                    # 点或空，跳过
                    continue
                
                # 检查是否为边界线且距离过近
                filtered = False
                if self._is_boundary_line(line_label):
                    # 计算线段到自车的距离
                    line_dist = intersect_line.distance(Point(ego_pos))
                    if line_dist < self.bound_min_dist:
                        filtered = True
                
                # 记录有效线段
                list_line.append({
                    'points': np.array(intersect_line.coords),
                    'label': line_label,
                    'track_id': instance_id,
                    'filtered': filtered
                })
                list_id.append(instance_id)
            
            all_frame_results.append({
                'frame_idx': frame_idx,
                'lines': list_line,
            })
        
        return all_frame_results


def main():
    from global_config import data_root, calib_dir
    scenes = os.listdir(data_root)
    scenes.sort()
    for scene_name in scenes:
        scene_out_dir = os.path.join(data_root, scene_name)
        if not os.path.isdir(scene_out_dir):
            continue
        pcd_dir = os.path.join(scene_out_dir, "lidar_f_pcd")
        label_smooth_json = os.path.join(scene_out_dir, "global_map/top_view_0.05m_smooth.json")
        top_view_param_json = os.path.join(scene_out_dir, "global_map/top_view_0.05m_param.json")
        poses_path = os.path.join(scene_out_dir, "lidar_f_poses/lidar_f_pcd_poses.npy")

        calib_manager = CalibManager(calib_dir)

        bev_scope = {
            "min_x": -10,
            "max_x": 30,
            "min_y": -10,
            "max_y": 10,
        }

        # 加载位姿
        poses = load_poses(poses_path)

        # 获取线标签
        line_shapes = load_line_labels(label_smooth_json, top_view_param_json)
        line_shapes = get_line_z(line_shapes, poses, calib_manager)
        # # visualize line in 3d
        # global_map_pcd_path = os.path.join(scene_out_dir, "global_map/global_map.pcd")
        # visualize_line_3d(line_shapes, global_map_pcd_path, poses)

        # 加载图像信息
        cams_map = {
            "mid_lf" : "pinhole_forward_left",
            "mid_f"   : "pinhole_forward_mid",
            "mid_rf": "pinhole_forward_right",
            "mid_lb" : "pinhole_backward_left",
            "mid_b": "pinhole_backward_mid",
            "mid_rb": "pinhole_backward_right",
        }
        cam_info = load_cam_info(scene_out_dir, cams_map.keys(), calib_manager)

        # 加载点云信息
        pcd_files = get_pcd_files(pcd_dir)
        
        # 生成标签
        label_generator = LabelGenerator(data_root, scene_name, line_shapes, poses, bev_scope, calib_manager)
        lines = label_generator.extract_lines()
        train_infos, track_infos = label_generator.generate_train_pkl(lines, cam_info, cams_map, pcd_files)
        # visualize_each_frame(train_infos, data_root)

        # 标签坐标转换到车体坐标系
        train_infos = LabelGenerator.convert_to_base_frame(train_infos, calib_manager)
        
        import pickle
        pickle_save_path = os.path.join(scene_out_dir,f"{scene_name}_train_infos.pkl")
        pickle.dump(train_infos, open(pickle_save_path, "wb"))
        packle_gt_track_save_path = os.path.join(scene_out_dir, f"{scene_name}_train_infos_gt_tracks.pkl")
        pickle.dump(track_infos, open(packle_gt_track_save_path, "wb"))
        
        print(f"标签生成完成, save to {pickle_save_path}")


if __name__ == "__main__":
    main()