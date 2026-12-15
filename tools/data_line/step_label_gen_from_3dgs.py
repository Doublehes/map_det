import os
import glob
import numpy as np
import copy
from scipy.spatial.transform import Rotation

from utils_bev import BEVConverter
from utils_calib import CalibManager


def load_poses_7d(pose_path):
    """加载 tx_ty_tz_qw_qx_qy_qz 格式的位姿文件，返回 (N, 4, 4) 数组"""
    poses = []
    with open(pose_path, 'r') as f:
        for line in f:
            values = list(map(float, line.strip().split()))
            if len(values) != 7:
                raise ValueError(f"每行应有7个值 (tx ty tz qw qx qy qz)，实际 {len(values)} 个")
            tx, ty, tz, qw, qx, qy, qz = values
            R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()  # scipy 用 [qx, qy, qz, qw] 顺序
            pose = np.eye(4)
            pose[:3, :3] = R
            pose[:3, 3] = [tx, ty, tz]
            poses.append(pose)
    return np.array(poses)


def get_img_files_png(img_dir):
    """获取图像文件夹中的所有 .png 文件，并按文件名排序"""
    from pathlib import Path
    img_dir = Path(img_dir)
    if not img_dir.exists():
        raise FileNotFoundError(f"图像文件夹不存在: {img_dir}")
    img_files = sorted(glob.glob(str(img_dir / "*.png")))
    if len(img_files) == 0:
        raise ValueError(f"在 {img_dir} 中没有找到 .png 文件")
    return img_files


def generate_virtual_center_line(x_min=0.0, x_max=30.0, y=0.0, z=0.0, num_points=100):
    """生成虚拟中心线 (x: x_min~x_max, y=0, z=0)"""
    x_points = np.linspace(x_min, x_max, num_points)
    points = np.column_stack([x_points, np.full(num_points, y), np.full(num_points, z)])
    return [{"points": points, "label": "center"}]


def rotation_to_quaternion(rotation_matrix):
    """将旋转矩阵转换为四元数 [w, x, y, z]"""
    assert rotation_matrix.shape == (3, 3), "旋转矩阵必须是3x3矩阵"
    R = rotation_matrix
    r00, r01, r02 = R[0, 0], R[0, 1], R[0, 2]
    r10, r11, r12 = R[1, 0], R[1, 1], R[1, 2]
    r20, r21, r22 = R[2, 0], R[2, 1], R[2, 2]

    tr = r00 + r11 + r22
    w_sq = 1 + tr
    x_sq = 1 + r00 - r11 - r22
    y_sq = 1 - r00 + r11 - r22
    z_sq = 1 - r00 - r11 + r22

    max_sq = max(w_sq, x_sq, y_sq, z_sq)

    if max_sq == w_sq:
        w = np.sqrt(w_sq) * 0.5
        x = (r21 - r12) / (4 * w)
        y = (r02 - r20) / (4 * w)
        z = (r10 - r01) / (4 * w)
    elif max_sq == x_sq:
        x = np.sqrt(x_sq) * 0.5
        w = (r21 - r12) / (4 * x)
        y = (r01 + r10) / (4 * x)
        z = (r02 + r20) / (4 * x)
    elif max_sq == y_sq:
        y = np.sqrt(y_sq) * 0.5
        w = (r02 - r20) / (4 * y)
        x = (r01 + r10) / (4 * y)
        z = (r12 + r21) / (4 * y)
    else:
        z = np.sqrt(z_sq) * 0.5
        w = (r10 - r01) / (4 * z)
        x = (r02 + r20) / (4 * z)
        y = (r12 + r21) / (4 * z)

    return np.array([w, x, y, z], dtype=np.float64)


def smooth_value(values, method='moving_average', window_size=5):
    """对值序列进行平滑处理"""
    values = np.asarray(values).flatten()
    n = len(values)
    if n <= window_size:
        return values
    if window_size % 2 == 0:
        window_size += 1
    pad_width = window_size // 2
    values_padded = np.pad(values, pad_width, mode='reflect')
    if method == 'moving_average':
        smoothed = np.convolve(values_padded, np.ones(window_size)/window_size, mode='valid')
    else:
        smoothed = values
    return smoothed


def load_cam_info(scene_out_dir, cams, calib_manager):
    """加载相机图像文件和标定信息"""
    cams_info = dict()
    for cam_name in cams:
        img_dir = os.path.join(scene_out_dir, cam_name)
        img_files = get_img_files_png(img_dir)
        img_files.sort()
        cams_info[cam_name] = {
            "img_files": img_files,
            "extrinsics": np.linalg.inv(calib_manager.get_transform(f"{cam_name}2base_link")),
            "intrinsics": calib_manager.get_intrinsics()
        }
    return cams_info


class LabelGenerator:
    def __init__(self, root_dir, scene_name, line_shapes, poses, bev_scope, calib_manager):
        self.root_dir = root_dir
        self.scene_name = scene_name
        self.line_shapes = line_shapes
        self.poses = poses
        self.bev_scope = bev_scope
        self.calib_manager = calib_manager

    def _get_roi_polygon(self, pose):
        """根据自车位姿计算ROI区域（全局坐标系）"""
        from shapely.geometry import Polygon
        min_x, max_x = self.bev_scope['min_x'], self.bev_scope['max_x']
        min_y, max_y = self.bev_scope['min_y'], self.bev_scope['max_y']
        corners_local = np.array([
            [min_x, min_y, 0],
            [max_x, min_y, 0],
            [max_x, max_y, 0],
            [min_x, max_y, 0]
        ])
        corners_local_hom = np.column_stack([corners_local, np.ones(4)])
        corners_global_hom = (pose @ corners_local_hom.T).T
        corners_global = corners_global_hom[:, :2]
        return Polygon(corners_global)

    def get_map_geom(self, lines, pose):
        """将全局坐标系的线段转换为自车局部坐标系"""
        cls_id_map = {"center": 0, "boundary": 1}
        map_geom = {0: [], 1: []}
        track_ids = {0: dict(), 1: dict()}
        pose_global2local = np.linalg.inv(pose)
        for line in lines:
            line_label = line["label"]
            if line_label not in cls_id_map:
                continue
            points = line["points"]
            if points.shape[1] == 2:
                points = np.column_stack([points, np.zeros(len(points))])
            points = np.column_stack([points, np.ones(len(points))])
            points_3d_local = (pose_global2local @ points.T).T[:, :3]
            points_3d_local[:, 2] = smooth_value(points_3d_local[:, 2])
            track_ids[cls_id_map[line_label]].update({len(map_geom[cls_id_map[line_label]]): line.get("track_id", 0)})
            map_geom[cls_id_map[line_label]].append(points_3d_local)
        return map_geom, track_ids

    def get_cams_info(self, cam_info_all, idx, cams_map):
        """获取单帧的相机信息"""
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

    def generate_train_pkl(self, lines, cam_info_all, cams_map):
        """生成训练 pkl 数据"""
        from shapely.geometry import LineString, MultiLineString, Point
        import math

        train_infos = []
        track_infos = {"sample_ids": [], "instance_ids": []}
        lidar2ego = self.calib_manager.get_transform("lidar_f2base_link")

        num_frames = len(self.poses)
        for frame_idx in range(num_frames):
            pose = self.poses[frame_idx]
            ego_pos = np.array([pose[0, 3], pose[1, 3]])
            roi_polygon = self._get_roi_polygon(pose)

            list_line = []
            for instance_id, line_shape in enumerate(lines):
                line_points = line_shape['points']
                line_label = line_shape['label']
                line = LineString(line_points[:, :2] if line_points.shape[1] >= 2 else line_points)
                intersection = line.intersection(roi_polygon)
                if intersection.is_empty:
                    continue
                if isinstance(intersection, MultiLineString):
                    max_length = 0
                    max_line = None
                    for geom in intersection.geoms:
                        if geom.length > max_length:
                            max_length = geom.length
                            max_line = geom
                    if max_line is None or max_length < 0.5:
                        continue
                    intersect_line = max_line
                elif isinstance(intersection, LineString):
                    if intersection.length < 0.5:
                        continue
                    intersect_line = intersection
                else:
                    continue
                list_line.append({
                    'points': np.array(intersect_line.coords),
                    'label': line_label,
                    'track_id': instance_id,
                    'filtered': False
                })

            map_geom, track_ids = self.get_map_geom(list_line, pose)
            cam_info = self.get_cams_info(cam_info_all, frame_idx, cams_map)

            token = f"{self.scene_name}_{frame_idx}"
            info = {
                "token": token,
                "scene_name": self.scene_name,
                "cams": cam_info,
                "map_geom": map_geom,
                "location": self.scene_name,
                "lidar2ego_rotation": rotation_to_quaternion(lidar2ego[:3, :3]),
                "lidar2ego_translation": lidar2ego[:3, 3],
                "e2g_rotation": rotation_to_quaternion(pose[:3, :3]),
                "e2g_translation": pose[:3, 3],
                "sample_idx": frame_idx,
                "prev": frame_idx - 1 if frame_idx > 0 else -1,
                "next": frame_idx + 1 if frame_idx < num_frames - 1 else -1,
            }
            track_infos["sample_ids"].append(frame_idx)
            track_infos["instance_ids"].append(track_ids)
            train_infos.append(info)

        return train_infos, {self.scene_name: track_infos}

    @staticmethod
    def convert_to_base_frame(train_infos, calib_manager):
        """将标签坐标从激光雷达坐标系转换为自车坐标系"""
        lidar2ego = calib_manager.get_transform("lidar_f2base_link")
        train_infos_new = []
        for info in train_infos:
            new_info = copy.deepcopy(info)
            map_geom = new_info["map_geom"]
            for cls_id, points_list in map_geom.items():
                new_points_list = []
                for points_arr in points_list:
                    points_arr = np.column_stack([points_arr, np.ones(len(points_arr))])
                    points_arr = (lidar2ego @ points_arr.T).T[:, :3]
                    
                    print(f"use virtual line -----------")
                    points_arr = generate_virtual_center_line(z=-2, num_points=20)[0]["points"]
                    
                    new_points_list.append(points_arr)
                map_geom[cls_id] = new_points_list
            new_info["map_geom"] = map_geom

            cam_info = new_info["cams"]
            for cam_name, cam in cam_info.items():
                cam["extrinsics"] = cam["extrinsics"] @ np.linalg.inv(lidar2ego)

            train_infos_new.append(new_info)
        return train_infos_new




def main():
    data_dir = "/home/double/Documents/wangjiang/data_line/3dgs/x30_loop"
    scene_name = "x30_loop"
    calib_dir = os.path.join(data_dir, "calibration")
    poses_path = os.path.join(data_dir, "poses.txt")

    calib_manager = CalibManager(calib_dir)

    bev_scope = {
        "min_x": -10,
        "max_x": 40,
        "min_y": -10,
        "max_y": 10,
    }

    poses = load_poses_7d(poses_path)
    print(f"加载位姿: {len(poses)} 帧")

    line_shapes = generate_virtual_center_line(x_min=0.0, x_max=200.0, y=0.0, z=0.0, num_points=100)
    print(f"生成虚拟中心线: {len(line_shapes[0]['points'])} 个点")

    cams_map = {
        "mid_f": "pinhole_forward_mid",
        "mid_lf": "pinhole_forward_left",
        "mid_rf": "pinhole_forward_right",
    }
    cam_info = load_cam_info(data_dir, cams_map.keys(), calib_manager)

    label_generator = LabelGenerator(data_dir, scene_name, line_shapes, poses, bev_scope, calib_manager)
    lines = [{"points": ls["points"], "label": ls["label"], "track_id": 0} for ls in line_shapes]
    train_infos, track_infos = label_generator.generate_train_pkl(lines, cam_info, cams_map)

    train_infos = LabelGenerator.convert_to_base_frame(train_infos, calib_manager)

    import pickle
    pickle_save_path = os.path.join(data_dir, f"{scene_name}_train_infos.pkl")
    pickle.dump(train_infos, open(pickle_save_path, "wb"))
    track_save_path = os.path.join(data_dir, f"{scene_name}_train_infos_gt_tracks.pkl")
    pickle.dump(track_infos, open(track_save_path, "wb"))

    print(f"标签生成完成, save to {pickle_save_path}")
    print(f"共 {len(train_infos)} 帧")


if __name__ == "__main__":
    main()
