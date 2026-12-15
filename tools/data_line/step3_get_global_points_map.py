import open3d as o3d
import numpy as np
import os
import cv2
import json
import argparse
from pathlib import Path
import glob
from tqdm import tqdm

from utils_bev import BEVConverter
from utils_file import load_poses, get_pcd_files, get_img_files



def get_calib(path):
    fs = cv2.FileStorage(path, cv2.FileStorage_READ)
    R  = fs.getNode(f"R").mat()
    T  = fs.getNode(f"T").mat()
    ih = 352
    iw = 640
    vf = 300
    return R, T, vf, int(ih), int(iw)


def transform_point_cloud(pcd, pose):
    """使用位姿变换点云到全局坐标系"""
    return pcd.transform(pose)


def merge_point_clouds(points_dir, pose_path, calib_path=None, img_f_dir=None, voxel_size=None, every_k_points=1):
    """
    将所有点云拼接成全局地图
    
    参数:
        points_dir: 点云文件夹路径
        pose_path: 位姿文件路径 (.npy 或 .txt)
        output_path: 输出文件路径 (默认: global_map.pcd)
        voxel_size: 体素降采样大小 (None 表示不降采样)
        every_k_points: 每 k 帧处理一帧 (用于快速预览)
    """
    
    print(f"加载位姿文件: {pose_path}")
    poses = load_poses(pose_path)
    print(f"加载了 {len(poses)} 帧位姿")
    
    pcd_files = get_pcd_files(points_dir)
    
    if len(poses) != len(pcd_files):
        assert len(poses) == len(pcd_files), "位姿数量与点云数量不匹配"

    if calib_path is not None and img_f_dir is not None:
        print(f"加载标定文件: {calib_path}")
        R, T, vf, ih, iw = get_calib(calib_path)
        print(f"加载图像文件夹: {img_f_dir}")
        img_files = get_img_files(img_f_dir)

        assert len(img_files) == len(pcd_files), "图像文件数量与位姿数量不匹配"
    
    global_map = o3d.geometry.PointCloud()
    
    for i, (pcd_file, pose, img_file) in tqdm(enumerate(zip(pcd_files, poses, img_files)), desc="点云拼接", total=len(pcd_files)): 
        if i % every_k_points != 0:
            continue
        # if i > 200:
        #     break
            
        pcd = o3d.io.read_point_cloud(pcd_file)
        
        if len(pcd.points) == 0:
            print(f"警告: {pcd_file} 是空点云")
            continue
        
        img = cv2.imread(img_file)
        pcd = build_pcd_with_image_color(np.asarray(pcd.points), img, R, T, vf, iw, ih, show_proj=False)
        
        pcd_transformed = transform_point_cloud(pcd, pose)
        global_map += pcd_transformed
    
    print(f"\n原始全局点云数量: {len(global_map.points)} 点")
    
    if voxel_size is not None and voxel_size > 0:
        print(f"进行体素降采样，体素大小: {voxel_size}")
        global_map = global_map.voxel_down_sample(voxel_size)
        print(f"降采样后点云数量: {len(global_map.points)} 点")
    
    return global_map, poses


def visualize_point_cloud(pcd, window_title="点云地图", point_size=2.0):
    """使用 Open3D 可视化点云"""
    if len(pcd.points) == 0:
        print("警告: 点云为空，无法可视化")
        return
    
    print("\n正在打开可视化窗口...")
    print("操作说明:")
    print("  - 鼠标左键: 旋转视角")
    print("  - 鼠标右键: 平移视角")
    print("  - 滚轮: 缩放")
    print("  - H 键: 显示/隐藏帮助信息")
    print("  - Q 键或 Esc 键: 关闭窗口")
    
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_title, width=1280, height=720)
    vis.add_geometry(pcd)

    # 添加坐标系
    vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=10.0))
    
    
    ctrl = vis.get_view_control()
    # ctrl.set_zoom(0.8)
    
    vis.run()
    vis.destroy_window()


def build_pcd_with_image_color(pts_xyz, image, R, T, vf, iw, ih, show_proj=True):
    """Build point cloud with colors from image at projected locations."""

    pts_cam = np.dot(R, pts_xyz.T) + T # (3, N)
    K = np.array([[vf, 0, iw // 2], [0, vf, ih // 2], [0, 0, 1]])
    proj = np.dot(K, pts_cam).T # (N, 3)

    if show_proj:
        # 2D projection
        points_proj = proj
        points_proj = points_proj[points_proj[:, 2] > 0, :]
        points_proj = points_proj / points_proj[:, 2:3] # (N, 3)

        u = points_proj[:, 0].astype(np.int32)
        v = points_proj[:, 1].astype(np.int32)
        valid_mask = (u >= 0) & (u < iw) & (v >= 0) & (v < ih)

        img = image.copy()
        img[v[valid_mask], u[valid_mask]] = (0, 255, 0)
        cv2.imshow(f"img", img)
        cv2.waitKey(0)

    n_pts = len(pts_xyz)
    colors = np.zeros((n_pts, 3), dtype=np.float32)
    
    select_ids = []
    for i in range(n_pts):
        if proj[i, 2] > 0:
            u = int(proj[i, 0] / proj[i, 2])
            v = int(proj[i, 1] / proj[i, 2])
            if 0 <= u < iw and 0 <= v < ih:
                color_i = image[v, u].astype(np.float32) / 255.0
                colors[i] = color_i[::-1] # BGR -> RGB
                select_ids.append(i)
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_xyz[select_ids])
    pcd.colors = o3d.utility.Vector3dVector(colors[select_ids])
    
    return pcd


def visualize_each_frame(pcd_dir, img_f_dir, calib_path, show_proj=True, show_3d=True):
    R, T, vf, ih, iw = get_calib(calib_path)

    pcd_names = os.listdir(pcd_dir)
    pcd_names.sort()

    for pcd_name in pcd_names:
        pcd_file = os.path.join(pcd_dir, pcd_name)
        img_file = os.path.join(img_f_dir, pcd_name.replace(".pcd", ".jpg"))
        img_raw = cv2.imread(img_file)
        pcd = o3d.io.read_point_cloud(pcd_file)

        pcd_with_color = build_pcd_with_image_color(np.asarray(pcd.points), img_raw, R, T, vf, iw, ih, show_proj=show_proj)
        if show_3d:
            visualize_point_cloud(pcd_with_color, window_title=f"Frame {pcd_name.split('.')[0]}")



def main():
    
    parser = argparse.ArgumentParser(description="拼接点云数据生成全局地图")

    parser.add_argument("--voxel_size", "-v", type=float, default=0.02,
                        help="体素降采样大小 (例如 0.1 表示 10cm，默认不降采样)")
    parser.add_argument("--every_k", "-k", type=int, default=1,
                        help="每 k 帧处理一帧 (用于快速预览，默认 1 处理所有帧)")
    parser.add_argument("--visualize", "--show", action="store_true",
                        help="拼接完成后显示点云地图")
    parser.add_argument("--point_size", type=float, default=2.0,
                        help="可视化时点的大小 (默认: 2.0)")
    parser.add_argument("--top_view_resolution", "-t", type=float, default=0.05,
                        help="俯视图分辨率（单位：米，默认0.1米）")
    
    args = parser.parse_args()

    from global_config import data_root, calib_dir
    calib_path = f"{calib_dir}/lidar2camera/water/mid_f.yml"
    scenes = os.listdir(data_root)
    scenes.sort()
    for scene_name in scenes:
        scene_out_dir = os.path.join(data_root, scene_name)

        img_f_dir = os.path.join(scene_out_dir, "mid_f")
        pcd_dir = os.path.join(scene_out_dir, "lidar_f_pcd")
        pose_file = os.path.join(scene_out_dir, "lidar_f_poses/lidar_f_pcd_poses.npy")
        out_map_dir = os.path.join(scene_out_dir, "global_map")
        os.makedirs(out_map_dir, exist_ok=True)
        
        # 1. 可视化每一帧的点云, 确认标定参数是否正确
        # print("\n开始可视化每一帧的点云...")
        # visualize_each_frame(pcd_dir, img_f_dir, calib_path, show_proj=True, show_3d=False)
        # exit(-1)
        
        # 2. 拼接点云
        print("\n开始拼接点云...")
        global_map, poses = merge_point_clouds(
            points_dir=pcd_dir,
            pose_path=pose_file,
            calib_path=calib_path,
            img_f_dir=img_f_dir,
            voxel_size=args.voxel_size,
            every_k_points=args.every_k
        )
        traj_list = []
        for pose in poses:
            traj_list.append(pose[:3, 3])
        
        print(f"\n全局地图生成完成!")
        print(f"总点数: {len(global_map.points)}")
        print(f"边界框: {global_map.get_axis_aligned_bounding_box()}")

        # 3. 保存全局地图点云
        output_path = os.path.join(out_map_dir, "global_map.pcd")
        o3d.io.write_point_cloud(output_path, global_map)

        # 4. 生成俯视图
        print(f"\n开始生成俯视图...")
        top_view_img, bounds = BEVConverter.pointcloud_to_bev(global_map, resolution=args.top_view_resolution)
        traj_uv = BEVConverter.world_coords_to_pixel(np.array(traj_list)[:, :2], bounds, args.top_view_resolution)
        traj_uv = traj_uv[(traj_uv[:, 0] > 0) & (traj_uv[:, 1] > 0)]
        for i, uv in enumerate(traj_uv):
            if i % 20 == 0:
                cv2.circle(top_view_img, (int(uv[0]), int(uv[1])), 4, (255, 0, 0), -1)
                cv2.putText(top_view_img, f"{i}", (int(uv[0]), int(uv[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        # 5. 保存俯视图
        print(f"\n开始保存俯视图...")
        if top_view_img is not None:
            top_view_path = os.path.join(out_map_dir, f"top_view_{args.top_view_resolution}m.png")
            # OpenCV使用BGR格式，需要转换
            cv2.imwrite(top_view_path, cv2.cvtColor(top_view_img, cv2.COLOR_RGB2BGR))
            top_view_params = {
                "resolution": args.top_view_resolution,
                "bounds": {
                    "min_x": bounds[0],
                    "max_x": bounds[1],
                    "min_y": bounds[2],
                    "max_y": bounds[3]
                }
            }
            with open(os.path.join(out_map_dir, f"top_view_{args.top_view_resolution}m_param.json"), "w") as f:
                json.dump(top_view_params, f, indent=4)

            print(f"俯视图已保存到: {top_view_path}")
            print(f"俯视图边界: X [{bounds[0]:.2f}, {bounds[1]:.2f}], Y [{bounds[2]:.2f}, {bounds[3]:.2f}]")

        if args.visualize:
            visualize_point_cloud(global_map, window_title="全局点云地图", point_size=args.point_size)
    


if __name__ == "__main__":
    main()