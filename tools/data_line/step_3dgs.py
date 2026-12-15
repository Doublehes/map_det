import open3d as o3d
import numpy as np
import os
import cv2
import json
import argparse
import copy

from utils_bev import BEVConverter
from step3_get_global_points_map import visualize_point_cloud
from step5_line_smooth import BSplineSmoother
from utils_calib import CalibManager
from step_label_gen_from_3dgs import load_poses_7d, load_cam_info
from step6_label_gen import load_line_labels, LabelGenerator, visualize_line_3d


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
            line_p[2] = line_p_z

        line["points"] = line_points_3d
    
    return line_shapes


def get_points_map(scene_out_dir, args):
    out_map_dir = os.path.join(scene_out_dir, "global_map")
    os.makedirs(out_map_dir, exist_ok=True)
    
    points_path = os.path.join(scene_out_dir, "init_gaussians.ply")
    global_map = o3d.io.read_point_cloud(points_path)

    # 4. 生成俯视图
    print(f"\n开始生成俯视图...")
    top_view_img, bounds = BEVConverter.pointcloud_to_bev(global_map, resolution=args.top_view_resolution)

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

def line_smooth(scene_out_dir):
    label_json = os.path.join(scene_out_dir, "global_map/top_view_0.05m.json")
    label_smooth_json = os.path.join(scene_out_dir, "global_map/top_view_0.05m_smooth.json")
    with open(label_json, "r") as f:
        label_data = json.load(f)
    
    new_label = copy.deepcopy(label_data)
    new_label["shapes"] = []
    smoother = BSplineSmoother(degree=3, interval_pixel=20.0)

    for item in label_data["shapes"]:
        new_item = copy.deepcopy(item)

        points = np.array(item["points"]) # (N, 2)
        smoothed_points = smoother.smooth(points)
        
        new_item["points"] = smoothed_points.tolist()
        new_label["shapes"].append(new_item)
    
    print(f"save smoothed label to {label_smooth_json}")
    with open(label_smooth_json, "w") as f:
        json.dump(new_label, f, indent=4)


def label_gen(scene_out_dir, scene_name):
    label_smooth_json = os.path.join(scene_out_dir, "global_map/top_view_0.05m_smooth.json")
    top_view_param_json = os.path.join(scene_out_dir, "global_map/top_view_0.05m_param.json")
    poses_path = os.path.join(scene_out_dir, "poses.txt")
    calib_dir = os.path.join(scene_out_dir, "calibration")

    calib_manager = CalibManager(calib_dir)

    bev_scope = {
        "min_x": -10,
        "max_x": 30,
        "min_y": -10,
        "max_y": 10,
    }

    # 加载位姿
    poses = load_poses_7d(poses_path)

    # 获取线标签
    line_shapes = load_line_labels(label_smooth_json, top_view_param_json)
    line_shapes = get_line_z(line_shapes, poses, calib_manager)
    # # # # visualize line in 3d
    # global_map_pcd_path = os.path.join(scene_out_dir, "init_gaussians.ply")
    # visualize_line_3d(line_shapes, global_map_pcd_path, poses)

    # 加载图像信息
    cams_map = {
        "mid_lf" : "pinhole_forward_left",
        "mid_f"   : "pinhole_forward_mid",
        "mid_rf": "pinhole_forward_right",
    }
    cam_info = load_cam_info(scene_out_dir, cams_map.keys(), calib_manager)

    
    # 生成标签
    label_generator = LabelGenerator(scene_out_dir, scene_name, line_shapes, poses, bev_scope, calib_manager)
    lines = label_generator.extract_lines()
    pcd_files = [os.path.join(scene_out_dir, f"{scene_name}_lidar_f_pcd/{scene_name}_lidar_f_pcd_{i}.pcd") for i in range(len(poses))]
    train_infos, track_infos = label_generator.generate_train_pkl(lines, cam_info, cams_map, pcd_files)

    # 标签坐标转换到车体坐标系
    # train_infos = LabelGenerator.convert_to_base_frame(train_infos, calib_manager)
    
    import pickle
    pickle_save_path = os.path.join(scene_out_dir,f"{scene_name}_train_infos.pkl")
    pickle.dump(train_infos, open(pickle_save_path, "wb"))
    packle_gt_track_save_path = os.path.join(scene_out_dir, f"{scene_name}_train_infos_gt_tracks.pkl")
    pickle.dump(track_infos, open(packle_gt_track_save_path, "wb"))
    
    print(f"标签生成完成, save to {pickle_save_path}")

def main():
    
    parser = argparse.ArgumentParser(description="拼接点云数据生成全局地图")

    parser.add_argument("--voxel_size", "-v", type=float, default=0.02,
                        help="体素降采样大小 (例如 0.1 表示 10cm，默认不降采样)")
    parser.add_argument("--visualize", "--show", action="store_true",
                        help="拼接完成后显示点云地图")
    parser.add_argument("--point_size", type=float, default=2.0,
                        help="可视化时点的大小 (默认: 2.0)")
    parser.add_argument("--top_view_resolution", "-t", type=float, default=0.05,
                        help="俯视图分辨率（单位：米，默认0.1米）")
    
    args = parser.parse_args()

    scene_name = "gs_data1"
    scene_out_dir = "/home/double/Documents/wangjiang/data_line/3dgs/gs_data"

    # step3: 生成全局点云地图
    # get_points_map(scene_out_dir, args)

    # step4: labeling

    # step5: line smooth
    # line_smooth(scene_out_dir)

    # step6: label generate
    label_gen(scene_out_dir, scene_name)
    


    


if __name__ == "__main__":
    main()