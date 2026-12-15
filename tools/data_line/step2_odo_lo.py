
import numpy as np
import os
from tqdm import tqdm
import open3d as o3d


def load_point_cloud(file_path: str) -> np.ndarray:
    """
    高效加载点云文件
    
    Args:
        file_path: 点云文件路径 (.txt)
    
    Returns:
        points: 点云数据 (N, 4) - x, y, z, intensity
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Point cloud file not found: {file_path}")
    
    # 使用更快的读取方式
    try:
        # 尝试使用内存映射方式（对于大文件更高效）
        points = np.genfromtxt(file_path, dtype=np.float32)
    except:
        # 备用方案
        points = np.loadtxt(file_path, dtype=np.float32)
    
    return points



def visualize_trajectory(trajectory: np.ndarray):
    """
    可视化激光里程计轨迹
    
    Args:
        trajectory: 轨迹数据，形状为 (N, 4, 4) 或 (N, 3)
    """
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    # 提取位置信息
    if trajectory.ndim == 3:
        # 从 4x4 变换矩阵提取平移部分
        positions = trajectory[:, :3, 3]
    else:
        positions = trajectory
    
    fig = plt.figure(figsize=(12, 8))
    
    # 2D 俯视图 (X-Y平面)
    ax1 = fig.add_subplot(121)
    ax1.plot(positions[:, 0], positions[:, 1], '-b', linewidth=2, label='LO Trajectory')
    ax1.plot(positions[0, 0], positions[0, 1], 'go', markersize=8, label='Start')
    ax1.plot(positions[-1, 0], positions[-1, 1], 'ro', markersize=8, label='End')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('2D Top View (X-Y Plane)')
    ax1.grid(True)
    ax1.legend()
    ax1.axis('equal')
    
    # 3D 轨迹图
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot(positions[:, 0], positions[:, 1], positions[:, 2], '-b', linewidth=2, label='LO Trajectory')
    ax2.plot(positions[0, 0], positions[0, 1], positions[0, 2], 'go', markersize=8, label='Start')
    ax2.plot(positions[-1, 0], positions[-1, 1], positions[-1, 2], 'ro', markersize=8, label='End')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_zlabel('Z (m)')
    ax2.set_title('3D Trajectory')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()


def main():
    # data_root = "/home/double/Documents/wangjiang/bag_data/extract_f300"
    from global_config import data_root
    # scene_name = "20260420_scene1"
    for scene_name in os.listdir(data_root):
        print(f"running {scene_name}")
        point_cloud_dir = f"{data_root}/{scene_name}/lidar_f"
        pcd_save_dir = f"{data_root}/{scene_name}/lidar_f_pcd"
        pose_save_dir = f"{data_root}/{scene_name}/lidar_f_poses"
        os.makedirs(pcd_save_dir, exist_ok=True)

        # 1. convert to pcd format
        point_cloud_files = sorted([f for f in os.listdir(point_cloud_dir) if f.endswith('.txt')])    
        for pc_file in tqdm(point_cloud_files, desc="convert txt to pcd"):  # 处理前300帧
            pc_path = os.path.join(point_cloud_dir, pc_file)
            points_np = load_point_cloud(pc_path)
            points_pcd = o3d.geometry.PointCloud()
            points_pcd.points = o3d.utility.Vector3dVector(points_np[:, :3])

            o3d.io.write_point_cloud(os.path.join(pcd_save_dir, pc_file.replace(".txt", ".pcd")), points_pcd)
        
        # 2. run kiss_icp_pipeline
        cmd = f"/home/double/miniconda3/envs/workspace/bin/kiss_icp_pipeline -v '{pcd_save_dir}' "
        os.system(cmd)

        # 3. copy results to pose_save_dir
        os.makedirs(pose_save_dir, exist_ok=True)
        print(f"copy lidar vo results to {pose_save_dir}")
        os.system(f"cp -r results/latest/* '{pose_save_dir}'")
        
        # 4. visualize trajectory
        # traj_path = "results/latest/lidar_f_pcd_poses.npy"
        # traj = np.load(traj_path)
        # visualize_trajectory(traj)

        print(f"remove lidar vo results directory")
        os.system(f"rm results -r")


if __name__ == "__main__":
    main()