import numpy as np
from pathlib import Path
import glob



def load_poses_npy(pose_path):
    """加载 .npy 格式的位姿数据 (N, 4, 4)"""
    poses = np.load(pose_path)
    if poses.ndim == 3 and poses.shape[1:] == (4, 4):
        return poses
    raise ValueError(f"位姿格式错误: 期望 (N, 4, 4), 实际 {poses.shape}")


def load_poses_kitti(pose_path):
    """加载 KITTI 格式的位姿文件 (每行 12 个数字，3x4 矩阵)"""
    poses = []
    with open(pose_path, 'r') as f:
        for line in f:
            values = list(map(float, line.strip().split()))
            if len(values) == 12:
                # 3x4 矩阵 -> 4x4 齐次变换矩阵
                pose_3x4 = np.array(values).reshape(3, 4)
                pose_4x4 = np.eye(4)
                pose_4x4[:3, :] = pose_3x4
                poses.append(pose_4x4)
            elif len(values) == 16:
                poses.append(np.array(values).reshape(4, 4))
    return np.array(poses)


def load_poses_tum(pose_path):
    import open3d as o3d
    """加载 TUM 格式的位姿文件 (timestamp x y z qx qy qz qw)"""
    poses = []
    with open(pose_path, 'r') as f:
        for line in f:
            values = list(map(float, line.strip().split()))
            if len(values) == 8:
                # TUM 格式: timestamp x y z qx qy qz qw
                x, y, z = values[1:4]
                qx, qy, qz, qw = values[4:8]
                
                # 四元数转旋转矩阵
                R = o3d.geometry.get_rotation_matrix_from_quaternion([qx, qy, qz, qw])
                
                pose = np.eye(4)
                pose[:3, :3] = R
                pose[:3, 3] = [x, y, z]
                poses.append(pose)
    return np.array(poses)


def load_poses(pose_path):
    """自动识别并加载位姿文件"""
    pose_path = Path(pose_path)
    
    if not pose_path.exists():
        raise FileNotFoundError(f"位姿文件不存在: {pose_path}")
    
    suffix = pose_path.suffix.lower()
    
    if suffix == '.npy':
        return load_poses_npy(pose_path)
    elif suffix == '.txt':
        with open(pose_path, 'r') as f:
            first_line = f.readline().strip()
            values = first_line.split()
            
        if len(values) == 12:
            print("检测到 KITTI 格式位姿文件")
            return load_poses_kitti(pose_path)
        elif len(values) == 16:
            print("检测到 KITTI 4x4 格式位姿文件")
            return load_poses_kitti(pose_path)
        elif len(values) == 8:
            print("检测到 TUM 格式位姿文件")
            return load_poses_tum(pose_path)
        else:
            raise ValueError(f"无法识别的位姿格式，每行 {len(values)} 个值")
    else:
        raise ValueError(f"不支持的位姿文件格式: {suffix}")


def get_pcd_files(points_dir):
    """获取点云文件夹中的所有 .pcd 文件，并按文件名排序"""
    points_dir = Path(points_dir)
    
    if not points_dir.exists():
        raise FileNotFoundError(f"点云文件夹不存在: {points_dir}")
    
    pcd_files = sorted(glob.glob(str(points_dir / "*.pcd")))
    
    if len(pcd_files) == 0:
        raise ValueError(f"在 {points_dir} 中没有找到 .pcd 文件")
    
    print(f"找到 {len(pcd_files)} 个点云文件")
    return pcd_files

def get_img_files(img_dir):
    """获取图像文件夹中的所有 .jpg 文件，并按文件名排序"""
    img_dir = Path(img_dir)
    
    if not img_dir.exists():
        raise FileNotFoundError(f"图像文件夹不存在: {img_dir}")
    
    img_files = sorted(glob.glob(str(img_dir / "*.jpg")))
    
    if len(img_files) == 0:
        raise ValueError(f"在 {img_dir} 中没有找到 .jpg 文件")
    
    print(f"找到 {len(img_files)} 个图像文件")
    return img_files