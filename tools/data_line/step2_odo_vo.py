# coding=utf-8
import cv2
import numpy as np
import os
from typing import Tuple, Optional, List
from tqdm import tqdm


class VisualOdometry:
    """
    视觉里程计实现类
    
    使用 ORB 特征检测器进行特征提取和匹配，通过 Essential Matrix 估计相机运动。
    支持单目视觉里程计，可以处理连续帧之间的位姿估计。
    """
    
    def __init__(self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray = None):
        """
        初始化视觉里程计
        
        Args:
            camera_matrix: 相机内参矩阵 (3x3)
            dist_coeffs: 畸变系数 (可选)
        """
        self.K = camera_matrix
        self.D = dist_coeffs if dist_coeffs is not None else np.zeros((5, 1))
        
        # ORB 特征检测器配置
        self.orb = cv2.ORB_create(
            nfeatures=2000,        # 最大特征点数量
            scaleFactor=1.2,       # 金字塔缩放因子
            nlevels=8,             # 金字塔层数
            edgeThreshold=31,      # 边缘阈值
            firstLevel=0,          # 第一层
            WTA_K=2,               # 用于生成定向描述子的点对数量
            scoreType=cv2.ORB_HARRIS_SCORE,  # 评分类型
            patchSize=31,          # 描述子窗口大小
            fastThreshold=20       # FAST 角点检测阈值
        )
        
        # 暴力匹配器
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
        # 存储上一帧的特征
        self.prev_kp = None
        self.prev_des = None
        self.prev_img = None
        
        # 当前位姿 (世界坐标系到相机坐标系的变换)
        self.pose = np.eye(4)
        
        # 跟踪状态
        self.tracking_lost = False
        self.lost_count = 0
        
    def detect_and_describe(self, img: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """
        检测特征点并计算描述子
        
        Args:
            img: 输入图像 (灰度图或彩色图)
        
        Returns:
            kp: 特征点列表
            des: 描述子矩阵
        """
        # 转换为灰度图
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        # 检测特征点并计算描述子
        kp, des = self.orb.detectAndCompute(gray, None)
        
        return kp, des
    
    def match_features(self, des1: np.ndarray, des2: np.ndarray) -> List[cv2.DMatch]:
        """
        匹配两帧图像的描述子
        
        Args:
            des1: 前一帧描述子
            des2: 当前帧描述子
        
        Returns:
            matches: 匹配结果列表
        """
        # 使用暴力匹配
        matches = self.bf.match(des1, des2)
        
        # 按匹配距离排序
        matches = sorted(matches, key=lambda x: x.distance)
        
        return matches
    
    def estimate_motion(self, kp1: List[cv2.KeyPoint], kp2: List[cv2.KeyPoint], 
                        matches: List[cv2.DMatch], ratio: float = 0.75) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        通过匹配点估计相机运动
        
        Args:
            kp1: 前一帧特征点
            kp2: 当前帧特征点
            matches: 匹配结果
            ratio: RANSAC 内点比例阈值
        
        Returns:
            R: 旋转矩阵 (3x3)
            t: 平移向量 (3x1)
            若估计失败返回 None
        """
        if len(matches) < 8:
            return None
        
        # 提取匹配的关键点坐标
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        # 使用 RANSAC 估计 Essential Matrix
        E, mask = cv2.findEssentialMat(
            pts1, pts2, self.K, 
            method=cv2.RANSAC, 
            prob=0.999, 
            threshold=1.0
        )
        
        if E is None:
            return None
        
        # 从 Essential Matrix 恢复位姿
        _, R, t, mask = cv2.recoverPose(E, pts1, pts2, self.K)
        
        # 检查内点数量
        inlier_ratio = np.sum(mask) / len(mask)
        if inlier_ratio < ratio:
            return None
        
        return R, t
    
    def update(self, img: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        更新视觉里程计，处理新图像帧
        
        Args:
            img: 当前帧图像
        
        Returns:
            pose: 当前相机位姿 (4x4 变换矩阵)
            success: 是否成功估计位姿
        """
        # 检测当前帧特征
        curr_kp, curr_des = self.detect_and_describe(img)
        
        if len(curr_kp) < 50:
            self.tracking_lost = True
            self.lost_count += 1
            return self.pose, False
        
        # 如果是第一帧，初始化
        if self.prev_kp is None:
            self.prev_kp = curr_kp
            self.prev_des = curr_des
            self.prev_img = img
            return self.pose, True
        
        # 匹配特征
        matches = self.match_features(self.prev_des, curr_des)
        
        if len(matches) < 8:
            self.tracking_lost = True
            self.lost_count += 1
            return self.pose, False
        
        # 估计运动
        result = self.estimate_motion(self.prev_kp, curr_kp, matches)
        
        if result is None:
            self.tracking_lost = True
            self.lost_count += 1
            return self.pose, False
        
        R, t = result
        
        # 更新位姿
        # 构建变换矩阵
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.flatten()
        
        # 更新当前位姿 (累积变换)
        self.pose = self.pose @ T
        
        # 更新前一帧数据
        self.prev_kp = curr_kp
        self.prev_des = curr_des
        self.prev_img = img
        
        self.tracking_lost = False
        self.lost_count = 0
        
        return self.pose, True
    
    def reset(self):
        """重置视觉里程计状态"""
        self.prev_kp = None
        self.prev_des = None
        self.prev_img = None
        self.pose = np.eye(4)
        self.tracking_lost = False
        self.lost_count = 0
    
    def get_pose(self) -> np.ndarray:
        """获取当前位姿"""
        return self.pose
    
    def is_tracking_lost(self) -> bool:
        """检查跟踪是否丢失"""
        return self.tracking_lost


def load_camera_calibration(calib_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    从 YAML 文件加载相机标定参数
    
    Args:
        calib_path: 标定文件路径 (.yml)
    
    Returns:
        K: 相机内参矩阵
        D: 畸变系数
    """
    if not os.path.exists(calib_path):
        raise FileNotFoundError(f"Calibration file not found: {calib_path}")
    
    fs = cv2.FileStorage(calib_path, cv2.FILE_STORAGE_READ)
    K = fs.getNode("K").mat()
    D = fs.getNode("D").mat()
    fs.release()
    
    return K, D



def visualize_trajectory(trajectory: np.ndarray):
    """
    可视化视觉里程计轨迹
    
    Args:
        trajectory: 轨迹数据，形状为 (N, 3)，每行是 x, y, z 坐标
    """

    import matplotlib
    matplotlib.use('TkAgg')  # 使用 TkAgg 后端以支持交互式显示
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 8))
    
    # 2D 俯视图 (X-Z平面)
    ax1 = fig.add_subplot(121)
    ax1.plot(trajectory[:, 0], trajectory[:, 2], '-b', linewidth=2, label='VO Trajectory')
    ax1.plot(trajectory[0, 0], trajectory[0, 2], 'go', markersize=8, label='Start')
    ax1.plot(trajectory[-1, 0], trajectory[-1, 2], 'ro', markersize=8, label='End')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Z (m)')
    ax1.set_title('2D Top View (X-Z Plane)')
    ax1.grid(True)
    ax1.legend()
    ax1.axis('equal')
    
    # 3D 轨迹图
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot(trajectory[:, 0], trajectory[:, 2], trajectory[:, 1], '-b', linewidth=2, label='VO Trajectory')
    ax2.plot(trajectory[0, 0], trajectory[0, 2], trajectory[0, 1], 'go', markersize=8, label='Start')
    ax2.plot(trajectory[-1, 0], trajectory[-1, 2], trajectory[-1, 1], 'ro', markersize=8, label='End')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Z (m)')
    ax2.set_zlabel('Y (m)')
    ax2.set_title('3D Trajectory')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()


def main():
    """示例：使用视觉里程计"""
    # 示例相机内参 (需根据实际标定结果修改)
    K = np.array([
        [300, 0, 320],
        [0, 300, 176],
        [0, 0, 1]
    ], dtype=np.float32)
    
    D = np.zeros((5, 1), dtype=np.float32)
    
    # 创建 VO 对象
    vo = VisualOdometry(K, D)
    
    # data_root = "/home/double/Documents/wangjiang/bag_data/extract_f300"
    # scene_name = "20260415_01"

    from global_config import data_root
    for scene_name in os.listdir(data_root):
        cam_name = "mid_f"
        pose_save_dir = os.path.join(data_root, scene_name, cam_name + "_poses")
        pose_save_path = os.path.join(pose_save_dir, "vo_poses.npy")
        os.makedirs(pose_save_dir, exist_ok=True)

        image_dir = os.path.join(data_root, scene_name, cam_name)
        image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))])
        
        poses = []
        for img_file in tqdm(image_files, desc="Processing images"):
            img_path = os.path.join(image_dir, img_file)
            img = cv2.imread(img_path)
            
            pose, success = vo.update(img)
            poses.append(pose)
            
            if not success:
                print(f"Frame {len(poses)}: Tracking lost")
        
        # 保存轨迹
        trajectory = np.array([pose[:3, 3] for pose in poses])
        np.save(pose_save_path, poses)

        visualize_trajectory(trajectory)


if __name__ == "__main__":
    main()
