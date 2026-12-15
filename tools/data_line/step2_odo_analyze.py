import numpy as np
import matplotlib.pyplot as plt
import os

def calc_speed(trajectory: np.ndarray, window_size: int = 5):
    """
    使用滑动窗口差值方法计算速度
    
    对于每个点 i，速度计算方式为：
    speed[i] = ||traj[i+window_size] - traj[i-window_size]|| / (2 * window_size)
    
    如果前后不足 window_size 个点，则速度值设为 nan
    
    Args:
        trajectory: 轨迹数组 (N, 3)，每行是 x, y, z 坐标
        window_size: 窗口大小，默认 5
    
    Returns:
        速度数组 (N,)，单位：距离单位/帧
    """
    n = trajectory.shape[0]
    speeds = np.full(n, np.nan)  # 初始化为 nan
    
    # 遍历所有可以计算速度的点
    for i in range(window_size, n - window_size):
        # 计算位移向量：后面 window_size 个点 - 前面 window_size 个点
        displacement = trajectory[i + window_size] - trajectory[i - window_size]
        
        # 计算位移距离（欧氏距离）
        distance = np.linalg.norm(displacement)
        
        # 计算速度：距离 / (window_size + window_size)
        speeds[i] = distance / (2 * window_size)
    
    return speeds


def rotation_magnitude(R_delta: np.ndarray):
    return np.arccos(
        np.clip((np.trace(R_delta) - 1) / 2.0, -1.0, 1.0)
    )


def calc_rotation_magnitude(poses: np.ndarray):
    theta_list = []
    n_margin = 5
    for k in range(n_margin, poses.shape[0]-n_margin):

        T_prev = poses[k-n_margin]
        T_curr = poses[k+n_margin]

        T_delta = np.linalg.inv(T_prev) @ T_curr
        R_delta = T_delta[:3, :3]

        theta = rotation_magnitude(R_delta)
        theta_list.append(theta)

    return theta_list


def estimate_time_offset_corr(signal1, signal2):

    s1 = np.array(signal1)
    s2 = np.array(signal2)

    s1 = (s1 - np.mean(s1)) / (np.std(s1) + 1e-8)
    s2 = (s2 - np.mean(s2)) / (np.std(s2) + 1e-8)

    plt.figure()
    plt.plot(s1, label="Signal 1")
    plt.plot(s2, label="Signal 2")
    plt.title("Signal")
    plt.xlabel("Frame")
    plt.ylabel("Value")
    plt.legend()

    corr = np.correlate(s1, s2, mode='full')
    plt.figure()
    plt.plot(corr)
    plt.title("Correlation")
    plt.xlabel("Lag")
    plt.ylabel("Value")
    plt.show()

    lag = np.argmax(corr) - (len(s2) - 1)

    return lag


if __name__ == "__main__":

    # data_root = "/home/double/Documents/wangjiang/bag_data/extract_f300"
    # scene_name = "20260415_01"
    cam_name = "mid_f"

    from global_config import data_root
    for scene_name in os.listdir(data_root):
        lidar_poses = np.load(os.path.join(data_root, scene_name, "lidar_f_poses", "lidar_f_pcd_poses.npy"))
        vo_poses = np.load(os.path.join(data_root, scene_name, cam_name + "_poses", "vo_poses.npy"))
        
        print(lidar_poses.shape)
        print(vo_poses.shape)

        # 计算旋转角度
        vo_theta_list = calc_rotation_magnitude(vo_poses)
        lidar_theta_list = calc_rotation_magnitude(lidar_poses)

        plt.plot(vo_theta_list, label="VO Theta")
        plt.plot(lidar_theta_list, label="LO Theta")
        plt.title("Rotation Magnitude")
        plt.xlabel("Frame")
        plt.ylabel("Theta (rad)")
        plt.legend()
        plt.show()

        # 计算时间偏移
        time_offset = estimate_time_offset_corr(vo_theta_list, lidar_theta_list)
        print(time_offset)




