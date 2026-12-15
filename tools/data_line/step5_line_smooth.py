import os
import json
import numpy as np
import copy
from scipy import interpolate
from shapely.geometry import LineString
import matplotlib.pyplot as plt


class BezierSmoother:
    """
    使用贝塞尔曲线对车道线点进行平滑处理
    
    特性：
    - 使用三次贝塞尔曲线
    - 根据相邻点自动计算控制点
    - 根据线段长度动态计算采样点数
    
    Attributes:
        interval_pixel (float): 采样间隔（像素），用于动态计算采样点数
        tension (float): 曲线张力参数，控制曲线的弯曲程度（0-1）
    """
    
    def __init__(self, interval_pixel: float = 1.0, tension: float = 0.5):
        """
        初始化贝塞尔平滑器
        
        Args:
            interval_pixel: 采样间隔（像素），用于动态计算采样点数
            tension: 曲线张力参数，0=紧绷，0.5=适中，1=松弛
        """
        self.interval_pixel = interval_pixel
        self.tension = max(0.0, min(1.0, tension))  # 限制在0-1之间
    
    @staticmethod
    def cubic_bezier(p0: np.ndarray, p1: np.ndarray, 
                     p2: np.ndarray, p3: np.ndarray, 
                     t: np.ndarray) -> np.ndarray:
        """
        计算三次贝塞尔曲线上的点
        
        Args:
            p0: 起点
            p1: 第一个控制点
            p2: 第二个控制点
            p3: 终点
            t: 参数值数组，范围[0, 1]
            
        Returns:
            贝塞尔曲线上的点
        """
        t = t.reshape(-1, 1)
        return (1 - t)**3 * p0 + 3 * (1 - t)**2 * t * p1 + \
               3 * (1 - t) * t**2 * p2 + t**3 * p3
    
    def calculate_control_points(self, points: np.ndarray) -> tuple:
        """
        根据给定点计算贝塞尔曲线的控制点
        
        Args:
            points: 输入点云，形状为(N, 2)
            
        Returns:
            c1: 第一个控制点数组
            c2: 第二个控制点数组
        """
        n = len(points)
        if n < 2:
            return np.array([]), np.array([])
        
        c1 = np.zeros((n - 1, 2))
        c2 = np.zeros((n - 1, 2))
        
        # 处理第一个线段
        if n == 2:
            # 只有两个点，使用中点作为控制点
            mid = (points[0] + points[1]) / 2
            c1[0] = points[0] + (mid - points[0]) * (1 + self.tension)
            c2[0] = points[1] - (mid - points[0]) * (1 + self.tension)
        else:
            # 第一个线段的控制点
            c1[0] = points[0] + (points[1] - points[0]) * (1 - self.tension)
            c2[0] = points[1] - (points[2] - points[0]) * self.tension / 3
            
            # 中间线段的控制点
            for i in range(1, n - 2):
                c1[i] = points[i] + (points[i + 1] - points[i - 1]) * self.tension / 3
                c2[i] = points[i + 1] - (points[i + 2] - points[i]) * self.tension / 3
            
            # 最后一个线段的控制点
            c1[n - 2] = points[n - 2] + (points[n - 1] - points[n - 3]) * self.tension / 3
            c2[n - 2] = points[n - 1] - (points[n - 1] - points[n - 2]) * (1 - self.tension)
        
        return c1, c2
    
    def smooth(self, points: np.ndarray) -> np.ndarray:
        """
        对输入的点云进行贝塞尔曲线平滑
        
        Args:
            points: 输入的点云数据，形状为(N, 2)，N为点的数量
            
        Returns:
            平滑后的点云数据
        """
        n = len(points)
        if n <= 1:
            return points
        
        # 计算总线段长度
        line_len = 0.0
        for i in range(n - 1):
            line_len += np.linalg.norm(points[i] - points[i + 1])
        
        # 动态计算采样点数
        total_samples = max(int(line_len / self.interval_pixel), n)
        
        # 计算控制点
        c1, c2 = self.calculate_control_points(points)
        
        if len(c1) == 0:
            return points
        
        # 计算每个线段的长度比例，用于分配采样点
        segment_lengths = np.zeros(n - 1)
        for i in range(n - 1):
            segment_lengths[i] = np.linalg.norm(points[i] - points[i + 1])
        
        # 为每个线段分配采样点
        segment_samples = np.zeros(n - 1, dtype=int)
        if line_len > 0:
            for i in range(n - 1):
                segment_samples[i] = max(2, int(total_samples * segment_lengths[i] / line_len))
        else:
            segment_samples[:] = 2
        
        # 确保至少有2个点
        segment_samples[-1] = max(segment_samples[-1], 2)
        
        # 生成平滑曲线
        smoothed_points = []
        for i in range(n - 1):
            t = np.linspace(0, 1, segment_samples[i])
            if i > 0:
                t = t[1:]  # 避免重复点
            
            curve_points = self.cubic_bezier(
                points[i], c1[i], c2[i], points[i + 1], t
            )
            smoothed_points.append(curve_points)
        
        return np.concatenate(smoothed_points, axis=0)


class BSplineSmoother:
    """
    使用B样条曲线对车道线点进行平滑处理
    
    Attributes:
        degree (int): B样条曲线的阶数，通常使用3（立方B样条）
        interval_pixel (float): 采样间隔（像素），用于动态计算采样点数
    """
    
    def __init__(self, degree: int = 3, interval_pixel: float = 1.0):
        """
        初始化B样条平滑器
        
        Args:
            degree: B样条曲线的阶数，必须大于等于1，通常使用3（立方B样条）
            interval_pixel: 采样间隔（像素），用于动态计算采样点数
        """
        if degree < 1:
            raise ValueError("B样条曲线的阶数必须大于等于1")
        self.degree = degree
        self.interval_pixel = interval_pixel
    
    @staticmethod
    def parameterize_points(points: np.ndarray) -> tuple:
        """
        Parameterize the points based on cumulative distance (arc length).
        
        :param points: List or array of 2D points [(x1, y1), (x2, y2), ...].
        :return: parameterized t values and corresponding 2D points.
        """
        # Compute the differences between consecutive points
        diff = np.diff(points, axis=0)
        
        # Calculate the Euclidean distance between consecutive points (arc length)
        distances = np.sqrt(np.sum(diff ** 2, axis=1))
        
        # Compute cumulative distances (arc length from the first point)
        t = np.insert(np.cumsum(distances), 0, 0)
        
        return t, points
    
    @staticmethod
    def interp_fixed_num(line: np.ndarray, sample_num: int = 10) -> np.ndarray:
        """Interpolate a line to fixed number of points.
        
        Args:
            line (np.ndarray): line points, shape (N, 2)
            sample_num (int): number of output points
            
        Returns:
            points (np.ndarray): interpolated points, shape (sample_num, 2)
        """
        line_geom = LineString(line)
        distances = np.linspace(0, line_geom.length, sample_num)
        sampled_points = np.array([list(line_geom.interpolate(distance).coords)
                                   for distance in distances]).squeeze()
        
        return sampled_points
    
    
    def smooth(self, points: np.ndarray) -> np.ndarray:
        """
        对输入的点云进行B样条曲线平滑
        
        特性：
        - 对首尾段单独加密，提升边界精度
        - 根据线段长度自动计算采样点数
        
        Args:
            points: 输入的点云数据，形状为(N, 2)，N为点的数量
            
        Returns:
            平滑后的点云数据
        """
        # Calculate total line length
        line_len = 0.0
        for pt_ind in range(len(points) - 1):
            line_len += np.linalg.norm(points[pt_ind] - points[pt_ind + 1])
        
        # Ensure minimum number of points for B-spline
        if points.shape[0] <= self.degree:
            points = self.interp_fixed_num(points, sample_num=self.degree + 1)
        
        # Important: piecewise densify line segment at start and end
        points_start = points[0:2]  # First two points
        points_start = self.interp_fixed_num(points_start, sample_num=self.degree + 1)
        
        points_end = points[-2:]  # Last two points
        points_end = self.interp_fixed_num(points_end, sample_num=self.degree + 1)
        
        points_middle = points[2:-2]  # Middle points
        
        # Concatenate densified segments
        points = np.concatenate((points_start, points_middle, points_end), axis=0)
        
        # Get parameterized t values and the points
        t, points = self.parameterize_points(points)
        x, y = points[:, 0], points[:, 1]
        
        # Create B-spline interpolator for x and y coordinates separately
        tck_x = interpolate.splrep(t, x, k=self.degree, s=0)
        tck_y = interpolate.splrep(t, y, k=self.degree, s=0)
        
        # Dynamically calculate sample number based on line length
        num_points = int(line_len / self.interval_pixel)
        if num_points < self.degree + 1:
            num_points = self.degree + 1
        
        # Generate new t values
        t_new = np.linspace(t.min(), t.max(), num_points)
        
        # Evaluate the spline at the new t values
        x_smooth = interpolate.splev(t_new, tck_x).reshape(-1, 1)
        y_smooth = interpolate.splev(t_new, tck_y).reshape(-1, 1)
        points_spline = np.concatenate([x_smooth, y_smooth], axis=-1)
        
        return points_spline
    

def main():
    show_plot = False
    from global_config import data_root
    scenes = os.listdir(data_root)
    scenes.sort()
    for scene_name in scenes:
        scene_out_dir = os.path.join(data_root, scene_name)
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
        
            if show_plot:
                plt.plot(points[:, 0], points[:, 1], "o", label="original")
                plt.plot(smoothed_points[:, 0], smoothed_points[:, 1], "-", label="smooth")
                plt.plot(smoothed_points[:, 0], smoothed_points[:, 1], "o", label="smooth", markersize=2)
                plt.legend()
                plt.show()
                plt.close()

        print(f"save smoothed label to {label_smooth_json}")
        with open(label_smooth_json, "w") as f:
            json.dump(new_label, f, indent=4)




if __name__ == "__main__":
    main()