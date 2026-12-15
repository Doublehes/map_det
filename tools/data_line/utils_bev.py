import numpy as np
from tqdm import tqdm


class BEVConverter:

    @staticmethod
    def pointcloud_to_bev(pcd, resolution=0.1):
        """
        将点云转换为俯视图图像
        
        参数:
            pcd: Open3D PointCloud 对象
            resolution: 俯视图格子分辨率（单位：米，默认0.1米）
        
        返回:
            top_view_img: numpy数组，俯视图图像（RGB格式）
            bounds: 边界信息 [min_x, max_x, min_y, max_y]
        """
        if len(pcd.points) == 0:
            print("警告: 点云为空，无法生成俯视图")
            return None, None
        
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)
        
        # 获取点云在x-y平面的边界
        min_x, max_x = np.min(points[:, 0]), np.max(points[:, 0])
        min_y, max_y = np.min(points[:, 1]), np.max(points[:, 1])
        
        # 计算图像尺寸
        width = int(np.ceil((max_x - min_x) / resolution)) + 1
        height = int(np.ceil((max_y - min_y) / resolution)) + 1
        
        print(f"俯视图尺寸: {width} x {height} (分辨率: {resolution}m)")
        print(f"X范围: [{min_x:.2f}, {max_x:.2f}], Y范围: [{min_y:.2f}, {max_y:.2f}]")
        
        # 初始化图像和计数数组
        top_view_img = np.zeros((height, width, 3), dtype=np.float32)
        count = np.zeros((height, width), dtype=np.int32)
        
        # 将点投影到俯视图格子中
        for i in tqdm(range(len(points)), desc="BEV投影", total=len(points)):
            x, y = points[i, 0], points[i, 1]
            
            # 计算格子坐标
            col = int(np.floor((x - min_x) / resolution))
            row = int(np.floor((y - min_y) / resolution))
            
            # 确保坐标在图像范围内
            if 0 <= col < width and 0 <= row < height:
                top_view_img[row, col] += colors[i]
                count[row, col] += 1
        
        # 计算每个格子的颜色平均值
        mask = count > 0
        top_view_img[mask] = top_view_img[mask] / count[mask, np.newaxis]
        
        # 将颜色值转换为0-255范围
        top_view_img = (top_view_img * 255).astype(np.uint8)
        
        # 水平翻转以匹配坐标系
        top_view_img = np.flip(top_view_img, axis=0).copy() # 在 np.flip 之后调用 .copy() 确保数组内存连续。
        
        bounds = [min_x, max_x, min_y, max_y]
        
        return top_view_img, bounds
    
    @staticmethod
    def world_coords_to_pixel(coords, bounds, resolution):
        """
        将真实世界坐标 (X, Y) 转换为俯视图图像的像素坐标 (u, v)
        
        参数:
            coords: 真实世界坐标 (X, Y)
            bounds: 边界信息 [min_x, max_x, min_y, max_y]
            resolution: 俯视图分辨率（单位：米）
        
        返回:
            如果是批量点: (N, 2) 的 numpy array

        """
        min_x, max_x, min_y, max_y = bounds
        
        # 计算图像高度（即格子行数）
        height = int(np.ceil((max_y - min_y) / resolution)) + 1
        
        # 计算像素坐标
        u = np.floor((coords[:, 0] - min_x) / resolution).astype(np.int32)
        v = np.floor((coords[:, 1] - min_y) / resolution).astype(np.int32)

        # 由于图像被水平翻转过，需要反向转换
        v  = height - 1 - v
        
        return np.column_stack((u, v))


    @staticmethod
    def pixel_to_world_coords(pixels, bounds, resolution):
        """
        将俯视图图像的像素坐标转换为真实世界坐标 (X, Y)
        
        参数:
            pixels: 像素坐标
                    - 批量点: (N, 2) 的 numpy array
            bounds: 边界信息 [min_x, max_x, min_y, max_y]
            resolution: 俯视图分辨率（单位：米）
        
        返回:
            如果是批量点: (N, 2) 的 numpy array
        
        说明:
            由于生成俯视图时使用了 np.flip(top_view_img, axis=0) 水平翻转，
            因此需要先将像素行坐标反转才能得到正确的格子坐标。
        """
        min_x, max_x, min_y, max_y = bounds
        
        # 计算图像高度（即格子行数）
        height = int(np.ceil((max_y - min_y) / resolution)) + 1
        
        # 批量处理: (N, 2) array
        pixel_rows = pixels[:, 1]
        pixel_cols = pixels[:, 0]
        
        # 由于图像被水平翻转过，需要反向转换
        flipped_rows = height - 1 - pixel_rows
        
        # 从格子坐标转换到真实世界坐标
        x = min_x + pixel_cols * resolution
        y = min_y + flipped_rows * resolution
        
        return np.column_stack((x, y))