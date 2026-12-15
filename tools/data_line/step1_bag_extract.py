# coding=utf-8
import cv2
import os

import rosbag
import sensor_msgs.point_cloud2 as pc2
import yaml
import argparse
from tqdm import tqdm
from cv_bridge import CvBridge
import numpy as np


class ImageExtractor:
    def __init__(self) -> None:
        self.bridge = CvBridge()
        
    def extract(self, ros_msg, topic: str):
        image_format: str = ros_msg.format
        if image_format == "bgr8; jpeg compressed bgr8":
            return self.bridge.compressed_imgmsg_to_cv2(ros_msg, "bgr8")
        elif image_format == "jpeg":
            return self.bridge.compressed_imgmsg_to_cv2(ros_msg, "passthrough")
        else:
            raise NotImplementedError(f"Image format {image_format} not supported yet.")


class PointCloudExtractor:
    def __init__(self):
        pass

    def extract(self, ros_msg, topic: str):
        points_gen = pc2.read_points(ros_msg)
        points_raw = np.array(list(points_gen)) # x, y, z, intensity, distance, col, row
        return points_raw[:, :4] # x, y, z, intensity


class ExtractorCore:
    def __init__(self, bag_path:str) -> None:
        self.bag = rosbag.Bag(bag_path, 'r')
        self.type_and_topic_info = None
        self.type_md5_dict = None
        self.topics_info_dict = None
        self.image_extractor = ImageExtractor()
        self.pc_extractor = PointCloudExtractor()
    
    def get_type_and_topics(self):
        self.type_and_topic_info = self.bag.get_type_and_topic_info()
        return self.type_and_topic_info
    
    def get_type_md5s(self) -> dict:
        if self.type_and_topic_info is None:
            self.get_type_and_topics()
        self.type_md5_dict = self.type_and_topic_info.msg_types
        return self.type_md5_dict
    
    def get_topics_info(self) -> dict:
        if self.type_and_topic_info is None:
            self.get_type_and_topics()
        self.topics_info_dict = self.type_and_topic_info.topics
        return self.topics_info_dict
    
    def get_images(self, topics: list):
        res = []
        for topic, message, timestamp in self.bag.read_messages(topics):
            # print(topic, timestamp.to_sec(), message.header.stamp.to_sec())
            img = self.image_extractor.extract(message, topic)
            msg_ts = message.header.stamp.to_sec()
            if img is not None:
                res.append((topic, img, msg_ts))
                # output_dir = "."
                # path="{0}/{1}/{2:.6f}.jpg".format(output_dir, topic.split("/")[2], timestamp.to_sec())
                # os.makedirs(os.path.split(path)[0], exist_ok=True)
                # cv2.imwrite(path, img)
                # cv2.imshow("img", img)
                # cv2.waitKey(10)
        
        return res
    
    def get_msgs(self, topics: list):
        res = []
        for topic, message, timestamp in self.bag.read_messages(topics):
            msg_ts = message.header.stamp.to_sec()
            res.append((topic, message, msg_ts))
        return res

    def get_images_iter(self, topics: list):        
        for topic, message, timestamp in self.bag.read_messages(topics):
            # print(topic, timestamp.to_sec(), message.header.stamp.to_sec())
            img = self.image_extractor.extract(message, topic)
            msg_ts = message.header.stamp.to_sec()
            if img is not None:
                yield topic, img, msg_ts


class ImageRemaper:
    def __init__(self, calib_dir, remap_config_path="norm_config.yaml"):
        with open(remap_config_path, 'r') as stream:
            self.norm_config = yaml.safe_load(stream)
        self.calib_dir = calib_dir
        self.img_para_dict = dict()

    @staticmethod
    def get_metric_img(src_img, src_img_para, new_camera_matrix, norm_size, inter_mode=cv2.INTER_LINEAR):
        camera_matrix = src_img_para['K']
        dist_coeffs = src_img_para['D']
        h, w = (norm_size[1], norm_size[0])
        us, vs = np.meshgrid(np.arange(w), np.arange(h))
        us = ((us - new_camera_matrix[2]) / new_camera_matrix[0]).reshape(1, -1)
        vs = ((vs - new_camera_matrix[3]) / new_camera_matrix[1]).reshape(1, -1)
        ones = np.ones_like(us)
        pixel_coords = np.concatenate([[us, vs, ones]], dtype=np.float32, axis=0)
        new_pixel_coord = None
        if src_img_para['camera_type'] == "mid":
            new_pixel_coord, _ = cv2.projectPoints(pixel_coords.T, np.zeros((3, 1)), np.zeros((3, 1)), camera_matrix,
                                                dist_coeffs)
        elif src_img_para['camera_type'] == "fish":
            new_pixel_coord, _ = cv2.fisheye.projectPoints(pixel_coords.T, np.zeros((3, 1)), np.zeros((3, 1)),
                                                        camera_matrix, dist_coeffs)
        unews = np.float32((new_pixel_coord[:, 0, 0] * (src_img.shape[0] / src_img_para['imgh'])).reshape(h, w))
        vnews = np.float32((new_pixel_coord[:, 0, 1] * (src_img.shape[1] / src_img_para['imgw'])).reshape(h, w))
        remaped_img = cv2.remap(src_img, unews, vnews, interpolation=inter_mode)
        return remaped_img

    @staticmethod
    def load_calib_cam(filename):
        if not os.path.exists(filename):
            print("{} not exists!".format(filename))
            exit(-1)
        infile = cv2.FileStorage(filename, cv2.FILE_STORAGE_READ)
        para = {}
        para["K"] = infile.getNode("K").mat()
        para["R"] = infile.getNode("R").mat()
        para["D"] = infile.getNode("D").mat()
        para["T"] = (infile.getNode("T").mat()).reshape(-1)
        para["imgh"] = infile.getNode("imgh").real()
        para["imgw"] = infile.getNode("imgw").real()
        para["camera_type"] = infile.getNode("camera_type").string()
        if 'mid' in filename:
            para["camera_type"] = 'mid'
        elif 'fish' in filename:
            para["camera_type"] = 'fish'
        infile.release()
        if para["T"][2] > 10:
            para["T"][0] = para["T"][0] * 0.01
            para["T"][1] = para["T"][1] * 0.01
            para["T"][2] = para["T"][2] * 0.01
        return para

    def remap(self, img, cam_name):
        if cam_name not in self.img_para_dict:
            calib_path = os.path.join(self.calib_dir, "camera", f"{cam_name}.yml")
            self.img_para_dict[cam_name] = self.load_calib_cam(calib_path)
        img_para = self.img_para_dict[cam_name]
        
        remap_img = self.get_metric_img(img, img_para, self.norm_config["v_K"]["F"], self.norm_config["norm_size"])
        return remap_img


class DataAligner:
    def __init__(self, sync_interval: int = 40, pop_interval: int = 1000) -> None:
        self.sync_interval = sync_interval
        self.pop_interval = pop_interval

    def align(self, sensor_msgs: dict, main_sensor: str):
        sensor_msgs = self.preprocess(sensor_msgs)
        main_sensor_ts = list(sensor_msgs[main_sensor].keys())
        main_sensor_ts.sort()
        main_sensor_ts_sampled = []
        last_ts = -1
        for ts in main_sensor_ts:
            if last_ts < 0 or ts - last_ts >= self.pop_interval:
                main_sensor_ts_sampled.append(ts)
                last_ts = ts
        aligned_msgs = dict()
        for ts in main_sensor_ts_sampled:
            aligned_msgs[ts] = dict()
            for sensor_name in sensor_msgs:
                sensor_ts_list = list(sensor_msgs[sensor_name].keys())
                if len(sensor_ts_list) == 0:
                    aligned_msgs[ts][sensor_name] = None
                    print(f"Data lost for sensor {sensor_name} at time {ts/1000:.3f}")
                    continue
                closest_ts = self.find_closest(ts, sensor_ts_list)
                if abs(closest_ts - ts) <= self.sync_interval:
                    aligned_msgs[ts][sensor_name] = sensor_msgs[sensor_name][closest_ts]
                else:
                    print(f"Data lost for sensor {sensor_name} at time {ts/1000:.3f}, closest time {closest_ts/1000:.3f}")
                    aligned_msgs[ts][sensor_name] = None

        return aligned_msgs

    def preprocess(self, sensor_msgs: dict):
        for sensor_name in sensor_msgs:
            new_msgs = dict()
            for msg in sensor_msgs[sensor_name]:
                ts = int(msg[2] * 1000)
                new_msgs[ts] = msg
            sensor_msgs[sensor_name] = new_msgs
        return sensor_msgs

    @staticmethod
    def find_closest(value, value_list: list):
        return min(value_list, key=lambda x: abs(x - value))


def main(bag_path, calib_dir, remap_config_path, output_dir):
    extactor = ExtractorCore(bag_path)
    remaper = ImageRemaper(calib_dir=calib_dir, remap_config_path=remap_config_path)

    # for topic, info in extactor.get_topics_info().items():
    #     print(topic, info)

    sensor_msgs = {}
    for topic in CONFIG["extract_topics"]:
        sensor_name = CONFIG["topic_sensor_name"][topic]
        sensor_msgs[sensor_name] = extactor.get_msgs([topic])
    
    aligner = DataAligner(sync_interval=CONFIG["sync_interval"], pop_interval=CONFIG["pop_interval"])
    aligned_msgs = aligner.align(sensor_msgs, main_sensor=CONFIG["main_sensor"])

    for ts in tqdm(aligned_msgs):
        aligned_data = aligned_msgs[ts]
        ts_sec = ts / 1000.0
        all_data_exist = None not in aligned_data.values()
        if not all_data_exist:
            continue
        for sensor_name in aligned_data:
            msg_tuple = aligned_data[sensor_name]
            if msg_tuple is not None:
                topic, msg, msg_ts = msg_tuple
                # print(f"gap: {abs(msg_ts - ts_sec):.3f}s for sensor {sensor_name} at time {ts_sec:.3f}")
                if "/camera" in topic:
                    img = extactor.image_extractor.extract(msg, topic)
                    remaped_img = remaper.remap(img, sensor_name)
                    path = f"{output_dir}/{sensor_name}/{ts_sec:.3f}.jpg"
                    os.makedirs(os.path.split(path)[0], exist_ok=True)
                    cv2.imwrite(path, remaped_img)
                elif "/pointcloud" in topic:
                    points = extactor.pc_extractor.extract(msg, topic)
                    path = f"{output_dir}/{sensor_name}/{ts_sec:.3f}.txt"
                    os.makedirs(os.path.split(path)[0], exist_ok=True)
                    np.savetxt(path, points.astype(np.float32), fmt='%0.8f')

def process_single_timestamp(ts, aligned_data, output_dir):
    """
    【关键】必须写在函数外面，成为顶层函数，才能被多进程 pickling
    """
    ts_sec = ts / 1000.0

    # 【重要】子进程内部必须重新创建，不能从父进程传！
    extractor = None
    remaper = None

    for sensor_name, msg_tuple in aligned_data.items():
        if msg_tuple is None:
            continue
        
        topic, msg, msg_ts = msg_tuple

        # ================== 图像处理 ==================
        if "/camera" in topic:
            if remaper is None:
                # 你需要把 calib_dir 和 remap_config_path 改成全局/固定路径
                calib_dir = "/home/double/Documents/wangjiang/bag_data/tms/calibration"
                focal_length = 300
                remap_config_path = f"tool/data_pipeline/norm_config_f{focal_length}.yaml"
                remaper = ImageRemaper(calib_dir=calib_dir, remap_config_path=remap_config_path)
                extractor = ImageExtractor()

            img = extractor.extract(msg, topic)
            remaped_img = remaper.remap(img, sensor_name)
            path = f"{output_dir}/{sensor_name}/{ts_sec:.3f}.jpg"
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            cv2.imwrite(path, remaped_img)

        # ================== 点云处理 ==================
        elif "/pointcloud" in topic:
            if extractor is None:
                extractor = PointCloudExtractor()

            points = extractor.extract(msg, topic)
            path = f"{output_dir}/{sensor_name}/{ts_sec:.3f}.txt"
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            np.savetxt(path, points.astype(np.float32), fmt='%0.8f')

    return True


def main_multi_process(bag_path, calib_dir, remap_config_path, output_dir):
    import multiprocessing
    import time

    # ========== 1. 读取并对齐数据（单进程，必须的） ==========
    extactor = ExtractorCore(bag_path)
    remaper = ImageRemaper(calib_dir=calib_dir, remap_config_path=remap_config_path)

    sensor_msgs = {}
    for topic in CONFIG["extract_topics"]:
        sensor_name = CONFIG["topic_sensor_name"][topic]
        sensor_msgs[sensor_name] = extactor.get_msgs([topic])
    
    aligner = DataAligner(sync_interval=CONFIG["sync_interval"], pop_interval=CONFIG["pop_interval"])
    aligned_msgs = aligner.align(sensor_msgs, main_sensor=CONFIG["main_sensor"])

    # ========== 2. 构造任务列表 ==========
    valid_tasks = []
    for ts, aligned_data in aligned_msgs.items():
        all_data_exist = None not in aligned_data.values()
        if not all_data_exist:
            continue
        valid_tasks.append((ts, aligned_data, output_dir))

    # ========== 3. 多进程执行 + 实时显示进程数 ==========
    total = len(valid_tasks)
    print(f"🎯 多进程处理中，总帧数：{total}")
    
    max_processes = min(multiprocessing.cpu_count() - 1, 6)
    pool = multiprocessing.Pool(processes=max_processes)

    # 异步提交所有任务
    result_objects = [pool.apply_async(process_single_timestamp, task) for task in valid_tasks]

    # 进度条 + 实时监控剩余进程
    with tqdm(total=total, desc=f"处理 {os.path.basename(bag_path)}") as pbar:
        while not all(res.ready() for res in result_objects):
            # 🔥 核心：实时计算 运行中进程数
            running = sum(not res.ready() for res in result_objects)
            finished = total - running
            pbar.set_postfix({
                "总进程": max_processes,
                "运行中": running,
                "已完成": finished
            })
            pbar.n = finished
            pbar.refresh()
            time.sleep(0.2)

        pbar.n = total
        pbar.refresh()

    pool.close()
    pool.join()
    extactor.bag.close()
    print(f"✅ 处理完成：{bag_path}")


CONFIG = {
    "topic_sensor_name":{
        "/camera71/compressed": "fish_f",
        "/camera72/compressed": "fish_r",
        "/camera73/compressed": "fish_b",
        "/camera74/compressed": "fish_l",
        "/camera75/compressed": "mid_lf",
        "/camera76/compressed": "mid_lb",
        "/camera77/compressed": "mid_rf",
        "/camera78/compressed": "mid_rb",
        "/camera79/compressed": "mid_f",
        "/camera80/compressed": "mid_b",
        "/camera81/compressed": "mid_r",
        "/camera82/compressed": "mid_l",
        "/pointcloud_lidar3": "lidar_f"
    },
    "extract_topics": [
        "/camera79/compressed",
        "/camera78/compressed",
        "/camera77/compressed",
        "/camera76/compressed",
        "/camera75/compressed",
        "/camera80/compressed",
        "/pointcloud_lidar3",
    ],
    "main_sensor": "lidar_f",
    "sync_interval": 40,
    "pop_interval": 100
}

if __name__ == '__main__':
    # bag_dir = "/media/double/T7 Shield/data_rawbag/dazu_tms1_block/source_rosbag/dazu_20260416_part2"
    # focal_length = 300
    # out_root = f"/home/double/Documents/wangjiang/bag_data/convert_f{focal_length}"
    # calib_dir = "/home/double/Documents/wangjiang/bag_data/tms2_block"

    from global_config import bag_dir, out_root, focal_length, calib_dir

    os.makedirs(f"{out_root}", exist_ok=True)
    remap_config_path = f"tools/data_line/norm_config_f{focal_length}.yaml"
    
    all_files = os.listdir(bag_dir)
    all_files.sort()

    from multiprocessing import Pool
    pool = Pool(processes=4)
    for bag_file in tqdm(all_files, desc="bag files"):
        if not bag_file.endswith(".bag"):
            continue
        bag_path = os.path.join(bag_dir, bag_file)
        output_dir = f"{out_root}/{os.path.basename(bag_path).split('.')[0]}"
        tqdm.write(f"processing {bag_path}")
        # main_multi_process(bag_path, calib_dir, remap_config_path, output_dir)
        main(bag_path, calib_dir, remap_config_path, output_dir)
        # pool.apply_async(main, args=(bag_path, calib_dir, remap_config_path, output_dir))
    
    pool.close()
    pool.join()
    print("done")
