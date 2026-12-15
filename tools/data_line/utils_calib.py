import os
import cv2
import numpy as np

class CalibManager:
    def __init__(self, calib_dir):
        self.calib_dir = calib_dir
        self.transform = {}
        self.cameras = ["mid_f", "mid_lf", "mid_lb", "mid_rf", "mid_rb", "mid_b"]
        self.load_calib()

        # TODO: load from file
        vf = 300
        ih = 352
        iw = 640
        self.vK = np.array([[vf, 0, iw // 2], [0, vf, ih // 2], [0, 0, 1]])
        print(f"!!!!!!!!!warning: vK:\n {self.vK}")

    def load_calib(self):
        # load camera calibration
        for cam in self.cameras:
            cam_param = self.load_calib_cam(os.path.join(self.calib_dir, "camera", cam + ".yml"))
            RT = np.eye(4)
            RT[:3, :3] = cam_param["R"].T # 虽然标定参数文件里面写的是cam2base_link。但是这个旋转矩阵却是base_link2cam。所以这里进行转置
            RT[:3, 3] = cam_param["T"]
            self.transform[cam_param["sensor_link"]] = RT
        
        # load lidar2camera calibration
        for cam in ["mid_f"]:
            lidar2cam_param = self.getPara_lidtocamera(os.path.join(self.calib_dir, "lidar2camera", cam + ".yml"))
            RT = np.eye(4)
            RT[:3, :3] = lidar2cam_param["R"]
            RT[:3, 3] = lidar2cam_param["T"]
            self.transform[lidar2cam_param["sensor_link"]] = RT
        
        # load lidar calibration
        for lidar in ["lidar_f"]:
            lidar_param = self.getPara_lid(os.path.join(self.calib_dir, "lidar", lidar + ".yml"))
            self.transform[lidar_param["sensor_link"]] = lidar_param["RT"]
        
        # calculate lidar2camera transform
        lidar_f2mid_f = self.transform["lidar_f2mid_f"]
        mid_f2base_link = self.transform["mid_f2base_link"]
        for cam in ["mid_lf", "mid_lb", "mid_rf", "mid_rb", "mid_b"]:
            cam2base_link = self.transform[f"{cam}2base_link"]
            base_link2cam = np.linalg.inv(cam2base_link)
            transform = base_link2cam @ mid_f2base_link @ lidar_f2mid_f
            self.transform[f"lidar_f2{cam}"] = transform

    def get_transform(self, sensor_link):
        assert sensor_link in self.transform, f"{sensor_link} is not in transform"
        return self.transform[sensor_link]

    def get_intrinsics(self):
        return self.vK

    @staticmethod
    def load_calib_cam(file_path):
        if not os.path.exists(file_path):
            print("{} not exists!".format(file_path))
            exit(-1)
        infile = cv2.FileStorage(file_path, cv2.FILE_STORAGE_READ)
        para = {}
        para["sensor_link"] = infile.getNode("sensor_link").string()
        para["K"] = infile.getNode("K").mat()
        para["R"] = infile.getNode("R").mat()
        para["D"] = infile.getNode("D").mat()
        para["T"] = (infile.getNode("T").mat()).reshape(-1)
        para["imgh"] = infile.getNode("imgh").real()
        para["imgw"] = infile.getNode("imgw").real()
        para["camera_type"] = infile.getNode("camera_type").string()
        if 'mid' in file_path:
            para["camera_type"] = 'mid'
        elif 'fish' in file_path:
            para["camera_type"] = 'fish'
        infile.release()
        if para["T"][2] > 10:
            para["T"][0] = para["T"][0] * 0.01
            para["T"][1] = para["T"][1] * 0.01
            para["T"][2] = para["T"][2] * 0.01
        return para

    @staticmethod
    def getPara_lidtocamera(file_path):
        if not os.path.exists(file_path):
            print("{} not exists!".format(file_path))
            exit(-1)
        infile = cv2.FileStorage(file_path, cv2.FILE_STORAGE_READ)
        para = {}
        para["sensor_link"] = infile.getNode("sensor_link").string()
        para["K"] = infile.getNode("K").mat()
        para["R"] = infile.getNode("R").mat()
        para["D"] = infile.getNode("D").mat()
        para["T"] = (infile.getNode("T").mat()).reshape(-1)
        infile.release()
        if para["T"][2] > 10:
            para["T"][0] = para["T"][0] * 0.01
            para["T"][1] = para["T"][1] * 0.01
            para["T"][2] = para["T"][2] * 0.01
        return para

    @staticmethod
    def getPara_lid(file_path):
        if not os.path.exists(file_path):
            print("{} not exists!".format(file_path))
            exit(-1)
        infile = cv2.FileStorage(file_path, cv2.FILE_STORAGE_READ)
        para = {}
        para["sensor_link"] = infile.getNode("sensor_link").string()
        para["RT"] = infile.getNode("RT").mat()
        infile.release()
        return para


if __name__ == "__main__":
    calib_dir = "/media/flow/T7 Shield/data_rawbag/jialing_x30/x30_new"
    calib_manager = CalibManager(calib_dir)
    calib_manager.load_calib()
    for cam in ["mid_lf", "mid_f", "mid_rf", "mid_lb", "mid_b", "mid_rb"]:
        trans_name = f"{cam}2base_link"
        trans = calib_manager.get_transform(trans_name)
        print(trans_name)
        print(trans.reshape(-1).tolist())
    pass