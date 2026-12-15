import os
import pickle
import cv2
import numpy as np
from tqdm import tqdm
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))    

linecls_id = dict(line_curb=1, line_center=0)
linecls_color = dict(line_curb=(255, 0, 0),     # blue
                     line_center=(0, 0, 255))   # red
get_cls_by_id = lambda id: "line_curb" if id == 1 else "line_center"

def visualize_one_scene(data_root, label_infos, scene_name):
    bev_scope = [ 51.2,16,0,-16,0.4 ]
    for i, info in enumerate(label_infos):
        for cam_name in info["cams"].keys():

            img_path = info["cams"][cam_name]["img_fpath"]
            tqdm.write(f"img_path: {img_path}")
            img_path = os.path.join(data_root, img_path)

            if not os.path.exists(img_path):
                print(f"img: {img_path} not exist")
                continue

            extrinsics = info["cams"][cam_name]["extrinsics"]
            # extrinsics = np.eye(4)
            intrinsics = info["cams"][cam_name]["intrinsics"]
            # print(f"calib cam_name: {cam_name}")
            # print(intrinsics)
            # print(np.round(extrinsics, 3))

            # img
            img = cv2.imread(img_path)
            # cv2.imshow(f"img_raw_{cam_name}", img)

            # line
            get_type_by_id = lambda id: "line_curb" if id == 0 else "line_center"
            line_count = 0
            for line in info["line_instances"]:
                line_cls_id = line["line_cls_id"]
                line_arr = line["line_arr"]
                line_arr = np.array(line_arr)
                track_id = line["track_id"]
                
                line_cls_name = get_cls_by_id(line_cls_id)
                color = linecls_color[line_cls_name]

                line_arr = np.array(line_arr)
                # img draw
                points_cam = (np.matmul(extrinsics[:3, :3], line_arr.T) + extrinsics[:3, 3].reshape(3, 1)).T
                points_cam = points_cam[points_cam[:, 2] > 0]
                points_uv = np.matmul(intrinsics, points_cam.T).T
                points_uv = (points_uv / points_uv[:, 2:3]).astype(np.int32)
                
                points_uv = points_uv[:, :2]
                # filter out points outside the image
                points_uv = points_uv[(points_uv[:, 0] >= 0) & (points_uv[:, 0] < img.shape[1]) & 
                                    (points_uv[:, 1] >= 0) & (points_uv[:, 1] < img.shape[0])]
                points_uv = points_uv.reshape(-1, 1, 2)
                points_uv = points_uv.reshape(-1, 2)
                # 绘制箭头：从第一个点到第二个点，第二个点到第三个点...
                for i in range(len(points_uv) - 1):
                    cv2.arrowedLine(img, tuple(points_uv[i]), tuple(points_uv[i+1]), 
                                    color=color, thickness=2, tipLength=0.3)
                if points_uv.shape[0] > 0:
                    txt_pos = points_uv[points_uv.shape[0] // 2]
                    cv2.putText(img, str(track_id), txt_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                line_count += 1
            cv2.putText(img, f"line_count: {line_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(f"img_{cam_name}", img)

        # bev img
        bev_width, bev_height = 180, 300
        bev_img = np.zeros((bev_height, bev_width, 3), np.uint8)
        bev_z_img = np.zeros((bev_height, bev_width, 3), np.uint8)

        # line_bev
        for line in info["line_instances"]:
            line_cls_id = line["line_cls_id"]
            line_arr = line["line_arr"]
            line_arr = np.array(line_arr)
            track_id = line["track_id"]
            
            line_cls_name = get_cls_by_id(line_cls_id)
            color = linecls_color[line_cls_name]
            # print(f"line_arr: {line_arr.shape}", line_arr.shape)
            # bev draw
            drawx = (bev_scope[0] - line_arr[:, 0]) / (bev_scope[0] - bev_scope[2]) * bev_height
            drawy = (bev_scope[1] - line_arr[:, 1]) / (bev_scope[1] - bev_scope[3]) * bev_width
            drawz = (line_arr[:, 2] + 4) / (4 + 4) * bev_width
            xy_draw_uv = np.concatenate([drawy.astype(np.int32).reshape(-1, 1), 
                                        drawx.astype(np.int32).reshape(-1, 1)], axis=1)
            xz_draw_uv = np.concatenate([drawz.astype(np.int32).reshape(-1, 1),
                                        drawx.astype(np.int32).reshape(-1, 1)], axis=1)
            for point in xy_draw_uv:
                cv2.circle(bev_img, tuple(point), radius=2, color=color, thickness=-1)
            half_ind = xy_draw_uv.shape[0] // 2
            cv2.putText(bev_img, str(track_id), xy_draw_uv[half_ind], cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            for point in xz_draw_uv:
                cv2.circle(bev_z_img, tuple(point), radius=2, color=color, thickness=-1)
            
        cv2.imshow(f"bev_img", bev_img)
        cv2.imshow(f"bev_z_img", bev_z_img)

        key = cv2.waitKey(100)
        if key == 32: # if space bar is pressed, pause the program
            key = cv2.waitKey(0)
        if key == 27 or key == ord("q"):
            cv2.destroyAllWindows()
            break


def group_lables_by_scene(label_infos):
    """
    Group labels by scene.
    :param label_infos: list of label info
    :return: dict of label info grouped by scene name, like {scene_name: [label_info1, label_info2, ...]}
    """

    label_infos_dict = dict()
    for label_info in label_infos:
        scene_name = label_info["scene_name"]
        if scene_name not in label_infos_dict:
            label_infos_dict[scene_name] = []
        label_infos_dict[scene_name].append(label_info)
    return label_infos_dict


class TrackManager:
    def __init__(self):
        self.track_id = 0
        self.track_id_dict = dict()

    def get_track_id(self, line_id, line_cls_id):
        track_name = str(int(line_id)) + "_" + str(int(line_cls_id))
        if track_name not in self.track_id_dict:
            self.track_id_dict[track_name] = self.track_id
            self.track_id += 1
        return self.track_id_dict[track_name]


def get_track_info(scene_name, label_infos, track_info):
    """
    Get track info for a scene.
    :param scene_name: scene name
    :param label_infos: list of label info
    :param track_info: dict of track info
    :return: 
    """
    print(f"scene_name: {scene_name}, label_infos: {len(label_infos)}, track_info: {len(track_info['sample_ids'])}")
    print(f"sample id max: {max(track_info['sample_ids'])}, data length: {len(label_infos)}")
    track_manager = TrackManager()
    for id in track_info["sample_ids"]:
        label_info = label_infos[id]
        track_instance_info = track_info["instance_ids"][id]
        line = label_info["map_geom"]

        line_instances = list()
        for line_cls_id, line_list in line.items():
            for i, line_arr in enumerate(line_list):
                line_arr = np.array(line_arr)
                track_id_temp = track_instance_info[line_cls_id][i]
                line_instances.append( dict(
                    line_cls_id=line_cls_id, 
                    line_arr=line_arr, 
                    track_id=track_manager.get_track_id(track_id_temp, line_cls_id)) )
        label_info["line_instances"] = line_instances # this will make a change to label_infos
    
    return label_infos
    

def get_track_info_all(data_root, label_path, track_path, visualize=False):
    label_infos_all = pickle.load(open(label_path, "rb"))
    print(len(label_infos_all))

    label_infos_dict = group_lables_by_scene(label_infos_all)

    track_info_dict = pickle.load(open(track_path, "rb"))
    print(len(track_info_dict))

    for scene_name, label_infos in label_infos_dict.items():
        track_info = track_info_dict[scene_name]
        label_infos = get_track_info(scene_name, label_infos, track_info)
        
        if visualize:
            visualize_one_scene(data_root, label_infos, scene_name)
    
    return label_infos_all


if __name__ == "__main__":
    # data_root = "/media/double/SSD/line_data/trainlabel_line_data_multiview"
    # lable_pkl_path = "/media/double/SSD/line_data/trainlabel_line_multiview/origin_label/owndata/tms_dazu_2026_halfscene.pkl"
    
    data_root = "/media/double/T7 Shield/LINE_OBJECT_DATA/trainlabel_line_data_multiview"
    lable_pkl_path = "/media/double/T7 Shield/LINE_OBJECT_DATA/trainlabel_line_multiview/origin_label_for_evaluation/evaluation.pkl"

    track_pkl_path = f"{lable_pkl_path.replace('.pkl', '_gt_tracks.pkl')}"
    get_track_info_all(data_root, lable_pkl_path, track_pkl_path, visualize=True)


