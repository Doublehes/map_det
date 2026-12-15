bag_dir = "/media/double/T7 Shield/line_dataset_raw2/als_202608/source_rosbag"
calib_dir = "/media/double/T7 Shield/line_dataset_raw2/als_202608/calibration"
focal_length = 300
data_root = f"/media/double/T7 Shield/line_dataset_raw2/als_202608/convert"
processes = 4



 ####### bag extract config #############
CONFIG_TMS = {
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

CONFIG_ALS = {
    "topic_sensor_name":{
        "camera23/compressed": "mid_lf2",
        "camera32/compressed": "mid_lb",
        "camera22/compressed": "mid_rf2",
        "camera29/compressed": "mid_rb",
        "camera34/compressed": "mid_f",
        "camera33/compressed": "mid_b",
        "camera31/compressed": "mid_lf",
        "camera30/compressed": "mid_rf",
        "/pointcloud_lidar3": "lidar_f"
    },
    "extract_topics": [
        "camera30/compressed",
        "camera32/compressed",
        "camera31/compressed",
        "camera29/compressed",
        "camera34/compressed",
        "camera33/compressed",
        "/pointcloud_lidar3",
    ],
    "main_sensor": "lidar_f",
    "sync_interval": 40,
    "pop_interval": 100
}

CONFIG = CONFIG_ALS