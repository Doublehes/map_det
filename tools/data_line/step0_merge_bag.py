#!/usr/bin/env python3
import rosbag
import os


def main():
    # out_path = "/home/double/Documents/wangjiang/bag_data/temp/bag/1xx2_model_1_rosbag_out_merged_8-11.bag"
    # bag_list = [
    #     "/media/double/T7 Shield/line_dataset_raw2/als_202608/source_rosbag/1xx2_model_1_rosbag_out_000008.bag",
    #     "/media/double/T7 Shield/line_dataset_raw2/als_202608/source_rosbag/1xx2_model_1_rosbag_out_000009.bag",
    #     "/media/double/T7 Shield/line_dataset_raw2/als_202608/source_rosbag/1xx2_model_1_rosbag_out_000010.bag",
    #     "/media/double/T7 Shield/line_dataset_raw2/als_202608/source_rosbag/1xx2_model_1_rosbag_out_000011.bag",
    # ]

    start_bag = 16
    end_bag = 50
    merge_num = 4
    for start_idx in range(start_bag, end_bag+1, merge_num):
        end_idx = start_idx + merge_num - 1
        srcbag_dir = "/media/double/T7 Shield/line_dataset_raw2/als_202608/source_rosbag"
        outbag_dir = "/media/double/T7 Shield/line_dataset_raw2/als_202608/source_rosbag_merge"
        outpath = os.path.join(outbag_dir, f"1xx2_model_1_rosbag_out_merged_{start_idx}-{end_idx}.bag")
        bag_list = [
            os.path.join(srcbag_dir, f"1xx2_model_1_rosbag_out_{i:06d}.bag")
            for i in range(start_idx, end_idx+1)
        ]
        bag_list = [b for b in bag_list if os.path.exists(b)]
        if len(bag_list) != merge_num:
            print(f"warning: {start_idx}-{end_idx} has {len(bag_list)} bags, not {merge_num}")
            continue

        os.makedirs(outbag_dir, exist_ok=True)
        with rosbag.Bag(outpath, 'w') as outbag:
            for bag in bag_list:
                print(f"processing {bag} ...")
                with rosbag.Bag(bag, 'r') as inbag:
                    for topic, msg, t in inbag.read_messages():
                        outbag.write(topic, msg, t)

        print(f"done -> {outpath}")

if __name__ == "__main__":
    main()
