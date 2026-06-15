import os
import cv2
from pathlib import Path
from tqdm import tqdm
import sys
import json
import argparse


def iou(box_a, box_b):
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])
    inter_area = max(0, x_b - x_a) * max(0, y_b - y_a)
    box_a_area = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    box_b_area = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter_area / float(box_a_area + box_b_area - inter_area + 1e-6)


def overlaps(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    return x1 < x2 and y1 < y2


def load_detection_boxes(txt_path):
    if not os.path.exists(txt_path):
        return []
    boxes = []
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            _, x1, y1, x2, y2, _ = parts[:6]
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
    return boxes


def gen_sct_track_dict(reid_dict, detect_merge_base_dir, cam_list):
    base_dir = Path(detect_merge_base_dir)

    sct_track_dict = {}
    for cam in cam_list:
        cam_dir = os.path.join(base_dir, cam, f'{cam}_mot_interpolated_final.txt')
        multi_track_id = []
        for track_id, data in reid_dict[cam[-1]].items():
            multi_track_id.append(str(data['ori_id']))
        sct_track_dict[cam] = {}
        if not os.path.exists(cam_dir):
            print(f"File {cam_dir} does not exist.")
            continue
        with open(cam_dir, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 7:
                    print(f"Skipping line due to insufficient parts: {line.strip()}")
                    continue
                frame, track_id, x1, y1, x2, y2, _ = parts[:7]
                bbox = [float(x1), float(y1), float(x2), float(y2)]
                if str(track_id) in multi_track_id:
                    continue
                if track_id not in sct_track_dict[cam]:
                    sct_track_dict[cam][track_id] = []
                sct_track_dict[cam][track_id].append((int(cam[-1]), int(frame), bbox))
    return sct_track_dict


def read_txt(path):
    """
    Reads a text file and returns a dictionary where each line is split by spaces.
    The first element of each line is used as the key, and the rest are stored in a list.

    :param path: Path to the text file.
    :return: Dictionary with keys as the first element of each line and values as lists of remaining elements.
    """
    track_dict = {}
    if not os.path.exists(path):
        print(f"File {path} does not exist.")
        return {}
    with open(path, "r") as f:
        lines = f.readlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            cam_id, track_id, frame, x1, y1, w, h, _, _ = parts[:9]

            if track_id not in track_dict:
                track_dict[track_id] = []
            track_dict[track_id].append((int(cam_id), int(frame), [float(x1), float(y1), float(x1) + float(w), float(y1) + float(h)]))

    return track_dict


def filter_data(track_dict, occlusion_area, detect_merge_base_dir):
    txt_base_dir = Path(detect_merge_base_dir)
    test_image_dict = {}
    query_image_dict = {}
    train_image_dict = {}

    for track_id, data in track_dict.items():
        if len(data) < 20:
            print(f"Track ID {track_id} has less than 20 frames in total, skipping.")
            continue
        test_image_dict[track_id] = []
        query_image_dict[track_id] = []
        train_image_dict[track_id] = []
        high_quality_image = None
        high_quality_image_hold = None
        flag_t = -1
        flag_q = -1
        flag_train = -1
        track_id_data = {}
        for cam_id, frame, bbox in data:
            if cam_id not in track_id_data:
                track_id_data[cam_id] = {'min_frame': frame, 'max_frame': frame}
            else:
                track_id_data[cam_id]['min_frame'] = min(track_id_data[cam_id]['min_frame'], frame)
                track_id_data[cam_id]['max_frame'] = max(track_id_data[cam_id]['max_frame'], frame)

        for idx, (cam_id, frame, bbox) in enumerate(data):
            x1, y1, x2, y2 = bbox
            area = (x2 - x1) * (y2 - y1)
            if area <= 3500:
                continue

            txt_dir = os.path.join(txt_base_dir, f'imagesc00{cam_id}', 'labels_filtered', f'img{frame-1:06d}.txt')
            detect_gt_dict = load_detection_boxes(txt_dir)
            if not detect_gt_dict:
                continue

            has_high_iou = False
            for gt_bbox in detect_gt_dict:
                if iou([x1, y1, x2, y2], gt_bbox) > 0.9:
                    has_high_iou = True
                    break
            if not has_high_iou:
                continue

            occl_key = f'imagesc00{cam_id}'
            if occl_key in occlusion_area:
                if overlaps([x1, y1, x2, y2], occlusion_area[occl_key]):
                    continue

            if (track_id_data[cam_id]['max_frame'] - frame < 15) or (frame - track_id_data[cam_id]['min_frame'] < 15):
                continue

            if area >= 10000 and high_quality_image_hold is None:
                high_quality_image_hold = (cam_id, frame, bbox)
            else:
                if area >= 10000 and high_quality_image is None:
                    high_quality_image = (cam_id, frame, bbox)
            
            flag_q += 1
            flag_t += 1
            flag_train += 1

            if idx == len(data) - 1 and high_quality_image_hold is not None:
                query_image_dict[track_id].append(high_quality_image_hold)
                high_quality_image_hold = None
                continue

            if flag_q % 45 == 0:
                if area < 5000:
                    flag_q = -1
                else:
                    query_image_dict[track_id].append((cam_id, frame, bbox))
                    continue
            
            if flag_t % 5 == 0:
                test_image_dict[track_id].append((cam_id, frame, bbox))
                continue

            if flag_train % 3 == 0:
                train_image_dict[track_id].append((cam_id, frame, bbox))
                continue

    return test_image_dict,query_image_dict,train_image_dict


def train_dict_enrich(train_image_dict, sct_track_dict, occlusion_area, detect_merge_base_dir):
    """
    Enrich the train_image_dict with additional data from sct_track_dict.
    
    :param train_image_dict: Dictionary containing training images.
    :param sct_track_dict: Dictionary containing additional track data.
    :return: Enriched train_image_dict.
    """
    max_track_id = max(int(track_id) for track_id in train_image_dict.keys()) if train_image_dict else 1000
    txt_base_dir = Path(detect_merge_base_dir)
    for cam in sct_track_dict:
        cam_tracks = sct_track_dict[cam]
        for track_id, data in cam_tracks.items():
            if len(data) < 40:
                continue
            flag = -1
            high_quality_image = None
            track_id_data = {}
            for cam_id, frame, bbox in data:
                if cam_id not in track_id_data:
                    track_id_data[cam_id] = {'min_frame': frame, 'max_frame': frame}
                else:
                    track_id_data[cam_id]['min_frame'] = min(track_id_data[cam_id]['min_frame'], frame)
                    track_id_data[cam_id]['max_frame'] = max(track_id_data[cam_id]['max_frame'], frame)

            for idx, (cam_id, frame, bbox) in enumerate(data):
                x1, y1, x2, y2 = bbox
                area = (x2 - x1) * (y2 - y1)
                if area <= 3500:
                    continue

                txt_dir = os.path.join(txt_base_dir, f'imagesc00{cam_id}', 'labels_filtered', f'img{frame-1:06d}.txt')
                detect_gt_dict = load_detection_boxes(txt_dir)
                if not detect_gt_dict:
                    continue
                
                has_high_iou = False
                for gt_bbox in detect_gt_dict:
                    if iou([x1, y1, x2, y2], gt_bbox) > 0.9:
                        has_high_iou = True
                        break
                if not has_high_iou:
                    continue

                occl_key = f'imagesc00{cam_id}'
                if occl_key in occlusion_area:
                    if overlaps([x1, y1, x2, y2], occlusion_area[occl_key]):
                        continue

                if (track_id_data[cam_id]['max_frame'] - frame < 15) or (frame - track_id_data[cam_id]['min_frame'] < 15):
                    continue

                if area >= 10000 and high_quality_image is None:
                    high_quality_image = (cam_id, frame, bbox)
                
                flag += 1
                if flag == 0:
                    max_track_id += 1
                    train_image_dict[max_track_id] = []
                    if high_quality_image is not None:
                        train_image_dict[max_track_id].append(high_quality_image)
                        high_quality_image = None
                    train_image_dict[max_track_id].append((cam_id, frame, bbox))

                elif flag % 5 == 0:
                    if high_quality_image is not None:
                        train_image_dict[max_track_id].append(high_quality_image)
                        high_quality_image = None
                    train_image_dict[max_track_id].append((cam_id, frame, bbox))

    return train_image_dict


def save_data(test_image_dict, query_image_dict, train_image_dict, output_dir, detection_base_dir):

    base_dir = Path(detection_base_dir)
    txt_out_path = os.path.join(output_dir, "RoundaboutHD_Reid_GT.txt")
    train_txt_out_path = os.path.join(output_dir, "RoundaboutHD_Reid_Train.txt")
    img_output_dir = os.path.join(output_dir, "RoundaboutHD_Reid")
    test_image_dir = os.path.join(img_output_dir, "test_images")
    query_image_dir = os.path.join(img_output_dir, "query_images")
    train_image_dir = os.path.join(img_output_dir, "train_images")
    
    os.makedirs(img_output_dir, exist_ok=True)
    os.makedirs(test_image_dir, exist_ok=True)
    os.makedirs(query_image_dir, exist_ok=True)
    os.makedirs(train_image_dir, exist_ok=True)

    open(txt_out_path, 'w').close()
    open(train_txt_out_path, 'w').close()

    print(f"Output directory created at {img_output_dir}")
    print(f"Test images will be saved to {test_image_dir}")
    print(f"Query images will be saved to {query_image_dir}")
    print(f"Train images will be saved to {train_image_dir}")

    print(f'Total tracks in query_image_dict: {len(query_image_dict)}')
    print(f'Total tracks in train_image_dict: {len(train_image_dict)}')
    print(f'Total tracks in test_image_dict: {len(test_image_dict)}')

    print(f"Start data processing. Total tracks in test_image_dict: {len(test_image_dict)}")
    total_images = sum(len(images) for images in test_image_dict.values())
    print(f"Total images in test_image_dict: {total_images}")

    total_query_images = sum(len(images) for images in query_image_dict.values())
    print(f"Total images in query_image_dict: {total_query_images}")

    total_train_images = sum(len(images) for images in train_image_dict.values())
    print(f"Total images in train_image_dict: {total_train_images}")

    for track_id, data in tqdm(test_image_dict.items(), desc="Processing tracks"):
        for cam_id, frame, bbox in data:
            x1, y1, x2, y2 = bbox
            frame = frame - 1
            img_path = os.path.join(base_dir, f'imagesc00{cam_id}', 'img1', f'img{frame:06d}.jpg')
            frame_image = cv2.imread(img_path)
            if frame_image is None:
                print(f"Image not found: {img_path}")
                continue
            crop = frame_image[int(y1):int(y2), int(x1):int(x2)]
            image_filename = f"{int(track_id):04d}_cam{cam_id:02d}_{frame:06d}.jpg"
            save_path = os.path.join(test_image_dir, image_filename)
            cv2.imwrite(save_path, crop)
    print(f"Test images saved to {test_image_dir}")

    print(f"Start data processing. Total tracks in query_image_dict: {len(query_image_dict)}")
    total_images = sum(len(images) for images in query_image_dict.values())
    print(f"Total images in query_image_dict: {total_images}")

    for track_id, data in tqdm(query_image_dict.items(), desc="Processing query images"):
        for cam_id, frame, bbox in data:
            x1, y1, x2, y2 = bbox
            frame = frame - 1
            img_path = os.path.join(base_dir, f'imagesc00{cam_id}', 'img1', f'img{frame:06d}.jpg')
            frame_image = cv2.imread(img_path)
            if frame_image is None:
                print(f"Image not found: {img_path}")
                continue
            crop = frame_image[int(y1):int(y2), int(x1):int(x2)]
            image_filename = f"{int(track_id):04d}_cam{cam_id:02d}_{frame:06d}.jpg"
            save_path = os.path.join(query_image_dir, image_filename)
            cv2.imwrite(save_path, crop)
            with open(txt_out_path, 'a') as f:
                line = f'{image_filename.split(".")[0]} {track_id} {cam_id}\n'
                f.write(line)
    
    print(f"Start data processing. Total tracks in train_image_dict: {len(train_image_dict)}")
    for track_id, data in tqdm(train_image_dict.items(), desc="Processing train images"):
        for cam_id, frame, bbox in data:
            x1, y1, x2, y2 = bbox
            frame = frame - 1
            img_path = os.path.join(base_dir, f'imagesc00{cam_id}', 'img1', f'img{frame:06d}.jpg')
            frame_image = cv2.imread(img_path)
            if frame_image is None:
                print(f"Image not found: {img_path}")
                continue
            crop = frame_image[int(y1):int(y2), int(x1):int(x2)]
            image_filename = f"{int(track_id):04d}_cam{cam_id:02d}_{frame:06d}.jpg"
            save_path = os.path.join(train_image_dir, image_filename)
            cv2.imwrite(save_path, crop)
            with open(train_txt_out_path, 'a') as f:
                line = f'{image_filename.split(".")[0]} {track_id} {cam_id}\n'
                f.write(line)


def parse_args():
    parser = argparse.ArgumentParser(description='Create ReID subset data from MCVT annotations.')
    parser.add_argument(
        '--detect-merge-base-dir',
        default=os.getenv('DETECT_MERGE_BASE_DIR', './detect_merge'),
        help='Base directory that contains per-camera tracking and label files.',
    )
    parser.add_argument(
        '--detection-base-dir',
        default=os.getenv('DETECTION_BASE_DIR', './detection'),
        help='Base image directory that contains camera folders and img1.',
    )
    parser.add_argument('--reid-path', default='./utils/final_redict.json', help='Path to reid json file.')
    parser.add_argument('--ground-truth-path', default='Multi_CAM_Ground_Turth.txt', help='Path to MCVT ground truth txt file.')
    parser.add_argument(
        '--output-dir',
        default=os.getenv('REID_OUTPUT_DIR', './reid_subset_output'),
        help='Directory to save generated ReID subset outputs.',
    )
    parser.add_argument(
        '--cams',
        nargs='+',
        default=['imagesc001', 'imagesc002', 'imagesc003', 'imagesc004'],
        help='Camera folder names to process.',
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    occlusion_area = {}
    occlusion_area['imagesc001'] = (1542, 86, 2012, 350)
    occlusion_area['imagesc002'] = (1704, 398, 2102, 604)
    occlusion_area['imagesc003'] = (1746, 236, 1948, 442)
    occlusion_area['imagesc004'] = (1722, 510, 2040, 652)

    with open(args.reid_path, 'r') as f:
        reid_dict = json.load(f)
    ground_truth_path = Path(args.ground_truth_path)
    output_dir = Path(args.output_dir)

    track_dict = read_txt(ground_truth_path)
    if not track_dict:
        print("Ground truth file missing or empty. Exiting.")
        sys.exit(1)

    test_image_dict, query_image_dict, train_image_dict = filter_data(
        track_dict,
        occlusion_area,
        args.detect_merge_base_dir,
    )
    sct_track_dict = gen_sct_track_dict(reid_dict, args.detect_merge_base_dir, args.cams)

    for cam in sct_track_dict:
        cam_tracks = sct_track_dict[cam]
        print(f"Processing camera {cam} with {len(cam_tracks)} tracks.")

    train_image_dict = train_dict_enrich(
        train_image_dict,
        sct_track_dict,
        occlusion_area,
        args.detect_merge_base_dir,
    )
    save_data(
        test_image_dict,
        query_image_dict,
        train_image_dict,
        output_dir,
        args.detection_base_dir,
    )