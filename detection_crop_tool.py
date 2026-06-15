import cv2
import os
import pickle
import argparse

parser = argparse.ArgumentParser(description="Crop detections from images based on filtered labels.")
parser.add_argument('--seqs', nargs='+', required=True, help="List of sequences to process.")
parser.add_argument(
    '--base-img-dir',
    default=os.getenv('DETECTION_BASE_DIR', './detection'),
    help='Base detection image directory containing <seq>/img1.',
)
parser.add_argument(
    '--base-merge-dir',
    default=os.getenv('DETECT_MERGE_BASE_DIR', './detect_merge'),
    help='Base directory containing per-sequence labels and outputs.',
)
parser.add_argument('--input-label-subdir', default='labels_sct2det', help='Input labels subdir under each sequence.')
parser.add_argument('--output-dets-subdir', default='dets_sct2det', help='Output cropped detections subdir under each sequence.')
parser.add_argument('--output-pkl-suffix', default='_sct2dets.pkl', help='Suffix for output pickle filename.')
args = parser.parse_args()

seqs = args.seqs
base_img_dir = args.base_img_dir
base_label_dir = args.base_merge_dir
input_label_subdir = args.input_label_subdir
output_dets_subdir = args.output_dets_subdir
output_pkl_suffix = args.output_pkl_suffix

for seq in seqs:
    out_dict = {}
    img_dir = os.path.join(base_img_dir, seq, 'img1')
    label_filtered_dir = os.path.join(base_label_dir, seq, input_label_subdir)
    output_dir = os.path.join(base_label_dir, seq, output_dets_subdir)

    if not os.path.isdir(img_dir):
        print(f"Image directory not found: {img_dir}. Skipping {seq}.")
        continue
    if not os.path.isdir(label_filtered_dir):
        print(f"Label directory not found: {label_filtered_dir}. Skipping {seq}.")
        continue

    os.makedirs(output_dir, exist_ok=True)

    label_files = sorted(os.listdir(label_filtered_dir))
    for label_file in label_files:
        base_name, ext = os.path.splitext(label_file)
        label_path = os.path.join(label_filtered_dir, label_file)

        possible_extensions = ['.jpg', '.png', '.jpeg']
        img_path = None
        for ext in possible_extensions:
            temp_path = os.path.join(img_dir, base_name + ext)
            if os.path.exists(temp_path):
                img_path = temp_path
                break
        if img_path is None:
            print(f"Image for {base_name} not found in {img_dir}. Skipping.")
            continue
        
        img = cv2.imread(img_path)
        if img is None:
            print(f"Failed to read image {img_path}.")
            continue

        with open(label_path, 'r') as f:
            lines = f.readlines()

        det_num = 1
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            cls_id = int(float(parts[0]))
            x1 = int(float(parts[1]))
            y1 = int(float(parts[2]))
            x2 = int(float(parts[3]))
            y2 = int(float(parts[4]))
            conf = float(parts[5])
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img.shape[1], x2)
            y2 = min(img.shape[0], y2)

            crop_img = img[y1:y2, x1:x2]
            if crop_img.size == 0:
                print(f"Warning: empty crop for {base_name} bbox {det_num}. Skipping this bbox.")
                continue

            det_img_name = f"{base_name}_{det_num:03d}.png"
            out_dict[det_img_name[:-4]] = {
                    'bbox': (x1, y1, x2, y2),
                    'frame': base_name,
                    'id': det_num,
                    'imgname': det_img_name,
                    'class': cls_id,
                    'conf': conf
                }
            det_img_path = os.path.join(output_dir, det_img_name)
            cv2.imwrite(det_img_path, crop_img)
            print(f"Saved cropped image: {det_img_path}")
            det_num += 1

    output_pkl_path = os.path.join(base_label_dir, seq, f'{seq}{output_pkl_suffix}')
    with open(output_pkl_path, 'wb') as pkl_file:
        pickle.dump(out_dict, pkl_file)

print("Cropping completed.")
