import cv2
import os
import argparse

parser = argparse.ArgumentParser(description="Process detection results.")
parser.add_argument('--seqs', nargs='+', required=True, help="List of sequences to process.")
parser.add_argument(
    '--base-img-dir',
    default=os.getenv('DETECTION_BASE_DIR', './detection'),
    help='Base detection image directory containing <seq>/img1.',
)
parser.add_argument(
    '--base-merge-dir',
    default=os.getenv('DETECT_MERGE_BASE_DIR', './detect_merge'),
    help='Base directory containing per-sequence outputs.',
)
parser.add_argument('--input-label-subdir', default='labels_corrected', help='Input label subdir under each sequence.')
parser.add_argument('--output-label-subdir', default='labels_filtered', help='Output label subdir under each sequence.')
parser.add_argument('--video-subdir', default='video', help='Video output subdir under each sequence.')
parser.add_argument('--conf-threshold', type=float, default=0.35, help='Minimum confidence threshold.')
parser.add_argument('--area-threshold', type=int, default=900, help='Minimum bbox area threshold in pixels.')
parser.add_argument('--fps', type=float, default=15, help='Output video FPS.')
args = parser.parse_args()

seqs = args.seqs
base_img_dir = args.base_img_dir
base_merge_dir = args.base_merge_dir
input_label_subdir = args.input_label_subdir
output_label_subdir = args.output_label_subdir
video_subdir = args.video_subdir
conf_threshold = args.conf_threshold
area_threshold = args.area_threshold
fps = args.fps

for seq in seqs:
    img_dir = os.path.join(base_img_dir, seq, 'img1')
    seq_merge_dir = os.path.join(base_merge_dir, seq)
    label_dir = os.path.join(seq_merge_dir, input_label_subdir)
    output_label_dir = os.path.join(seq_merge_dir, output_label_subdir)
    video_output_dir = os.path.join(seq_merge_dir, video_subdir)

    if not os.path.isdir(img_dir):
        print(f"Image directory not found: {img_dir}. Skipping {seq}.")
        continue
    if not os.path.isdir(label_dir):
        print(f"Label directory not found: {label_dir}. Skipping {seq}.")
        continue
    
    os.makedirs(output_label_dir, exist_ok=True)
    os.makedirs(video_output_dir, exist_ok=True)
    
    img_files = sorted(os.listdir(img_dir))
    if not img_files:
        print(f"No images found in {img_dir} for sequence {seq}.")
        continue

    first_img_path = os.path.join(img_dir, img_files[0])
    first_img = cv2.imread(first_img_path)
    if first_img is None:
        print(f"Could not read {first_img_path}.")
        continue
    height, width, _ = first_img.shape

    video_output_path = os.path.join(video_output_dir, f"{seq}.avi")
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(video_output_path, fourcc, fps, (width, height))

    for img_file in img_files:
        img_path = os.path.join(img_dir, img_file)

        label_file = os.path.join(label_dir, img_file.rsplit('.', 1)[0] + '.txt')
        output_label_file = os.path.join(output_label_dir, img_file.rsplit('.', 1)[0] + '.txt')

        img = cv2.imread(img_path)
        if img is None:
            print(f"Failed to read image {img_path}. Skipping.")
            continue

        filtered_bboxes = []
        if os.path.exists(label_file):
            with open(label_file, 'r') as f:
                lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 6:
                    continue
                cls_id = int(parts[0])
                x1 = int(float(parts[1]))
                y1 = int(float(parts[2]))
                x2 = int(float(parts[3]))
                y2 = int(float(parts[4]))
                conf = float(parts[5])
                area = (x2 - x1) * (y2 - y1)
                if conf < conf_threshold or area < area_threshold:
                    print(f"Filtered bbox: {cls_id} {x1} {y1} {x2} {y2} {conf:.2f}")
                    continue
                else:
                    filtered_bboxes.append((cls_id, x1, y1, x2, y2, conf))

            with open(output_label_file, 'w') as f:
                for bbox in filtered_bboxes:
                    cls_id, x1, y1, x2, y2, conf = bbox
                    f.write(f"{cls_id} {x1} {y1} {x2} {y2} {conf:.2f}\n")
        else:
            print(f"Label file {label_file} not found. Skipping filtering for this image.")

        for bbox in filtered_bboxes:
            cls_id, x1, y1, x2, y2, conf = bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, f'Class {cls_id}', (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        out.write(img)

    out.release()
    print(f"Processed sequence {seq} and saved video to {video_output_path}")
