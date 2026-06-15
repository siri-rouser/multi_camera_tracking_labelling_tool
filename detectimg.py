"""YOLOv12x detection adapted for carmel dataset (c001-c004)."""
import ultralytics
from ultralytics import YOLO
from pathlib import Path
import cv2
import os
import numpy as np
import sys
sys.path.append('../../')
import pickle

seqs = ['c001', 'c002', 'c003', 'c004']

# Keep paths configurable for open-source safety.
model_path = os.getenv('YOLO_MODEL_PATH', 'yolov12x.pt')
model = YOLO(model_path)

vehicles = [2, 3, 5, 7]

base_source = os.getenv('DETECT_BASE_SOURCE', './data/carmel')
base_save = os.getenv('DETECT_BASE_SAVE', './detect_merge')

for seq in seqs:
    source = f'{base_source}/{seq}/img1/'
    save_txt = True
    save_dir = Path(Path(base_save) / Path(seq))
    (save_dir / 'labels' if save_txt else save_dir).mkdir(parents=True, exist_ok=True)

    save_img = True
    dataset = ultralytics.data.loaders.LoadImagesAndVideos(source)

    out_dict = dict()

    for path, img0, vid_cap in dataset:
        img = np.array(img0[0], dtype=np.uint8)
        result = model(img, conf=0.2, agnostic_nms=True, save_txt=True, imgsz=1280, classes=vehicles, iou=0.45)
        p = Path(path[0])
        save_path = str(save_dir / 'dets_debug' / p.name)
        txt_path = str(save_dir / 'labels' / p.stem) + ('' if dataset.mode == 'image' else f'_{frame}')
        txt_path_data = str(save_dir / 'labels_xy' / p.stem) + ('' if dataset.mode == 'image' else f'_{frame}')
        det_path = str(save_dir / 'dets' / p.stem)

        if not os.path.isdir(str(save_dir / 'dets')):
            os.makedirs(str(save_dir / 'dets'))
        if not os.path.isdir(str(save_dir / 'dets_debug')):
            os.makedirs(str(save_dir / 'dets_debug'))
        if not os.path.isdir(str(save_dir / 'labels_xy')):
            os.makedirs(str(save_dir / 'labels_xy'))

        central_data = []
        xy_data = []

        for i, result in enumerate(result):
            p, s, im0, frame = path, '', img0, getattr(dataset, 'frame', 0)
            p = Path(p[0])

            if len(result):
                img_copy = np.copy(img0)
                det_num = 0

                for res in result:
                    x1 = res.boxes.data.tolist()[0][0]
                    y1 = res.boxes.data.tolist()[0][1]
                    x2 = res.boxes.data.tolist()[0][2]
                    y2 = res.boxes.data.tolist()[0][3]
                    score = res.boxes.data.tolist()[0][4]
                    class_id = res.boxes.data.tolist()[0][5]

                    x_center = (x1 + x2) / 2
                    y_center = (y1 + y2) / 2
                    width = x2 - x1
                    height = y2 - y1

                    line = f"{class_id} {x_center} {y_center} {width} {height} {score}\n"
                    central_data.append(line)

                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    line_data = f"{class_id} {x1} {y1} {x2} {y2} {score}\n"
                    xy_data.append(line_data)

                    det_name = p.stem + "_{:0>3d}".format(det_num)
                    det_img_path = det_path + "_{:0>3d}.png".format(det_num)
                    det_class = -1
                    det_conf = []
                    cv2.imwrite(det_img_path, img[y1:y2, x1:x2])
                    out_dict[det_name] = {
                        'bbox': (x1, y1, x2, y2),
                        'frame': p.stem,
                        'id': det_num,
                        'imgname': det_name + ".png",
                        'class': det_class,
                        'conf': det_conf
                    }

                    det_num += 1
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

                if save_img:
                    if dataset.mode == 'image':
                        cv2.imwrite(save_path, img)

        if save_txt:
            with open(txt_path + '.txt', 'w') as f:
                f.writelines(central_data)
            with open(txt_path_data + '.txt', 'w') as f:
                f.writelines(xy_data)

    if save_txt or save_img:
        s = f"\n{len(list(save_dir.glob('labels/*.txt')))} labels saved to {save_dir / 'labels'}" if save_txt else ''
        print(f"Results saved to {save_dir}{s}")

    pickle.dump(out_dict, open(str(save_dir / f'{seq}_dets.pkl'), 'wb'))
