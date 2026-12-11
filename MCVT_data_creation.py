"""Generate multi-camera ground truth from SCT labels and an Excel workbook."""

import argparse
import json
import os

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCT_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), 'RoundaboutHD')

def format_detection_line(cam_num, info, id_index):
    """
    Formats a detection into a line with the following fields:
      camera_id, obj_id, frame_id, xmin, ymin, width, height, xworld, yworld
    Expects 'info' to be a tuple: (frame, [x1, y1, x2, y2], cls).
    Here, xworld and yworld are fixed to -1.
    """
    frame_num = int(info[0])
    bbox = info[1]
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    xworld = -1
    yworld = -1
    line = f"{cam_num} {id_index} {frame_num} {x1:.2f} {y1:.2f} {width:.2f} {height:.2f} {xworld} {yworld}"
    return line

def read_tracks(cam_id, sct_dir=SCT_DIR):
    data = {}
    filepath = os.path.join(sct_dir, f'imagesc{cam_id:03d}', 'SCT', 'SCT_GT.txt')
    with open(filepath) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 7:
                continue
            frame, track_id = (int(float(value)) for value in parts[:2])
            bbox = list(map(float, parts[2:6]))
            cls = int(float(parts[6]))
            data.setdefault(track_id, []).append((frame, bbox, cls))
    return data

def read_links(xls):
    """
    Returns every annotated link as ((cam_in, track_in), (cam_out, track_out)).
    Sheet '2 → 3': Inlet is the SCT id in camera 2, Exit is the SCT id in camera 3 (NaN = not re-found).
    """
    links = []
    for sheetname in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheetname)
        cam_in = int(sheetname[0])
        cam_out = int(sheetname[-1])
        n_before = len(links)
        for track_in, track_out in zip(df['Inlet'], df['Exit']):
            if pd.isna(track_in) or pd.isna(track_out):
                continue
            # Exit is a float column whenever it contains NaN, so cast to int.
            links.append(((cam_in, int(track_in)), (cam_out, int(track_out))))
        print(f"Sheet {sheetname}: {len(links) - n_before} links from {len(df)} rows.")
    return links

def build_reid_dict(links):
    """
    Gives every (cam, track) connected through any chain of links the same global id.
    A vehicle may own several SCT tracks in one camera (it leaves and comes back).
    Returns {cam_id: {track_id: {'ori_id': track_id, 'new_id': global_id}}}; global ids start at 1.
    """
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for node_a, node_b in links:
        parent[find(node_a)] = find(node_b)

    new_ids = {}
    reid_dict = {}
    for link in links:
        for cam_id, track_id in link:
            new_id = new_ids.setdefault(find((cam_id, track_id)), len(new_ids) + 1)
            reid_dict.setdefault(cam_id, {})[track_id] = {'ori_id': track_id, 'new_id': new_id}
    return {cam_id: dict(sorted(tracks.items())) for cam_id, tracks in sorted(reid_dict.items())}

def vehicle_number_count(reid_dict):
    """Print the number of linked tracks per camera and unique global IDs."""
    vehicle_ids = set()
    for cam_id, tracks in reid_dict.items():
        vehicle_ids.update(data['new_id'] for data in tracks.values())
        print(f"Camera {cam_id}: {len(tracks)} linked SCT tracks.")

    print(f"Total unique vehicles across all cameras: {len(vehicle_ids)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create MCVT ground truth data from Excel file.')
    parser.add_argument('file_path', help='Path to the camera-pair Excel workbook')
    parser.add_argument('--sct-dir', default=SCT_DIR,
                        help=f'Dataset directory holding imagesc00X/SCT/SCT_GT.txt (default: {SCT_DIR})')
    args = parser.parse_args()

    with pd.ExcelFile(args.file_path) as xls:
        links = read_links(xls)
    print('Data read complete.')
    final_redict = build_reid_dict(links)
    try:
        sct_tracks = {cam_id: read_tracks(cam_id, args.sct_dir) for cam_id in final_redict}
    except FileNotFoundError as error:
        parser.error(f'SCT file not found: {error.filename}')

    with open('final_redict.json', 'w') as f:
        json.dump(final_redict, f, indent=2)
    print("reid_dict merge complete. . . ")
    print('Writing to Multi_CAM_Ground_Turth.txt...')

    vehicle_number_count(final_redict)

    with open('Multi_CAM_Ground_Turth.txt', 'w') as f:
        for cam_id, tracks in final_redict.items():
            print(f"Camera ID: {cam_id}")
            trackletdata = sct_tracks[cam_id]
            for track_id, data in tracks.items():
                ori_id = data['ori_id']
                new_id = data['new_id']
                if ori_id in trackletdata:
                    info = trackletdata[ori_id]
                    for item in info:
                        line = format_detection_line(cam_id, item, new_id)
                        f.write(line + '\n')
                else:
                    print(f"Warning: camera {cam_id} track {ori_id} is in the Excel but not in the SCT file, skipped.")
