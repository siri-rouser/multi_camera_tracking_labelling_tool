'''
Builds the SCT-local-id -> MCVT-global-id map from the SCT ground truth and the MCVT ground truth.

Output (JSON): {camera_id: {sct_track_id: mcvt_global_id or null}}. null = the SCT track is not part of the MCVT ground truth.
The two files are matched box by box, so a ground truth built from a different SCT version is reported instead of mapped.
'''

import argparse
import json
import os
import sys
from collections import defaultdict

from MCVT_data_creation import SCT_DIR, format_detection_line, read_tracks

CAMERAS = (1, 2, 3, 4)
GT_NAME = 'Multi_CAM_Ground_Turth.txt'
DEFAULT_OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sct_track_2_mcvt_track.json')


def index_sct_boxes(sct_dir):
    """Returns ({cam: [track ids]}, {(cam, frame, x, y, w, h): track id}) with boxes keyed by the text the GT writer emits."""
    tracks_per_cam, owner, ambiguous = {}, {}, []
    for cam in CAMERAS:
        tracks = read_tracks(cam, sct_dir)
        tracks_per_cam[cam] = sorted(tracks)
        for track_id, detections in tracks.items():
            for detection in detections:
                parts = format_detection_line(cam, detection, 0).split()
                key = (parts[0], *parts[2:7])
                if owner.setdefault(key, track_id) != track_id:
                    ambiguous.append(key)
    if ambiguous:
        sys.exit(f'{len(ambiguous)} SCT boxes are identical in two tracks, cannot map by box. First: {ambiguous[0]}')
    return tracks_per_cam, owner


def build_map(sct_dir, gt_path):
    tracks_per_cam, owner = index_sct_boxes(sct_dir)

    global_ids = defaultdict(set)  # (cam, sct track) -> global ids seen on its boxes
    unmatched = []
    with open(gt_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 7:
                continue
            track_id = owner.get((parts[0], *parts[2:7]))
            if track_id is None:
                unmatched.append(line.strip())
            else:
                global_ids[(int(parts[0]), track_id)].add(int(parts[1]))

    problems = []
    if unmatched:
        problems.append(f'{len(unmatched)} ground-truth rows are not in the SCT files (built from another SCT version?). First: {unmatched[0]}')
    conflicts = {node: ids for node, ids in global_ids.items() if len(ids) > 1}
    for (cam, track_id), ids in sorted(conflicts.items()):
        problems.append(f'camera {cam} SCT track {track_id} appears under several global ids: {sorted(ids)}')
    if problems:
        sys.exit('Not writing the map:\n  ' + '\n  '.join(problems))

    return {cam: {track_id: next(iter(global_ids[(cam, track_id)]), None) for track_id in tracks_per_cam[cam]}
            for cam in CAMERAS}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create the SCT track id -> MCVT global id map.')
    parser.add_argument('--sct-dir', default=SCT_DIR, help=f'Dataset directory holding imagesc00X/SCT/SCT_GT.txt (default: {SCT_DIR})')
    parser.add_argument('--mcvt-gt', default=None, help=f'MCVT ground truth txt (default: <sct-dir>/{GT_NAME})')
    parser.add_argument('--output', default=DEFAULT_OUTPUT, help=f'Output json (default: {DEFAULT_OUTPUT})')
    args = parser.parse_args()
    gt_path = args.mcvt_gt or os.path.join(args.sct_dir, GT_NAME)
    try:
        sct_to_mcvt = build_map(args.sct_dir, gt_path)
    except FileNotFoundError as error:
        parser.error(f'Input file not found: {error.filename}')
    with open(args.output, 'w') as f:
        json.dump(sct_to_mcvt, f, indent=2)

    for cam, mapping in sct_to_mcvt.items():
        linked = sum(1 for g in mapping.values() if g is not None)
        print(f'Camera {cam}: {len(mapping)} SCT tracks, {linked} with a global id, {len(mapping) - linked} without')
    print(f'{len({g for m in sct_to_mcvt.values() for g in m.values() if g is not None})} global ids -> {args.output}')
