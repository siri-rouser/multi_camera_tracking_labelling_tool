#!/usr/bin/env python3
"""
sct_correction.py ────────────────

An interactive CLI tool for post‑processing MOT tracking results.

Features
========
1. **Integrate (merge) two tracklets**  
   *Prompts*: `i`, then `trackid1`, `trackid2`  
   The detections of `trackid2` are merged into `trackid1`. On overlapping
   frames, the larger bounding box is kept. Short gaps are filled by linear
   interpolation according to `--max_gap`. `trackid2` is removed.
2. **Delete a tracklet**  
   *Prompts*: `d`, then `trackid`.
3. **Write results**
   *Prompt*: `w` – saves the edited tracks to a new TXT file.
4. **Quit without saving**  
   *Prompt*: `q`.

Example
-------
```bash
python sct_correction.py tracking.txt --output_prefix edited_tracks
```
This opens an interactive session. Enter `w` to save `edited_tracks.txt`.

Dependencies: `opencv‑python` ≥4.8, `numpy`, `tqdm` (for progress bar).
"""

import argparse
import os
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

BBox = List[float]                 # [x1, y1, x2, y2]
Det  = Tuple[int, BBox, int]       # (frame, bbox, cls)
Track = List[Det]                  # list of detections sorted by frame
Tracks = Dict[int, Track]          # track_id -> Track

# ────────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ────────────────────────────────────────────────────────────────────────────────

def linear_interpolate(b1: BBox, b2: BBox, alpha: float) -> BBox:
    """Linear interpolation between *b1* and *b2* (alpha∈[0,1])."""
    return [b1[i] + alpha * (b2[i] - b1[i]) for i in range(4)]


def break_tracklet(tracks: Tracks, track_id: int, frame_id: int) -> None:
    """Break tracklet *track_id* at *frame_id*."""
    track = tracks[track_id]
    # find the frame to break at
    for i, (f, _, _) in enumerate(track):
        if f == frame_id:
            break
    else:
        print("✗ Frame ID not found in track.")
        return
    # split the track into two parts
    new_track = track[i:]
    tracks[track_id] = track[:i]
    tracks[int(-1*track_id)] = new_track  # new track ID
    print(f"✓ Track {track_id} broken at frame {frame_id} into new track with track_id {-1*track_id}.")


def interpolate_track(track: Track, max_gap: int = 10) -> Track:
    """Fill small gaps inside *track* by linear bbox interpolation."""
    if len(track) < 2:
        return track
    full: Track = []
    for (f_i, bb_i, cls_i), (f_j, bb_j, _) in zip(track[:-1], track[1:]):
        full.append((f_i, bb_i, cls_i))
        gap = f_j - f_i
        if 1 < gap <= max_gap:  # only interpolate reasonable gaps
            for f in range(f_i + 1, f_j):
                a = (f - f_i) / (f_j - f_i)
                full.append((f, linear_interpolate(bb_i, bb_j, a), cls_i))
    full.append(track[-1])
    return sorted(full, key=lambda x: x[0])


def box_area(bb: BBox) -> float:
    return (bb[2] - bb[0]) * (bb[3] - bb[1])


def merge_tracks(tracks: Tracks, id_keep: int, id_merge: int, max_gap: int) -> None:
    """Merge *id_merge* into *id_keep* and interpolate inside the new track."""
    if id_keep not in tracks or id_merge not in tracks:
        print("✗ One of the specified track IDs does not exist.")
        return
    # A frame present in both tracklets must end up with one box: keep the larger.
    by_frame: Dict[int, Det] = {}
    for det in tracks[id_keep] + tracks[id_merge]:
        kept = by_frame.get(det[0])
        if kept is None or box_area(det[1]) > box_area(kept[1]):
            by_frame[det[0]] = det
    n_overlap = len(tracks[id_keep]) + len(tracks[id_merge]) - len(by_frame)
    if n_overlap:
        print(f"! Tracks {id_keep} and {id_merge} overlap in {n_overlap} frames; kept the larger box in each.")
    merged = sorted(by_frame.values(), key=lambda x: x[0])
    merged = interpolate_track(merged, max_gap)
    tracks[id_keep] = merged
    del tracks[id_merge]
    print(f"✓ Track {id_merge} merged into {id_keep} ‑ total detections: {len(merged)}")


def load_tracks(txt_path: str) -> Tracks:
    """Read MOT text file → dict of tracks."""
    tracks: Tracks = {}
    with open(txt_path, "r") as fh:
        for ln in fh:
            if ln.strip() == "":
                continue
            parts = ln.split()
            if len(parts) < 7:
                continue
            f, tid = int(float(parts[0])), int(float(parts[1]))
            bb = list(map(float, parts[2:6]))
            cls = int(float(parts[6]))
            tracks.setdefault(tid, []).append((f, bb, cls))
    # sort
    for tid in tracks:
        tracks[tid] = sorted(tracks[tid], key=lambda x: x[0])
    return tracks


def save_tracks(tracks: Tracks, out_txt: str) -> None:
    with open(out_txt, "w") as fh:
        for tid, dets in tracks.items():
            for f, bb, cls in dets:
                fh.write(f"{f} {tid} {bb[0]:.2f} {bb[1]:.2f} {bb[2]:.2f} {bb[3]:.2f} {cls}\n")
    print(f"✓ Results saved to {out_txt}")


def render_video(tracks: Tracks, img_dir: str, img_pattern: str, fps: int, out_mp4: str):
    all_frames = sorted({f-1 for trk in tracks.values() for f, _, _ in trk}) # f-1 to match 0-based indexing
    print(all_frames)
    if not all_frames:
        print("✗ No frames found – skipping video.")
        return

    first_img_path = os.path.join(img_dir, img_pattern % all_frames[0])
    print(f"Reading first image from {first_img_path} …")
    first_img = cv2.imread(first_img_path)
    if first_img is None:
        print(f"✗ Cannot open first image at {first_img_path}; video skipped.")
        return

    h, w = first_img.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_mp4, fourcc, fps, (w, h))

    colour_map = {}
    np.random.seed(42)

    print("Rendering video …")
    for f in tqdm(all_frames):
        img_path = os.path.join(img_dir, img_pattern % f)
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        # draw
        for tid, dets in tracks.items():
            for fr, bb, cls in dets:
                if fr != f:
                    continue
                colour = colour_map.setdefault(tid, tuple(int(c) for c in np.random.randint(0, 255, 3)))
                x1, y1, x2, y2 = map(int, bb)
                cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
                cv2.putText(frame, str(tid), (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 1.5, colour, 2)
        vw.write(frame)
    vw.release()
    print(f"✓ Video written to {out_mp4}")

# ────────────────────────────────────────────────────────────────────────────────
# Main interactive loop
# ────────────────────────────────────────────────────────────────────────────────

def interactive_session(tracks: Tracks, args):
    print("Loaded", len(tracks), "tracks.")
    while True:
        cmd = input("[i]ntegrate, [d]elete, [b]reak, [w]rite & quit, [Q]uit: ").strip().lower()
        if cmd == "i":
            try:
                t1 = int(input("  trackid1 (kept): "))
                t2 = int(input("  trackid2 (merged → trackid1): "))
                merge_tracks(tracks, t1, t2, args.max_gap)
            except ValueError:
                print("✗ Invalid input; IDs must be integers.")
        elif cmd == "d":
            try:
                t = int(input("  trackid to delete: "))
                if tracks.pop(t, None) is not None:
                    print(f"✓ Track {t} deleted.")
                else:
                    print("✗ Track ID not found.")
            except ValueError:
                print("✗ Invalid input; ID must be integer.")
        elif cmd == "w":
            save_tracks(tracks, f"{args.output_prefix}.txt")
            break
        elif cmd == "q":
            print("Exiting without saving …")
            break
        elif cmd == "b":
            try:
                t = int(input("  trackid to break: "))
                if t in tracks:
                    print(f"✓ Track {t} exists.")
                    for f, bb, cls in tracks[t]:
                        print(f"  Frame {f}: {bb} (class {cls})")
                else:
                    print("✗ Track ID not found.")
                frame_id = int(input("  frame to break at: "))
                if frame_id in [f for f, _, _ in tracks[t]]:
                    print(f"✓ Frame {frame_id} exists in track {t}.")
                    break_tracklet(tracks, t, frame_id)
                else:
                    print("✗ Frame ID not found in track.")
            except ValueError:
                print("✗ Invalid input; ID must be integer.")
        else:
            print("✗ Unknown command.")

# ────────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(description="Interactive post‑processing for MOT tracklets.")
    ap.add_argument("tracking_txt", help="Input tracking result file (frame trackID x1 y1 x2 y2 class).")
    ap.add_argument("--img_pattern", default="img%06d.jpg", help="Printf‑style pattern for image names (default: %%06d.jpg).")
    ap.add_argument("--output_prefix", help="Output path without the .txt extension (default: corrected_mot_<input filename>).")
    ap.add_argument("--max_gap", type=int, default=150, help="Largest frame difference to interpolate (default: 150).")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.output_prefix is None:
        input_stem = os.path.splitext(os.path.basename(args.tracking_txt))[0]
        args.output_prefix = f'corrected_mot_{input_stem}'
    if not os.path.isfile(args.tracking_txt):
        sys.exit(f"Tracking file {args.tracking_txt} not found.")
    tracks = load_tracks(args.tracking_txt)
    print(f"Loaded {len(tracks)} tracks from {args.tracking_txt}.")
    interactive_session(tracks, args)


if __name__ == "__main__":
    main()
