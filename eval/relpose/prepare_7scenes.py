"""Build a held-out camera-pose set from the 7-Scenes test split, in the ScanNet relpose layout.

7-Scenes (Microsoft RGB-D, 7 indoor scenes) is in neither CUT3R's nor our training data,
unlike the ScanNet benchmark scenes. Each test sequence is subsampled every STRIDE frames:

    data/7scenes_pose/<scene>_seq-XX/color_90/frame_XXXXXX.jpg
    data/7scenes_pose/<scene>_seq-XX/pose_90.txt     (camera-to-world, 12 values per line)

Usage:  python eval/relpose/prepare_7scenes.py [--src data/7scenes] [--dst data/7scenes_pose] [--stride 20]
"""
import argparse, glob, os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/7scenes")
ap.add_argument("--dst", default="data/7scenes_pose")
ap.add_argument("--stride", type=int, default=20)
a = ap.parse_args()

n_seq = 0
for scene in sorted(os.listdir(a.src)):
    split = os.path.join(a.src, scene, "TestSplit.txt")
    if not os.path.isfile(split):
        continue
    for line in open(split).read().split():
        seq = "seq-" + "".join(c for c in line if c.isdigit()).zfill(2)
        src = os.path.join(a.src, scene, seq)
        frames = sorted(glob.glob(os.path.join(src, "frame-*.color.png")))
        if not frames:
            print("missing", src)
            continue
        out = os.path.join(a.dst, f"{scene}_{seq}")
        os.makedirs(os.path.join(out, "color_90"), exist_ok=True)
        rows = []
        for f in frames[:: a.stride]:
            idx = int(os.path.basename(f).split("-")[1].split(".")[0])
            pose = np.loadtxt(f.replace(".color.png", ".pose.txt"))
            assert pose.shape == (4, 4) and np.isfinite(pose).all(), f
            cv2.imwrite(os.path.join(out, "color_90", f"frame_{idx:06d}.jpg"), cv2.imread(f),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append(pose[:3].reshape(-1))
        np.savetxt(os.path.join(out, "pose_90.txt"), np.array(rows), fmt="%.8f")
        n_seq += 1
        print(f"{scene}_{seq}: {len(rows)} frames")
print(f"{n_seq} sequences -> {a.dst}")
