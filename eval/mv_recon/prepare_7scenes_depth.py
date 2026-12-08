"""Register 7-Scenes Kinect depth to the RGB camera (frame-*.depth.proj.png), as SimpleRecon's
data_scripts/7scenes_preprocessing.py does (same calibration, same z-buffer), vectorised.
Only the test split, and only frames whose index is a multiple of EVERY (mv_recon uses kf_every=200).

Usage:  python eval/mv_recon/prepare_7scenes_depth.py [--root data/7scenes] [--every 20]
"""
import argparse, glob, os
import numpy as np
from PIL import Image

D_TO_RGB = np.array([
    [9.9996518012567637e-01, 2.6765126468950343e-03, -7.9041012313000904e-03, -2.5558943178152542e-02],
    [-2.7409311281316700e-03, 9.9996302803027592e-01, -8.1504520778013286e-03, 1.0109636268061706e-04],
    [7.8819942130445332e-03, 8.1718328771890631e-03, 9.9993554558014031e-01, 2.0318321729487039e-03],
    [0, 0, 0, 1]])
F_RGB, F_D, W, H = 525.0, 585.0, 640, 480


def register(depth_mm):
    d = depth_mm.astype(np.float32) / 1000
    h, w = d.shape
    ys, xs = np.mgrid[0:h, 0:w]
    m = (d > 0) & (d < 100)
    z = d[m]
    pts = np.stack([(xs[m] + 0.5 - w / 2) / F_D * z, (ys[m] + 0.5 - h / 2) / F_D * z, z, np.ones_like(z)])
    pts = D_TO_RGB @ pts
    z = pts[2]
    x = np.rint(pts[0] / z * F_RGB + W / 2).astype(int)
    y = np.rint(pts[1] / z * F_RGB + H / 2).astype(int)
    ok = (x >= 0) & (y >= 0) & (y < h) & (x < w)
    out = np.full((H, W), 2e3, np.float32)
    np.minimum.at(out, (y[ok], x[ok]), z[ok].astype(np.float32))
    out[out > 1e3] = 0
    return (1000 * out).astype(np.uint16)


ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/7scenes")
ap.add_argument("--every", type=int, default=20)
a = ap.parse_args()
n = 0
for scene in sorted(os.listdir(a.root)):
    split = os.path.join(a.root, scene, "TestSplit.txt")
    if not os.path.isfile(split):
        continue
    for line in open(split).read().split():
        seq = os.path.join(a.root, scene, "seq-" + "".join(c for c in line if c.isdigit()).zfill(2))
        for f in sorted(glob.glob(os.path.join(seq, "frame-*.depth.png"))):
            if int(os.path.basename(f).split("-")[1].split(".")[0]) % a.every:
                continue
            Image.fromarray(register(np.array(Image.open(f)))).save(f.replace("depth.png", "depth.proj.png"))
            n += 1
print(f"{n} depth maps registered")
