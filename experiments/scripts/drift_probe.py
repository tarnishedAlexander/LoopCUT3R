"""Are the ScanNet failures one-step errors or accumulated state drift?

On the benchmark ScanNet sequences, CUT3R (teacher) and a distilled decoder (student) run frame by frame:
  free    each model on its own recurrent state (the benchmark condition)
  forced  the student gets CUT3R's state and pose memory as input at every frame (one-step error only)
Per consecutive pair: relative-rotation disagreement with CUT3R (deg). Per frame (free mode): cosine
of the student's state tokens to CUT3R's. If forced has no failures and free does, the failures are
accumulated state drift; if forced fails on the same pairs, they are single-frame decoder errors.

  python experiments/scripts/drift_probe.py STUDENT.pth [LABEL] [scene ...]
Output: eval_results/drift_probe/<LABEL>.json and a table on stdout.
"""
import json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
import numpy as np
import torch
import torch.nn.functional as F
from dust3r.model import ARCroco3DStereo, ARCroco3DStereoConfig, inf  # noqa: F401
from dust3r.utils.image import load_images_for_eval
from dust3r.utils.camera import pose_encoding_to_camera

student_ck = sys.argv[1]
label = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(os.path.dirname(student_ck))
scenes = sys.argv[3:] or ["scene0000_00", "scene0002_00", "scene0009_00", "scene0008_00", "scene0001_00"]
dev = "cuda"


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = eval(ck["args"].model)
    sd = {k.removeprefix("module."): v for k, v in ck["model"].items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith("enc_blocks_ray_map.")]
    unexpected = [k for k in unexpected if not k.startswith("enc_blocks_ray_map.")]
    assert not bad and not unexpected, (bad[:5], unexpected[:5])
    return m.to(dev).eval().requires_grad_(False)


teacher = load(os.path.join(ROOT, "checkpoints/cut3r_looptree.pth"))
student = load(student_ck)


def views_for(scene):
    d = os.path.join(ROOT, "data/scannetv2", scene, "color_90")
    files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith((".jpg", ".png")))
    out = []
    for i, im in enumerate(load_images_for_eval(files, size=512, crop=True, verbose=False)):
        img = im["img"].to(dev)
        out.append(dict(img=img, true_shape=torch.from_numpy(im["true_shape"]).to(dev), idx=i, instance=str(i),
                        ray_map=torch.zeros(1, 6, *img.shape[-2:], device=dev),
                        img_mask=torch.ones(1, dtype=torch.bool, device=dev),
                        ray_mask=torch.zeros(1, dtype=torch.bool, device=dev),
                        update=torch.ones(1, dtype=torch.bool, device=dev),
                        reset=torch.zeros(1, dtype=torch.bool, device=dev),
                        camera_pose=torch.eye(4, device=dev)[None]))
    return out


def rot(res):
    return pose_encoding_to_camera(res["camera_pose"].float())[0, :3, :3].cpu().double().numpy()


def ang(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def pair_err(Rs, Rt):
    return [ang((Rs[i].T @ Rs[i + 1]).T @ (Rt[i].T @ Rt[i + 1])) for i in range(len(Rs) - 1)]


@torch.no_grad()
def run(scene):
    views = views_for(scene)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        (tf, tp, ts), (ti, tm0, tst, tsp, tmem) = teacher._forward_encoder(views)
        (sf, sp, ss), (si, sm0, sst, ssp, smem) = student._forward_encoder(views)
        Rt, Rfree, Rforced, cos_state, gt_rot = [], [], [], [], []
        for i in range(len(views)):
            t_in = (tst, tmem)  # CUT3R's state before frame i
            tres, (tst, tmem) = teacher._forward_decoder_step(views, i, tf[i], tp[i], ts[i], ti, tm0, tst, tsp, tmem)
            sres, (sst, smem) = student._forward_decoder_step(views, i, sf[i], sp[i], ss[i], si, sm0, sst, ssp, smem)
            fres, _ = student._forward_decoder_step(views, i, sf[i], sp[i], ss[i], si, sm0, t_in[0], tsp, t_in[1])
            Rt.append(rot(tres)); Rfree.append(rot(sres)); Rforced.append(rot(fres))
            cos_state.append(F.cosine_similarity(sst.float(), tst.float(), dim=-1).mean().item())
    gt = np.loadtxt(os.path.join(ROOT, "data/scannetv2", scene, "pose_90.txt")).reshape(-1, 3, 4)[:, :, :3]
    gtr = [ang(gt[i].T @ gt[i + 1]) for i in range(len(gt) - 1)][: len(views) - 1]
    return dict(free=pair_err(Rfree, Rt), forced=pair_err(Rforced, Rt), state_cos=cos_state, gt_rot=gtr)


res = {s: run(s) for s in scenes}
os.makedirs(os.path.join(ROOT, "eval_results/drift_probe"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, f"eval_results/drift_probe/{label}.json"), "w"))
print(f"== {label}: relative-rotation disagreement with CUT3R per pair (deg)")
for s, r in res.items():
    f, g = np.array(r["free"]), np.array(r["forced"])
    print(f"{s} ({len(f) + 1} frames): free >30: {int((f > 30).sum()):2d}  forced >30: {int((g > 30).sum()):2d}   "
          f"median free {np.median(f):5.2f} forced {np.median(g):5.2f}   state cos first/last {r['state_cos'][0]:.3f}/{r['state_cos'][-1]:.3f}")
    bad = [i for i in range(len(f)) if f[i] > 30 or g[i] > 30]
    for i in bad:
        print(f"    pair {i:2d}  gt rot {r['gt_rot'][i]:6.1f}  free {f[i]:6.1f}  forced {g[i]:6.1f}  state cos at frame {i + 1}: {r['state_cos'][i + 1]:.3f}")
