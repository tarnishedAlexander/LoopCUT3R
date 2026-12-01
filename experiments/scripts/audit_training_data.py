#!/usr/bin/env python3
"""
Per-dataset audit of the training mixture: is the data itself consistent?

Every fine-tune of an already-good model on this mixture made it worse, CUT3R
included (joint_ft_cut3r_control).  This script checks each dataset of a
training config, through the same dataset classes, roots and crops as training:

  1. geometry, no model: each view's depth is lifted to 3D with the dataset's
     own intrinsics and cam2world pose and projected into the other views of
     the same sample.  Where it lands inside a valid pixel, the projected depth
     must match that view's depth (occlusions aside).  Reported per dataset:
        overlap  fraction of points that land on a valid pixel of another view
        consist  fraction of those with relative depth error < 5 %
        med_rel  median relative depth error
     A wrong pose convention, wrong intrinsics or a depth in other units shows
     up as low `consist` / high `med_rel`.
  2. CUT3R's validation loss on the same samples (test criterion of the
     config), with the untouched CUT3R weights.  A dataset CUT3R was trained on
     and preprocessed correctly should not stand out.

    LOOPCUT3R_H5_DIRS=... python experiments/scripts/audit_training_data.py \
        --config experiments/configs/joint_ft_varpass.yaml \
        --model checkpoints/cut3r_looptree.pth --samples 40 --out audit_data.json
"""
import argparse, json, os, re, sys, time, traceback

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
import dust3r.utils.path_to_croco  # noqa: F401
from omegaconf import OmegaConf
from dust3r.datasets import DATASET_EVAL_NAMESPACE
from dust3r.utils.safe_eval import safe_eval_expr  # noqa: E402  (resolved below if missing)

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--model", default=None, help="checkpoint for the loss check; omit to skip it")
ap.add_argument("--samples", type=int, default=40)
ap.add_argument("--nview", type=int, default=4)
ap.add_argument("--only", default=None, help="comma-separated dataset class names")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

cfg = OmegaConf.load(args.config)
mix = str(cfg.train_dataset)
entries = re.findall(r"(\d+)\s*@\s*\$\{(dataset\d+)\}", OmegaConf.to_yaml(cfg, resolve=False).split("train_dataset:")[1])
if not entries:
    raw = open(args.config).read().split("train_dataset:")[1]
    entries = re.findall(r"(\d+)\s*@\s*\$\{(dataset\d+)\}", raw)
assert entries, "no datasets found in train_dataset"
total_w = sum(int(n) for n, _ in entries)


def geometry(views):
    """Pairwise reprojection consistency of one multi-view sample."""
    stats = []
    for i, vi in enumerate(views):
        Xw = vi["pts3d"][vi["valid_mask"]].reshape(-1, 3).astype(np.float64)
        if len(Xw) == 0:
            continue
        if len(Xw) > 20000:
            Xw = Xw[np.random.default_rng(i).choice(len(Xw), 20000, replace=False)]
        for j, vj in enumerate(views):
            if i == j:
                continue
            P = vj["camera_pose"].astype(np.float64)
            R, t = P[:3, :3], P[:3, 3]
            Xc = (Xw - t) @ R  # world -> cam j  (R^T (X - t))
            z = Xc[:, 2]
            front = z > 1e-6
            K = vj["camera_intrinsics"].astype(np.float64)
            H, W = vj["depthmap"].shape
            u = K[0, 0] * Xc[:, 0] / np.where(front, z, 1) + K[0, 2]
            v = K[1, 1] * Xc[:, 1] / np.where(front, z, 1) + K[1, 2]
            ui, vi_ = np.round(u).astype(int), np.round(v).astype(int)
            inb = front & (ui >= 0) & (ui < W) & (vi_ >= 0) & (vi_ < H)
            ui, vi_, zz = ui[inb], vi_[inb], z[inb]
            ok = vj["valid_mask"][vi_, ui]
            dj = vj["depthmap"][vi_, ui][ok]
            zz = zz[ok]
            n_overlap = len(dj)
            rel = np.abs(zz - dj) / np.maximum(dj, 1e-6)
            stats.append((len(Xw), n_overlap, rel))
    if not stats:
        return None
    n_pts = sum(s[0] for s in stats)
    rel = np.concatenate([s[2] for s in stats]) if any(len(s[2]) for s in stats) else np.array([])
    return dict(overlap=sum(s[1] for s in stats) / max(n_pts, 1),
                consist=float((rel < 0.05).mean()) if len(rel) else float("nan"),
                med_rel=float(np.median(rel)) if len(rel) else float("nan"))


model = criterion = None
if args.model:
    from dust3r.model import ARCroco3DStereo
    from dust3r.inference import loss_of_one_batch
    import dust3r.losses as L
    model = ARCroco3DStereo.from_pretrained(args.model).to("cuda").eval()
    criterion = eval(str(cfg.test_criterion), vars(L)).to("cuda")

results = {}
if os.path.isfile(args.out):
    results = json.load(open(args.out))

for n, key in entries:
    expr = str(cfg[key])
    name = expr.split("(")[0].strip()
    if args.only and name not in args.only.split(","):
        continue
    if name in results and "error" not in results[name]:
        print(f"[skip] {name} already in {args.out}", flush=True)
        continue
    t0 = time.time()
    rec = dict(weight=round(100 * int(n) / total_w, 2))
    try:
        ds = safe_eval_expr(expr, DATASET_EVAL_NAMESPACE, context="dataset")
        rng = np.random.default_rng(args.seed)
        nres = len(ds._resolutions)
        geo, losses, details, fails = [], [], {}, 0
        tries = 0
        first_err = None
        no_depth = 0
        while len(geo) < args.samples and tries < args.samples * 3:
            tries += 1
            idx = int(rng.integers(len(ds)))
            ar = int(rng.integers(nres))
            try:
                views = ds[(idx, ar, args.nview)]
            except Exception as e:
                fails += 1
                first_err = first_err or f"{type(e).__name__}: {e}"
                continue
            g = geometry(views)
            if g is None:
                no_depth += 1
                if no_depth >= 10 and not geo:
                    break  # no view carries a single valid depth pixel
                continue
            geo.append(g)
            if model is not None:
                try:
                    batch = torch.utils.data.default_collate([views])
                    with torch.no_grad():
                        res = loss_of_one_batch(batch, model, criterion, None)
                    loss, det = res["loss"]
                    losses.append(float(loss))
                    for k, v in det.items():
                        if np.isscalar(v) or (torch.is_tensor(v) and v.numel() == 1):
                            details.setdefault(k, []).append(float(v))
                except Exception as e:
                    rec.setdefault("loss_error", f"{type(e).__name__}: {e}")
        if not geo:
            rec.update(n=0, fails=fails, no_depth=no_depth, first_error=first_err,
                       error=("NO VALID DEPTH in any view" if no_depth else f"no sample loaded; first: {first_err}"))
            raise StopIteration
        rec.update(n=len(geo), fails=fails, no_depth=no_depth, first_error=first_err,
                   overlap=float(np.nanmedian([g["overlap"] for g in geo])),
                   consist=float(np.nanmedian([g["consist"] for g in geo])),
                   med_rel=float(np.nanmedian([g["med_rel"] for g in geo])),
                   consist_p10=float(np.nanpercentile([g["consist"] for g in geo], 10)),
                   no_overlap=int(sum(np.isnan(g["consist"]) for g in geo)))
        if losses:
            si = [np.mean([details[f"Regr3DPose_ScaleInv_pts3d/{k}"][t] for k in range(1, args.nview + 1)])
                  for t in range(len(losses))] if f"Regr3DPose_ScaleInv_pts3d/1" in details else []
            rec.update(loss=float(np.median(losses)), scale_inv_pts3d=float(np.median(si)) if si else None,
                       details={k: float(np.median(v)) for k, v in details.items()})
    except StopIteration:
        pass
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    rec["seconds"] = round(time.time() - t0, 1)
    results[name] = rec
    json.dump(results, open(args.out, "w"), indent=1)
    msg = (f"overlap {rec['overlap']:.2f} consist {rec['consist']:.2f} (p10 {rec['consist_p10']:.2f}) "
           f"med_rel {rec['med_rel']:.3f}" + (f" loss {rec['loss']:.3f}" if "loss" in rec else "")
           ) if "error" not in rec else rec["error"]
    print(f"{name:<26} {rec['weight']:5.1f}%  n={rec.get('n', 0):<3} {msg}  [{rec['seconds']}s]", flush=True)
