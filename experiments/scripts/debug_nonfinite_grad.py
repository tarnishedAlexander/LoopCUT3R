#!/usr/bin/env python3
"""
Why do some training samples give a non-finite gradient (finite loss)?

Runs the exact long-context training step (loss_of_one_batch_tbptt: encoder
under no_grad, one backward per chunk of views) on chosen scenes of one
dataset, once per autocast dtype, with the same views and the same weights,
and reports per chunk whether the gradient is finite and which parameters
hold the non-finite values.

    LOOPCUT3R_H5_DIRS=... python experiments/scripts/debug_nonfinite_grad.py \
        --config experiments/configs/joint_ft_cut3r_vary.yaml --dataset dataset10 \
        --scenes s00242/dense0,s00010/dense0 --per-scene 4 --dtypes fp16,bf16
"""
import argparse, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
import dust3r.utils.path_to_croco  # noqa: F401
from omegaconf import OmegaConf
from dust3r.datasets import DATASET_EVAL_NAMESPACE
from dust3r.utils.safe_eval import safe_eval_expr
import dust3r.inference as inf
import dust3r.losses as L
from dust3r.model import ARCroco3DStereo

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--dataset", required=True, help="config key, e.g. dataset10")
ap.add_argument("--scenes", required=True, help="comma-separated scene names, e.g. s00242")
ap.add_argument("--per-scene", type=int, default=4)
ap.add_argument("--min-views", type=int, default=4)
ap.add_argument("--max-views", type=int, default=64)
ap.add_argument("--dtypes", default="native,fp16,bf16", help="native = training code as is")
ap.add_argument("--model", default="checkpoints/cut3r_looptree.pth")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

cfg = OmegaConf.load(args.config)
ds = safe_eval_expr(str(cfg[args.dataset]), DATASET_EVAL_NAMESPACE, context="dataset")
criterion = eval(str(cfg.train_criterion), vars(L)).to("cuda")
# Built from the config's model string, as train.py does (from_pretrained would
# take the checkpoint's own args, e.g. a different patch embedding).
from dust3r.model import ARCroco3DStereoConfig  # noqa: E402
model = eval(str(cfg.model), {"ARCroco3DStereo": ARCroco3DStereo,
                              "ARCroco3DStereoConfig": ARCroco3DStereoConfig, "inf": float("inf")})
print(model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=False)["model"], strict=False))
model = model.to("cuda").train()
chunk_size = int(cfg.get("chunk_size", 4))
clip = float(cfg.get("clip_grad", 0.1))
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}
NATIVE = inf._autocast


def make_autocast(dtype):
    def _autocast(enabled):
        if not enabled or dtype is None:
            return inf.nullcontext()
        return torch.amp.autocast("cuda", dtype=dtype)
    return _autocast


class RecordingScaler:
    """Stands in for the training loss scaler: backward, then inspect the gradient."""

    def __init__(self):
        self.skipped_steps = 0
        self.chunks = []

    def __call__(self, loss, optimizer, parameters=None, update_grad=True, clip_grad=None):
        loss.backward()
        bad, norms = [], []
        for n, p in model.named_parameters():
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            if not torch.isfinite(g).all():
                bad.append((n, int(torch.isnan(g).sum()), int(torch.isinf(g).sum())))
            else:
                norms.append(g.norm())
        norm = float(torch.stack(norms).norm()) if norms else 0.0
        if bad:
            self.skipped_steps += 1
        self.chunks.append(dict(loss=float(loss), bad=bad, norm=norm))
        model.zero_grad(set_to_none=True)


class _Opt:
    def zero_grad(self, set_to_none=True):
        model.zero_grad(set_to_none=True)


class _Acc:
    @staticmethod
    def unwrap_model(m):
        return m


scene_names = [str(s) for s in ds.scenes]
rng = np.random.default_rng(args.seed)
nres = len(ds._resolutions)
for want in args.scenes.split(","):
    sid = [i for i, s in enumerate(scene_names) if s == want.split("/")[0]]  # scenes are "sXXXXX"
    idxs = np.flatnonzero(np.isin(np.asarray(ds.sceneids), sid))
    if len(idxs) == 0:
        print(f"{want}: no sample indices", flush=True)
        continue
    for idx in rng.choice(idxs, min(args.per_scene, len(idxs)), replace=False):
        nview = int(rng.integers(args.min_views, args.max_views + 1))
        ar = int(rng.integers(nres))
        views = ds[(int(idx), ar, nview)]
        depth = np.stack([v["depthmap"] for v in views])
        valid = np.stack([v["valid_mask"] for v in views])
        trans = np.stack([v["camera_pose"][:3, 3] for v in views])
        rays = [bool(v["ray_mask"]) and not bool(v["img_mask"]) for v in views]
        head = (f"{want} idx {idx} views {nview}: valid depth max {depth[valid].max() if valid.any() else 0:.1f} "
                f"med {np.median(depth[valid]) if valid.any() else 0:.2f}, |t| max {np.abs(trans).max():.1f}, "
                f"ray-only views {sum(rays)}")
        print(head, flush=True)
        for name in args.dtypes.split(","):
            # "native": the training code's own _autocast, unpatched
            inf._autocast = NATIVE if name == "native" else make_autocast(DTYPES[name])
            scaler = RecordingScaler()
            batch = torch.utils.data.default_collate([views])
            inf.loss_of_one_batch_tbptt(
                batch, model, criterion, chunk_size=chunk_size, loss_scaler=scaler,
                optimizer=_Opt(), accelerator=_Acc(), clip_grad=clip, step_per_chunk=True,
            )
            nb = sum(bool(c["bad"]) for c in scaler.chunks)
            line = f"    {name}: {nb}/{len(scaler.chunks)} chunks non-finite"
            if nb:
                first = next(c for c in scaler.chunks if c["bad"])
                line += (f"; first: loss {first['loss']:.3g}, {len(first['bad'])} params, e.g. "
                         + ", ".join(f"{n} (nan {a}, inf {b})" for n, a, b in first["bad"][:3]))
            else:
                line += f"; max grad norm {max(c['norm'] for c in scaler.chunks):.3g}"
            print(line, flush=True)
