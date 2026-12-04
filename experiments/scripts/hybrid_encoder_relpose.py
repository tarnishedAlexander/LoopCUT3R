#!/usr/bin/env python3
"""
Relpose eval with a per-frame mix of two encoders in front of ONE decoder.

Where does the recurrent model's ScanNet pose failure come from?  The
distilled checkpoints (varpass_p*.pth) carry CUT3R's decoder, heads and pose
memory unchanged, so the encoder output is the only difference to CUT3R.  This
runs the --weights model (e.g. varpass_p8) but replaces its encoder output,
per frame, with CUT3R's encoder output for the same image:

  HYB_MODE=alpha  HYB_ALPHA=a   every frame: cut3r + a * (own - cut3r)
                                (a=0: CUT3R's features everywhere, a=1: unchanged)
  HYB_MODE=frames HYB_FRAMES=i,j  CUT3R's features only at frames i, j
  HYB_MODE=except HYB_FRAMES=i,j  CUT3R's features everywhere except i, j

Frame indices are positions in the evaluated sequence (rows of pred_traj.txt).
The decoder must be identical in both checkpoints; the script reports the
largest decoder-weight difference and refuses to run above 1e-6.

    HYB_CUT3R=checkpoints/cut3r_looptree.pth HYB_MODE=alpha HYB_ALPHA=0.5 \
    python experiments/scripts/hybrid_encoder_relpose.py eval/relpose/launch.py \
        --weights ../dataset/disk14tb/loopcut3r_runs/varpass_bench/varpass_p8.pth \
        --output_dir eval_results/relpose/scannet_HYB_a0.5 --eval_dataset scannet \
        --size 512 --full_seq [--seq_list scene0008_00]
"""
import os, runpy, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
import dust3r.utils.path_to_croco  # noqa: F401
from dust3r.model import ARCroco3DStereo

ENCODER_PREFIXES = ("patch_embed", "enc_blocks", "enc_norm", "masked_img_token", "masked_ray_map_token")
MODE = os.environ.get("HYB_MODE", "alpha")
ALPHA = float(os.environ.get("HYB_ALPHA", "1"))
FRAMES = {int(f) for f in os.environ.get("HYB_FRAMES", "").split(",") if f.strip()}
assert MODE in ("alpha", "frames", "except"), MODE
_orig_from_pretrained = ARCroco3DStereo.from_pretrained.__func__


def _log_frames(own, cut):
    """HYB_LOG=file.jsonl: per frame, how far the own encoder output is from CUT3R's
    (token cosine mean / 5th percentile, relative L2), keyed by launch.py's `seq`."""
    import inspect, json
    seq = next((f.frame.f_locals["seq"] for f in inspect.stack() if "seq" in f.frame.f_locals), None)
    with open(os.environ["HYB_LOG"], "a") as fh:
        for i, (f, fc) in enumerate(zip(own, cut)):
            f, fc = f.float().flatten(0, -2), fc.float().flatten(0, -2)
            cos = torch.nn.functional.cosine_similarity(f, fc, dim=-1)
            fh.write(json.dumps(dict(seq=seq, frame=i, cos_mean=float(cos.mean()),
                                     cos_p5=float(cos.quantile(0.05)),
                                     rel_l2=float((f - fc).norm() / fc.norm()))) + "\n")


def _hybrid_from_pretrained(cls, path, *a, **kw):
    own = _orig_from_pretrained(cls, path, *a, **kw)
    cut = _orig_from_pretrained(cls, os.environ["HYB_CUT3R"], *a, **kw)
    osd, csd = own.state_dict(), cut.state_dict()
    dec = [k for k in csd if not k.startswith(ENCODER_PREFIXES)]
    missing = [k for k in dec if k not in osd or osd[k].shape != csd[k].shape]
    assert not missing, f"decoder layouts differ: {missing[:5]}"
    diff = max(float((osd[k].float() - csd[k].float()).abs().max()) for k in dec)
    print(f"[hybrid] mode={MODE} alpha={ALPHA} frames={sorted(FRAMES)}; {len(dec)} decoder tensors, "
          f"max |own - cut3r| = {diff:.3g}", flush=True)
    assert diff <= 1e-6, "decoders differ: the mix would not isolate the encoder"
    own_encode = own._encode_views

    def encode(views, img_mask=None, ray_mask=None):
        shape, feat_ls, pos = own_encode(views, img_mask=img_mask, ray_mask=ray_mask)
        dev = next(cut.parameters()).device
        if dev != pos[0].device:
            cut.to(pos[0].device)
        with torch.no_grad():
            _, feat_c, pos_c = cut._encode_views(views, img_mask=img_mask, ray_mask=ray_mask)
        assert all(torch.equal(p, q) for p, q in zip(pos, pos_c)), "token positions differ"
        if os.environ.get("HYB_LOG"):
            _log_frames(feat_ls[-1], feat_c[-1])
        mixed = []
        for i, (f, fc) in enumerate(zip(feat_ls[-1], feat_c[-1])):
            if MODE == "alpha":
                mixed.append(fc + ALPHA * (f - fc))
            else:
                use_cut = (i in FRAMES) if MODE == "frames" else (i not in FRAMES)
                mixed.append(fc if use_cut else f)
        feat_ls = list(feat_ls)
        feat_ls[-1] = tuple(mixed)
        return shape, feat_ls, pos

    own._encode_views = encode
    return own


ARCroco3DStereo.from_pretrained = classmethod(_hybrid_from_pretrained)
sys.argv = [os.path.join(REPO, "tools/eval/shims/run_relpose.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
