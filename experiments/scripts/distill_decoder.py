#!/usr/bin/env python3
"""Distil CUT3R's decoder into a depth-recurrent one: K shared blocks x 12 steps.

Second half of the fully recurrent model.  The encoder is already recurrent
(varpass_p8: 3 shared blocks x 8 passes, distilled onto CUT3R's encoder output by
distill_encoder.py).  This replaces CUT3R's 12 independent decoder blocks per
branch (image tokens and state tokens) with K shared blocks per branch, cycled
over the same 12 steps (step s uses block s % K), with per-step FiLM
conditioning (dec_t_scale, identity at init).

  * teacher: full CUT3R (its own 24-block encoder and 12-block decoder);
  * student: the recurrent encoder (frozen) + the shared decoder.  The student
    decoder reads the RECURRENT encoder's features but is trained to reproduce
    what CUT3R produces from its own, so it can absorb the encoder's residual
    (token cosine ~0.925 to CUT3R), which is what makes ScanNet fail on wide
    baselines (see hybrid_encoder_relpose.py);
  * both run the same clip frame by frame; each keeps its own recurrent state
    (the student is trained on the state it produces itself, as at test time);
  * loss per frame: image tokens at the head taps (steps 6, 9, 12) and the new
    state (1 - cosine + relative MSE), other steps with --inter_w, plus the
    heads' outputs: camera pose (quaternion geodesic + relative translation)
    and both point maps (relative L1);
  * trained: shared blocks of both branches, decoder_embed, dec_norm(_state).
    Encoder, pose memory, state init and heads stay as in varpass_p8 (= CUT3R's
    for everything but the encoder);
  * data: a training config's train_dataset, clips of --views frames, every
    view an image (no ray-map-only views).  No 3D labels are read;
  * validation: fixed clips; rotation disagreement with the teacher in degrees
    (median / p90 / share > 5 deg), point-map relative error, token cosine.

Initialisation of shared block j (--init):
  avg    mean of the CUT3R blocks it replaces in the cycle: j, j+K, j+2K, ...
  first  CUT3R block j
--init_only evaluates the initialisation and exits (no training).

    python experiments/scripts/distill_decoder.py --blocks 3 \\
        --config experiments/configs/joint_ft_cut3r_vary_bf16.yaml \\
        --student ../dataset/disk14tb/loopcut3r_runs/varpass_bench/varpass_p8.pth \\
        --cut3r checkpoints/cut3r_looptree.pth --out_dir OUT/K3

The output (decoder.pth, best by validation; last.pth for --resume) is a full
model checkpoint that the eval scripts load directly (--weights).
"""
import argparse, argparse as _ap, faulthandler, math, os, re, signal, sys, time

faulthandler.register(signal.SIGUSR1)  # kill -USR1 <pid>: dump the Python stacks

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

torch.backends.cuda.matmul.allow_tf32 = True
torch.multiprocessing.set_sharing_strategy("file_system")
from dust3r.model import ARCroco3DStereo, ARCroco3DStereoConfig, inf  # noqa: F401
from dust3r.datasets import get_data_loader

TRAIN_PREFIXES = ("dec_blocks.", "dec_blocks_state.", "decoder_embed.", "dec_norm.", "dec_norm_state.")
VAL_SETS = ("dataset6", "dataset5", "dataset10", "dataset14", "dataset15")  # ScanNet, ScanNet++, MapFree, TartanAir, DL3DV


def set_field(cfg, key, value):
    pat = re.compile(rf"\b{key}=([^,()]+|\([^()]*\))")
    return pat.sub(f"{key}={value}", cfg, count=1) if pat.search(cfg) else cfg[:-2] + f", {key}={value}))"


def load_sd(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck, {k.removeprefix("module."): v for k, v in ck.get("model", ck).items()}


def prep(views, dev):
    """To GPU; every view an image (CUT3R's training also has ray-map-only views)."""
    out = []
    for v in views:
        v = {k: (x.to(dev, non_blocking=True) if torch.is_tensor(x) else x) for k, x in v.items()}
        B = v["img"].shape[0]
        v["img_mask"] = torch.ones(B, dtype=torch.bool, device=dev)
        v["ray_mask"] = torch.zeros(B, dtype=torch.bool, device=dev)
        v["reset"] = torch.zeros(B, dtype=torch.bool, device=dev)
        v["update"] = torch.ones(B, dtype=torch.bool, device=dev)
        if "ray_map" not in v:
            v["ray_map"] = torch.zeros(B, 6, *v["img"].shape[-2:], device=dev)
        out.append(v)
    return out


def rollout(model, views, grad, record=None):
    """Run a clip; per frame: head outputs, image-token layers, new state.

    record: a list that receives, per frame, the decoder's inputs and all its layers (both
    branches), for the teacher-forced loss."""
    with torch.no_grad():
        (feat, pos, shape), (init_state, init_mem, state, state_pos, mem) = model._forward_encoder(views)
    frames = []
    if record is not None:
        orig = model._decoder

        def spy(*args):
            out = orig(*args)
            record.append((args, out[0], out[1]))  # (f_state, pos_state, f_img, pos_img, f_pose, pos_pose), state_layers, image_layers
            return out
        model._decoder = spy
    try:
        with torch.set_grad_enabled(grad):
            for i in range(len(views)):
                res, (state, mem), layers = model._forward_decoder_step(
                    views, i, feat[i], pos[i], shape[i], init_state, init_mem, state, state_pos, mem,
                    return_decoder_layers=True)
                frames.append((res, layers["image_layers"], state))
    finally:
        if record is not None:
            del model._decoder
    return frames


def detach_tree(x):
    if torch.is_tensor(x):
        return x.detach()
    if isinstance(x, (list, tuple)):
        return type(x)(detach_tree(y) for y in x)
    if isinstance(x, dict):
        return {k: detach_tree(y) for k, y in x.items()}
    return x


def student_windowed(model, views, tf, a, taps, window):
    """Truncated BPTT over a long clip: the student runs every frame on its own recurrent state,
    but backward() is called every `window` frames and the state (and pose memory) is detached
    there, so activations of only one window are alive at a time.  Gradients of all windows are
    accumulated into one optimiser step, with the same per-frame weighting (1/n) as the full loss.
    Returns (loss value or None if non-finite, loss parts)."""
    with torch.no_grad():
        (feat, pos, shape), (init_state, init_mem, state, state_pos, mem) = model._forward_encoder(views)
    n, total, parts = len(views), 0.0, {}
    for w0 in range(0, n, window):
        wl = 0.0
        for i in range(w0, min(n, w0 + window)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                res, (state, mem), layers = model._forward_decoder_step(
                    views, i, feat[i], pos[i], shape[i], init_state, init_mem, state, state_pos, mem,
                    return_decoder_layers=True)
                l, p = frame_loss((res, layers["image_layers"], state), tf[i], a, taps)
            wl = wl + l / n
            for k, x in p.items():
                parts[k] = parts.get(k, 0.0) + x.item() / n
        if not torch.isfinite(wl):
            return None, parts
        wl.backward()
        total += wl.item()
        state, mem = detach_tree(state), detach_tree(mem)
    return total, parts


def teacher_forced_loss(student, teacher, rec, a):
    """Every step of the shared decoder fed with CUT3R's own input to that step.

    Block (s % K) of each branch, given CUT3R's state and image tokens after step s-1, must give
    CUT3R's tokens after step s.  Direct per-step targets, as in a block-wise (RAPTOR-style)
    distillation; the free-running loss only sees where the whole chain ends up."""
    from torch.utils.checkpoint import checkpoint
    (f_state, pos_state, f_img, pos_img, f_pose, pos_pose), st_l, im_l = rec
    S = len(im_l) - 1
    with torch.no_grad():
        x0 = teacher.decoder_embed(f_img)
        if f_pose is not None:
            x0 = torch.cat([f_pose, x0], dim=1)
            pos_img = torch.cat([pos_pose, pos_img], dim=1)
    Kimg, Kst = len(student.dec_blocks), len(student.dec_blocks_state)
    t_on = bool(getattr(student, "dec_t_scale", False))
    tok = ptok = st = 0.0
    for s in range(S):
        img_in = x0 if s == 0 else im_l[s]
        st_in = st_l[s]
        t = img_in.new_full((img_in.shape[0],), s / max(1, S - 1)) if t_on else None
        o_st = checkpoint(student.dec_blocks_state[s % Kst], st_in, img_in, pos_state, pos_img, t, use_reentrant=False)[0]
        o_im = checkpoint(student.dec_blocks[s % Kimg], img_in, st_in, pos_img, pos_state, t, use_reentrant=False)[0]
        if s == S - 1:  # the decoder's last layer is normalised
            o_st, o_im = student.dec_norm_state(o_st), student.dec_norm(o_im)
        tok = tok + cos_loss(o_im, im_l[s + 1])
        ptok = ptok + cos_loss(o_im[:, 0], im_l[s + 1][:, 0])
        st = st + cos_loss(o_st, st_l[s + 1])
    return (tok + a.ptok_w * ptok + a.state_w * st) / S, dict(tf_tok=tok / S, tf_ptok=ptok / S, tf_state=st / S)


def cos_loss(s, t):
    s, t = s.float(), t.float()
    return (1 - F.cosine_similarity(s, t, dim=-1)).mean() + ((s - t) ** 2).mean() / (t ** 2).mean().clamp_min(1e-8)


def quat_angle_deg(qs, qt):
    qs, qt = F.normalize(qs.float(), dim=-1), F.normalize(qt.float(), dim=-1)
    return torch.rad2deg(2 * torch.acos((qs * qt).sum(-1).abs().clamp(max=1.0)))


def rel_l1(s, t):
    s, t = s.float(), t.float()
    return (s - t).norm(dim=-1).mean() / t.norm(dim=-1).mean().clamp_min(1e-6)


def frame_loss(sf, tf, a, taps):
    (sr, sl, ss), (tr, tl, ts) = sf, tf
    n = len(tl) - 1
    tok = sum(cos_loss(sl[k], tl[k]) for k in taps) / len(taps)
    if a.inter_w:
        others = [k for k in range(1, n) if k not in taps]
        tok = tok + a.inter_w * sum(cos_loss(sl[k], tl[k]) for k in others) / max(1, len(others))
    # The pose comes from ONE token (index 0) of ~770; in the mean above it weighs nothing
    # (v1 of this script: all-token cosine 0.957, pose-token cosine ~0.6).  Match it on its own.
    ptok = sum(cos_loss(sl[k][:, 0], tl[k][:, 0]) for k in taps) / len(taps)
    st = cos_loss(ss, ts)
    # Rotation: distance between unit quaternions up to sign, ~ angle/2 in radians.  Linear in the
    # angle; v1 used 1 - |<qs, qt>| ~ angle^2 / 8, whose gradient vanished under the clipping.
    qs, qt = F.normalize(sr["camera_pose"][:, 3:7].float(), dim=-1), F.normalize(tr["camera_pose"][:, 3:7].float(), dim=-1)
    rot = torch.minimum((qs - qt).norm(dim=-1), (qs + qt).norm(dim=-1)).mean()
    tt = tr["camera_pose"][:, :3].float()
    trans = (sr["camera_pose"][:, :3].float() - tt).norm(dim=-1).mean() / (tt.norm(dim=-1).mean() + 1e-2)
    pts = rel_l1(sr["pts3d_in_self_view"], tr["pts3d_in_self_view"]) + rel_l1(sr["pts3d_in_other_view"], tr["pts3d_in_other_view"])
    parts = dict(tok=tok, ptok=ptok, state=st, rot=rot, trans=trans, pts=pts)
    loss = tok + a.ptok_w * ptok + a.state_w * st + a.rot_w * rot + a.trans_w * trans + a.pts_w * pts
    return loss, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="training YAML: dataset roots and train_dataset")
    ap.add_argument("--student", required=True, help="recurrent-encoder checkpoint (varpass_p8)")
    ap.add_argument("--cut3r", required=True)
    ap.add_argument("--blocks", type=int, required=True, help="shared blocks per decoder branch (K)")
    ap.add_argument("--dec_steps", type=int, default=12)
    ap.add_argument("--no_t_scale", action="store_true", help="no per-step FiLM conditioning")
    ap.add_argument("--init", choices=["avg", "first"], default="avg")
    ap.add_argument("--init_only", action="store_true")
    ap.add_argument("--init_group", type=int, default=0,
                    help="with --init avg: block j starts as the mean of CUT3R blocks i with i %% G == j %% G "
                         "(e.g. --blocks 12 --init_group 6: untied blocks with the K=6 shared decoder's init)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--views", type=int, default=6, help="frames per training clip")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min_lr", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--inter_w", type=float, default=0.1)
    ap.add_argument("--state_w", type=float, default=1.0)
    ap.add_argument("--ptok_w", type=float, default=1.0, help="pose token (index 0) at the head taps")
    ap.add_argument("--rot_w", type=float, default=5.0)
    ap.add_argument("--trans_w", type=float, default=1.0)
    ap.add_argument("--pts_w", type=float, default=1.0)
    ap.add_argument("--tf_steps", type=int, default=0,
                    help="first N steps: teacher-forced per-step loss only (no free-running rollout)")
    ap.add_argument("--fr_lr", type=float, default=0.0,
                    help="peak lr of the free-running phase (after --tf_steps): its own 100-step warmup and cosine "
                         "to --min_lr. 0 = one schedule for the whole run. At 1e-4 the free-running loss "
                         "(gnorm 10-100) degrades even CUT3R's own decoder; 1e-5 keeps it (distill_dec/probe)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val_clips", type=int, default=8, help="per validation dataset")
    ap.add_argument("--val_views", type=int, default=8)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--interval_scale", type=float, default=1.0,
                    help="multiply every training dataset's max_interval (largest frame gap in a clip); "
                         "the ScanNet benchmark takes every 90th frame, training at most every 30th")
    ap.add_argument("--window", type=int, default=0,
                    help="truncated BPTT: backward every N frames of the clip and detach the recurrent state "
                         "(0 = backprop through the whole clip)")
    ap.add_argument("--mix_views", type=int, default=0,
                    help="second clip source: every --mix_every-th step trains on clips of this many frames "
                         "instead of --views (0 = off); e.g. replay short clips during a long-clip stage")
    ap.add_argument("--mix_every", type=int, default=2)
    ap.add_argument("--mix_interval_scale", type=float, default=None, help="default: --interval_scale")
    ap.add_argument("--mix_workers", type=int, default=2)
    ap.add_argument("--init_ckpt", default=None,
                    help="start from a distilled decoder (decoder*.pth of the same K) instead of the CUT3R init")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(0)

    ck_s, ssd = load_sd(a.student)
    ck_c, csd = load_sd(a.cut3r)
    K, S = a.blocks, a.dec_steps

    # ---- teacher: CUT3R as is
    teacher = eval(ck_c["args"].model)
    teacher.load_state_dict(csd, strict=True)  # falls back to size-matched keys (ray-map encoder naming)
    tsd = teacher.state_dict()
    bad = [k for k in tsd if not k.startswith("enc_blocks_ray_map.") and ".t_proj." not in k
           and not (k in csd and torch.equal(tsd[k].float(), csd[k].float()))]
    assert not bad, f"teacher differs from CUT3R outside the (unused) ray-map encoder: {bad[:5]}"
    del tsd
    teacher.to(dev).eval().requires_grad_(False)
    n_dec = len(teacher.dec_blocks)
    assert S == n_dec == teacher.dec_num_steps_img, "student unrolls as many steps as CUT3R has blocks"

    # ---- student: varpass_p8 with a K-block shared decoder
    ms = ck_s["args"].model
    for k, v in (("dec_num_blocks_img", K), ("dec_num_blocks_state", K), ("dec_num_steps_img", S),
                 ("dec_num_steps_state", S), ("dec_use_tbptl", False), ("dec_t_scale", not a.no_t_scale)):
        ms = set_field(ms, k, v)
    student = eval(ms)
    sd = {k: v for k, v in ssd.items() if not k.startswith(("dec_blocks.", "dec_blocks_state."))}
    for br in ("dec_blocks", "dec_blocks_state"):
        for j in range(K):
            G = a.init_group or K
            src = list(range(j % G, n_dec, G)) if a.init == "avg" else [j]
            names = {k[len(f"{br}.{src[0]}."):] for k in csd if k.startswith(f"{br}.{src[0]}.")}
            for nm in names:
                sd[f"{br}.{j}.{nm}"] = torch.stack([csd[f"{br}.{i}.{nm}"].float() for i in src]).mean(0)
    missing, unexpected = student.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected[:5]
    assert all(".t_proj." in k for k in missing), [k for k in missing if ".t_proj." not in k][:5]
    if not a.no_t_scale:  # load_state_dict leaves t_proj as built; make sure it is the identity
        for blk in list(student.dec_blocks) + list(student.dec_blocks_state):
            blk.reset_t_proj()
    if a.init_ckpt:
        ck_i = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
        student.load_state_dict(ck_i["model"], strict=True)
        print(f"init from {a.init_ckpt} (step {ck_i.get('step')})", flush=True)
        del ck_i
    # Everything outside the decoder must be CUT3R's (encoder excepted), or the comparison is not clean.
    for k, v in student.state_dict().items():
        if k.startswith(("pose_retriever.", "downstream_head.", "register_tokens.", "decoder_embed_state.", "pose_token")):
            assert torch.equal(v.cpu().float(), csd[k].float()), f"{k} differs from CUT3R"
    student.to(dev)
    student.gradient_checkpointing = True
    student.requires_grad_(False)
    params = [p for n, p in student.named_parameters() if n.startswith(TRAIN_PREFIXES)]
    for p in params:
        p.requires_grad_(True)
    n_tr = sum(p.numel() for p in params)
    n_dec_s = sum(p.numel() for n, p in student.named_parameters() if n.startswith(("dec_blocks.", "dec_blocks_state.")))
    n_dec_t = sum(p.numel() for n, p in teacher.named_parameters() if n.startswith(("dec_blocks.", "dec_blocks_state.")))
    print(f"K={K} x {S} steps, init={a.init}{f'/group {a.init_group}' if a.init_group else ''}, t_scale={not a.no_t_scale}: decoder blocks {n_dec_s / 1e6:.1f} M "
          f"(CUT3R {n_dec_t / 1e6:.1f} M), trainable {n_tr / 1e6:.1f} M, "
          f"student total {sum(p.numel() for p in student.parameters()) / 1e6:.1f} M", flush=True)
    del ssd, csd
    taps = sorted({S * 2 // 4, S * 3 // 4, S})

    # ---- data
    cfg = OmegaConf.load(a.config)
    cfg.num_views = a.views
    cy = OmegaConf.to_container(cfg, resolve=True)
    cfg_v = OmegaConf.load(a.config)
    cfg_v.num_views = a.val_views
    cfg_v.resolution = "(512, 384)"  # one aspect ratio: the plain (unbatched) loader needs a single resolution
    cv = OmegaConf.to_container(cfg_v, resolve=True)
    val_str = " + ".join(f"{a.val_clips} @ " + cv[d].replace("allow_repeat=True", "allow_repeat=False")
                         .replace("transform=SeqColorJitter", "transform=ImgNorm")[:-1] + ", seed=777)" for d in VAL_SETS)
    vloader = get_data_loader(val_str, batch_size=1, num_workers=4, pin_mem=False, shuffle=False,
                              drop_last=False, accelerator=None)
    for obj in (vloader.dataset, getattr(vloader, "sampler", None), getattr(vloader, "batch_sampler", None)):
        if obj is not None and hasattr(obj, "set_epoch"):
            obj.set_epoch(0)
    val = []
    for views in vloader:
        name = views[0].get("dataset", ["val"])
        name = str(name[0] if isinstance(name, (list, tuple)) else name)
        val.append((name, [{k: x for k, x in v.items() if torch.is_tensor(x) and k in ("img", "true_shape", "ray_map")} for v in views]))
    print(f"validation: {len(val)} clips x {a.val_views} views", flush=True)

    @torch.no_grad()
    def validate():
        student.eval()
        rot, pts, tok, ptok, per = [], [], [], [], {}
        for name, views in val:
            vw = prep(views, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tf = rollout(teacher, vw, False)
                sf = rollout(student, vw, False)
            for i, ((sr, sl, _), (tr, tl, _)) in enumerate(zip(sf, tf)):
                tok.append(F.cosine_similarity(sl[-1].float(), tl[-1].float(), dim=-1).mean().item())
                ptok.append(F.cosine_similarity(sl[-1][:, 0].float(), tl[-1][:, 0].float(), dim=-1).mean().item())
                pts.append(rel_l1(sr["pts3d_in_other_view"], tr["pts3d_in_other_view"]).item())
                if i:
                    e = quat_angle_deg(sr["camera_pose"][:, 3:7], tr["camera_pose"][:, 3:7]).item()
                    rot.append(e); per.setdefault(name, []).append(e)
        student.train()
        r = torch.tensor(rot)
        out = dict(rot_med=round(r.median().item(), 3), rot_mean=round(r.mean().item(), 3),
                   rot_p90=round(r.quantile(0.9).item(), 3), rot_gt5=round((r > 5).float().mean().item(), 4),
                   pts=round(sum(pts) / len(pts), 4), tok_cos=round(sum(tok) / len(tok), 4),
                   pose_tok_cos=round(sum(ptok) / len(ptok), 4))
        out["rot_mean_by_set"] = {k: round(sum(v) / len(v), 2) for k, v in per.items()}
        return out

    log = open(os.path.join(a.out_dir, "log.txt"), "a")

    def note(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    note(f"args {vars(a)}")
    step0, best = 0, None
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.05)
    last = os.path.join(a.out_dir, "last.pth")
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["opt"]); step0, best = ck["step"], ck.get("best")
        note(f"resumed at step {step0}")

    def save(path, step, extra):
        torch.save({"model": {k: v for k, v in student.state_dict().items()}, "args": _ap.Namespace(model=ms),
                    "step": step, "distill": vars(a), **extra}, path)

    v = validate()
    note(f"step {step0} val {v}")
    if a.init_only:
        return

    def lr_at(s):
        if a.fr_lr and s >= a.tf_steps:
            r = s - a.tf_steps
            if r < 100:
                return a.fr_lr * (r + 1) / 100
            q = (r - 100) / max(1, a.steps - a.tf_steps - 100)
            return a.min_lr + 0.5 * (a.fr_lr - a.min_lr) * (1 + math.cos(math.pi * q))
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        q = (s - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * q))

    def scale_intervals(ld, scale, tag):
        seen, changed = set(), []
        def walk(o, depth=0):
            if o is None or id(o) in seen or depth > 200:
                return
            seen.add(id(o))
            if isinstance(getattr(o, "max_interval", None), int):
                old = o.max_interval
                o.max_interval = max(1, int(round(old * scale)))
                changed.append(f"{type(o).__name__} {old}->{o.max_interval}")
            for attr in ("dataset", "datasets", "dataset1", "dataset2"):
                sub = getattr(o, attr, None)
                for x in (sub if isinstance(sub, (list, tuple)) else [sub]):
                    walk(x, depth + 1)
        walk(ld.dataset)
        note(f"{tag}interval_scale {scale}: {', '.join(changed)}")
        assert changed, "no dataset with max_interval found"

    def epochs(ld):
        """Batches of a loader forever, re-seeding the samplers every epoch."""
        epoch = 0
        while True:
            bs = getattr(ld, "batch_sampler", None)
            for obj in (ld.dataset, bs, getattr(bs, "batch_sampler", None), getattr(bs, "sampler", None),
                        getattr(ld, "sampler", None)):
                if obj is not None and hasattr(obj, "set_epoch"):
                    obj.set_epoch(epoch)
            yield from ld
            epoch += 1

    loader = get_data_loader(cy["train_dataset"], batch_size=a.batch, num_workers=a.workers,
                             pin_mem=False, shuffle=True, drop_last=True, accelerator=None)
    if a.interval_scale != 1.0:
        scale_intervals(loader, a.interval_scale, "")
    it_main, it_mix = epochs(loader), None
    if a.mix_views:
        cfg_m = OmegaConf.load(a.config)
        cfg_m.num_views = a.mix_views
        loader_m = get_data_loader(OmegaConf.to_container(cfg_m, resolve=True)["train_dataset"], batch_size=a.batch,
                                   num_workers=a.mix_workers, pin_mem=False, shuffle=True, drop_last=True,
                                   accelerator=None)
        ms_ = a.interval_scale if a.mix_interval_scale is None else a.mix_interval_scale
        if ms_ != 1.0:
            scale_intervals(loader_m, ms_, "mix ")
        it_mix = epochs(loader_m)
        note(f"mix: every {a.mix_every}th step a {a.mix_views}-frame clip (interval x{ms_}) instead of {a.views}")
    step, t0, run = step0, time.time(), []
    student.train()
    while step < a.steps:
        mixed = it_mix is not None and step % a.mix_every == a.mix_every - 1
        views = next(it_mix if mixed else it_main)
        vw = prep([{k: x for k, x in v.items() if torch.is_tensor(x) and k in ("img", "true_shape", "ray_map")}
                   for v in views], dev)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        if a.window and step >= a.tf_steps:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tf = rollout(teacher, vw, False)
            opt.zero_grad(set_to_none=True)
            lv, parts = student_windowed(student, vw, tf, a, taps, a.window)
            del tf
            if lv is None:
                note(f"step {step}: non-finite loss, skipped"); opt.zero_grad(set_to_none=True); step += 1
                continue
            loss = torch.tensor(lv)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if step < a.tf_steps:
                    rec = []
                    with torch.no_grad():
                        rollout(teacher, vw, False, record=rec)
                    loss, parts = 0.0, {k: 0.0 for k in ("tok", "ptok", "state", "rot", "trans", "pts")}
                    for r in rec:
                        l, p = teacher_forced_loss(student, teacher, r, a)
                        loss = loss + l / len(rec)
                        for k, x in p.items():
                            parts[k] = parts.get(k, 0.0) + x.item() / len(rec)
                    parts["tok"], parts["ptok"], parts["state"] = parts["tf_tok"], parts["tf_ptok"], parts["tf_state"]
                else:
                    tf = rollout(teacher, vw, False)
                    sf = rollout(student, vw, True)
                    loss, parts = 0.0, {}
                    for s_, t_ in zip(sf, tf):
                        l, p = frame_loss(s_, t_, a, taps)
                        loss = loss + l / len(sf)
                        for k, x in p.items():
                            parts[k] = parts.get(k, 0.0) + x.item() / len(sf)
            if not torch.isfinite(loss):
                note(f"step {step}: non-finite loss, skipped"); opt.zero_grad(set_to_none=True); step += 1
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); step += 1
        run.append([loss.item()] + [parts[k] for k in ("tok", "ptok", "state", "rot", "trans", "pts")])
        if step % 50 == 0:
            m = torch.tensor(run).mean(0).tolist(); run = []
            dt = time.time() - t0; t0 = time.time()
            note(f"step {step} loss {m[0]:.4f} tok {m[1]:.4f} ptok {m[2]:.4f} state {m[3]:.4f} rot {m[4]:.5f} "
                 f"trans {m[5]:.4f} pts {m[6]:.4f} lr {lr_at(step):.2e} gnorm {gn:.2f} {dt / 50:.2f} s/step "
                 f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
        if step % a.val_every == 0 or step == a.steps:
            v = validate()
            note(f"step {step} val {v}")
            score = v["rot_mean"]
            if best is None or score < best:
                best = score
                save(os.path.join(a.out_dir, "decoder.pth"), step, {"val": v})
            torch.save({"model": student.state_dict(), "opt": opt.state_dict(), "step": step, "best": best}, last)
    save(os.path.join(a.out_dir, "decoder_final.pth"), step, {"val": v})
    note(f"done {step} best rot_mean {best}")


if __name__ == "__main__":
    main()
