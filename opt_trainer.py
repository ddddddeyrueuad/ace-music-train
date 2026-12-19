# -*- coding: utf-8 -*-
"""
Optimized FLASH-engine LoRA trainer for ACE Music V1 Flash (LM + DiT).

Built after studying T8star's Comfyui-ACE-Music-V1-Flash-T8 (v1.7.3) finetune
code. NOT a copy: the training loop is reimplemented with improvements aimed
at learning **Peking-opera (jingju) singing style and accompaniment**:

  O1  Lyrics awareness: warns loudly if recordings carry no lyrics (the
      dataset condition would collapse to [Instrumental]).
  O2  Flexible LoRA targets: any physical layer list (not only last 1/4/8)
      and any projection subset: full attention (q/k/v/o) + MLP (gate/up/down)
      + Gated DeltaNet projections (in_proj_qkv/z/a/b, out_proj).
  O3  LR warmup + cosine decay (T8 uses constant LR).
  O4  Logit-normal timestep sampling for DiT flow matching (T8 uses U(0,1)),
      concentrating learning where the flow is most informative.
  O5  Per-step trace (loss, grad_norm, lr, seconds) written to JSON for
      comparison against the T8 baseline.
  O6  Export in ACE Music client format (layers.N.mod.lora_A.weight ...) plus
      adapter_config.json with lora_alpha so the desktop app can load it.

Reuses T8's inference/model code (engine.acemusic.backend.pytorch.*) and
recordings/data helpers read-only; the training math is our own rework.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

T8 = Path(__file__).resolve().parent / "t8"
if str(T8) not in sys.path:
    sys.path.insert(0, str(T8))

from engine.acemusic.finetune import data as t8data          # noqa: E402
from engine.acemusic.finetune import adapter as t8adapter    # noqa: E402
from engine.acemusic.finetune import trainer as t8trainer    # noqa: E402
from engine.acemusic.finetune import recordings as t8rec      # noqa: E402

RANKS = (8, 16, 32, 64)

# projection family used by T8 (kept as reference set "t8")
PROJ_FULL_ATTN_FULL = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                       "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
PROJ_DELTA_FULL = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                   "linear_attn.in_proj_a", "linear_attn.in_proj_b",
                   "linear_attn.out_proj",
                   "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
PROJ_T8_FULL_ATTN = ("self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj")
PROJ_T8_DELTA = ("linear_attn.out_proj", "mlp.down_proj")

# Qwen3.5-2B layer types: indices where type == 'full_attention' (%4==3)
FULL_ATTN_LAYERS = frozenset({3, 7, 11, 15, 19, 23})


def parse_layers(spec: str):
    """'last1|last4|last8|all|0,1,23|12-23' -> sorted list of physical layer ids"""
    s = str(spec).strip().lower()
    if s == "all":
        return list(range(24))
    if s.startswith("last"):
        n = int(s[4:])
        if n not in (1, 4, 8):
            raise ValueError("lastN only supports 1/4/8")
        return list(range(24 - n, 24))
    out = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    if not out or min(out) < 0 or max(out) > 23:
        raise ValueError("layers must be within 0..23")
    return sorted(out)


def parse_proj(spec: str):
    s = str(spec).strip().lower()
    if s == "t8":
        return PROJ_T8_FULL_ATTN, PROJ_T8_DELTA
    if s == "full":
        return PROJ_FULL_ATTN_FULL, PROJ_DELTA_FULL
    if s == "qvo+mlp":
        return ("self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"), PROJ_DELTA_FULL
    return None


# --------------------------------------------------------------------------
# Optimized LoRA attachment
# --------------------------------------------------------------------------
class LowRankOpt(nn.Module):
    """y = base(x) + (alpha/rank) * B(A(x)); FP32 factors, bias-free."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator):
        super().__init__()
        self.base = base.requires_grad_(False)
        device = base.weight.device
        a = torch.empty(rank, base.in_features, device=device, dtype=torch.float32)
        self.a = nn.Parameter(nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        self.scale = float(alpha) / float(rank)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x.float(), self.a), self.b).to(x.dtype) * self.scale


def list_targets(task: str, layers: list[int], proj_spec: str):
    """Yield (physical_layer, module_name, key) for the LoRA attachment."""
    fa, delta = parse_proj(proj_spec)
    for p in layers:
        mods = fa if p in FULL_ATTN_LAYERS else delta
        for name in mods:
            yield p, name, f"layers.{p}.{name}"


def blocks_of(model, task):
    if hasattr(model, "blocks"):
        return model.blocks
    return (model.transformer if task == "dit" else model.model).layers


def _logical_to_physical_layers(blocks, task):
    """Return mapping logical_index -> physical_layer for the flash loop model.

    The Flash LM packs the 24 physical Qwen3.5 layers into 32 logical slots at
    depth=2: (0..7, 8..15, 8..15, 16..23). Logical 8 and 16 are wrapped in a
    `Boundary` (loop injection) around the decoder layer."""
    n = len(blocks)
    if task != "dit" and n == 32:
        from engine.acemusic.backend.pytorch.lm_transformers import logical_layout
        return list(logical_layout(2))      # tuple of 32 physical ids
    if n == 24:
        return list(range(24))
    # generic: assume identity ordering
    return list(range(n))


def _unwrap_block(block):
    return block.layer if hasattr(block, "layer") else block


def attach_opt(model, task: str, rank: int, alpha: float, seed: int,
               layers: list[int], proj_spec: str):
    """Replace selected Linear projections with LowRankOpt. Returns factors dict.

    Handles the Flash loop's logical layout: a physical layer may appear in
    several logical visits (core layers 8-15 appear twice at depth=2) and
    some logical slots wrap the decoder in a Boundary. We wrap every logical
    visit so the LoRA effect is consistent across visits."""
    blocks = blocks_of(model, task)
    layout = _logical_to_physical_layers(blocks, task)
    phys_to_logical = {}
    for li, ph in enumerate(layout):
        phys_to_logical.setdefault(ph, []).append(li)
    model.requires_grad_(False)
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    factors = {}
    for p, name, _key in list_targets(task, layers, proj_spec):
        log_idx = phys_to_logical.get(p)
        if not log_idx:
            raise ValueError(f"physical layer {p} not in this model layout")
        parents = []
        for li in log_idx:
            block = _unwrap_block(blocks[li])
            parent_name, attr = name.split(".")
            parent = getattr(block, parent_name)
            mod = getattr(parent, attr)
            if not isinstance(mod, nn.Linear):
                raise TypeError(f"target {name} at logical {li} (phys {p}) is not nn.Linear ({type(mod).__name__})")
            parents.append((parent, attr, mod))
        # one LowRankOpt per physical layer (shared across visits if aliased),
        # matching the client which patches the physical checkpoint weights
        wrapped = LowRankOpt(parents[0][2], rank, alpha, gen)
        for parent, attr, _mod in parents:
            setattr(parent, attr, wrapped)
        key = f"layers.{p}.{name}"
        factors[key + ".a"] = wrapped.a
        factors[key + ".b"] = wrapped.b
    return factors


def export_client_lora(factors: dict, alpha: float, rank: int, out_dir: Path,
                       task: str, extra: dict | None = None):
    """Write client-readable adapter: layers.N.mod.lora_A.weight + adapter_config.json."""
    from safetensors.torch import save_file
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for k, v in factors.items():
        if k.endswith(".a"):
            base = k[:-2]
            tensors[base + ".lora_A.weight"] = v.detach().float().cpu().contiguous()
        elif k.endswith(".b"):
            base = k[:-2]
            tensors[base + ".lora_B.weight"] = v.detach().float().cpu().contiguous()
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_dora": False,
        "inference_mode": True,
        "task_type": "FEATURE_EXTRACTION",
        "target_modules": sorted({k.split(".lora_")[0].split(".")[-1] for k in tensors}),
        "base_model_name_or_path": "v1-flash",   # flash variant marker (client lora.py)
        "alpha_pattern": {}, "rank_pattern": {},
        "amf_extra": extra or {},
    }
    save_file(tensors, str(out_dir / "adapter_model.safetensors"),
              metadata={"format": "pt", "alpha": str(alpha), "lora_alpha": str(alpha),
                        "task": task, "model": "ace-music-v1-flash"})
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(tensors)


# --------------------------------------------------------------------------
# Losses (token CE for LM; flow matching MSE with logit-normal t for DiT)
# --------------------------------------------------------------------------
def token_loss_opt(lm, row, task, recompute=True, label_smoothing=0.0):
    """Music/ABC next-token CE over the flash vocab (same target layout as T8)."""
    prefix, target = row["prefix"], row["target"]
    ids = torch.tensor(prefix + target, device=lm.device, dtype=torch.long)
    inp, truth = ids[:-1][None], ids[len(prefix):]
    hidden = lm.model.model(input_ids=inp, use_cache=False).last_hidden_state[0, -len(truth):]
    table = lm.model.lm_head.weight
    if task == "music":
        stop_ids = sorted(lm.stops)
        targets = truth - lm.first
        count = lm.last - lm.first + 1
        for i, stop in enumerate(stop_ids):
            targets = torch.where(truth == stop, torch.tensor(count + i, device=targets.device), targets)

        def logits(x):
            return torch.cat([F.linear(x, table[lm.first:lm.last + 1]), F.linear(x, table[stop_ids])], dim=-1)
    else:
        targets = truth
        def logits(x):
            return F.linear(x, table[:lm.text_limit])

    ls = float(label_smoothing)

    def part(x, y):
        return F.cross_entropy(logits(x).float(), y, reduction="sum", label_smoothing=ls)

    total = hidden.new_zeros((), dtype=torch.float32)
    chunk = 128 if task == "music" else 32
    for s in range(0, len(truth), chunk):
        x, y = hidden[s:s + chunk], targets[s:s + chunk]
        total = total + (torch.utils.checkpoint.checkpoint(part, x, y, use_reentrant=False) if recompute else part(x, y))
    return total / len(truth)


def flow_pair(clean, noise, t):
    return (1 - t) * clean + t * noise, noise - clean


def sample_timestep(device, generator, mode="uniform", mu=-0.5, sigma=1.0):
    if mode == "uniform":
        return torch.rand((1,), generator=generator, device=device)
    if mode == "logit_normal":
        z = torch.randn((1,), generator=generator, device=device) * sigma + mu
        return torch.sigmoid(z)
    if mode == "cosine":
        u = torch.rand((1,), generator=generator, device=device)
        return (1 - torch.cos(math.pi * u)) / 2
    raise ValueError(f"unknown timestep mode {mode}")


def flow_loss_opt(dit, cached, seed, recompute=True, ts_mode="logit_normal",
                  mu=-0.5, sigma=1.0, n_samples=1):
    codes, clean, texts = cached
    device = dit.device
    clean = clean.to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    total = 0.0
    for k in range(int(n_samples)):
        noise = torch.randn(clean.shape, device=device, generator=gen)
        t = sample_timestep(device, gen, ts_mode, mu, sigma)
        x, velocity = flow_pair(clean, noise, t)
        frames = len(codes)
        padded = frames + frames % 2
        source = dit.silence.repeat(math.ceil(padded / len(dit.silence)), 1)[:padded].to(device)
        mask = (torch.arange(padded, device=device) < frames).long()
        args = (torch.cat((x, source[frames:])), source, mask,
                torch.cat((codes, codes[-1:].expand(padded - frames))).to(device),
                t,
                *(v.to(device) for v in texts))
        value = torch.utils.checkpoint.checkpoint(dit.model, *args, use_reentrant=False) if recompute else dit.model(*args)
        total = total + F.mse_loss(value[:frames].float(), velocity)
    return total / max(1, int(n_samples))


# --------------------------------------------------------------------------
# LR schedule: warmup + cosine
# --------------------------------------------------------------------------
def lr_at(step: int, total: int, base_lr: float, warmup: int, schedule: str):
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    if schedule == "constant":
        return base_lr
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    return base_lr * (0.5 * (1 + math.cos(math.pi * progress))) ** 1.0


# --------------------------------------------------------------------------
# Main training loop
# --------------------------------------------------------------------------
def train_opt(smoke_home: Path, models: Path, dataset_id: str, *,
              task="music", device="cuda:1", steps=20, rank=16, alpha=32,
              layers="last4", proj="t8", lr=3e-4, accumulation=1, seed=42,
              optim="adamw", recompute=True, warmup_frac=0.1, schedule="cosine",
              ts_mode="logit_normal", ts_mu=-0.5, ts_sigma=1.0, n_ts=1,
              label_smoothing=0.0, export_client=True, out_root=None,
              progress=None, dry=False, min_frames=None, max_frames=None,
              out_name=None):
    opt_kwargs = dict(task=task, device=device, steps=steps, rank=rank,
                      lr=lr, accumulation=accumulation, seed=seed,
                      optim=optim, recompute=recompute)
    layer_list = parse_layers(layers)
    device_t = torch.device(device)
    devs = [device_t.index if device_t.index is not None else torch.cuda.current_device()] if device_t.type == "cuda" else []
    progress = progress or (lambda e: None)

    with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices=devs):
        if devs:
            with torch.cuda.device(device_t):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError("BF16 CUDA support required")
                torch.cuda.reset_peak_memory_stats(device_t)
        # ---- load dataset ----
        folder, data = t8data.dataset(smoke_home, dataset_id)
        rows = [r for r in data["rows"] if r["split"] == "train"] or data["rows"]
        valid_rows = [r for r in data["rows"] if r["split"] == "validation"]
        if min_frames is not None or max_frames is not None:
            rows = [r for r in rows
                    if (min_frames is None or r.get("frames", 0) >= min_frames)
                    and (max_frames is None or r.get("frames", 0) <= max_frames)]
            valid_rows = [r for r in valid_rows
                          if (min_frames is None or r.get("frames", 0) >= min_frames)
                          and (max_frames is None or r.get("frames", 0) <= max_frames)]
        if not rows:
            raise ValueError("empty dataset")
        n_lyr = sum(1 for r in rows if (r.get("lyrics") or "").strip())
        progress(dict(stage="dataset", task=task, rows=len(rows), valid_rows=len(valid_rows),
                      tasks_expected=len({id(p) for p in []})))
        if n_lyr == 0:
            print("[WARN] no lyrics in dataset -> model treats recordings as [Instrumental]; "
                  "Peking-opera vocal style may not be learned", flush=True)

        # ---- model + loss ----
        if task == "dit":
            backend = t8trainer.acoustic(models, device)
            cache = {}
            for i, row in enumerate(rows + valid_rows):
                cache[row["id"]] = (torch.tensor(row["codes"]),
                                    torch.from_numpy(t8data.latent(folder, row)),
                                    t8trainer.condition(backend, row["condition"]))
            backend.model.to(backend.device)

            def loss_fn(row, noise_seed, grad):
                return flow_loss_opt(backend, cache[row["id"]], noise_seed, grad and recompute,
                                     ts_mode, ts_mu, ts_sigma, n_ts)
        else:
            backend = t8trainer.language(models, device, data["depth"])

            def loss_fn(row, noise_seed, grad):
                return token_loss_opt(backend, row, task, grad and recompute, label_smoothing)

        model = backend.model
        # ---- attach optimized LoRA ----
        factors = attach_opt(model, task, rank, alpha, seed, layer_list, proj)
        params = list(factors.values())
        n_params = sum(p.numel() for p in params)
        progress(dict(stage="attach", layers=len(layer_list), proj=proj, rank=rank,
                      alpha=alpha, trainable_params=int(n_params)))
        frozen = [(p, p._version) for p in model.parameters() if not p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0) if optim == "adamw" else \
            (__import__("bitsandbytes").optim.AdamW8bit(params, lr=lr) if optim == "adamw8bit" else None)
        if opt is None:
            raise ValueError("optim must be adamw|adamw8bit")

        # ---- baseline eval (same probe as T8: rows[:1]) ----
        with torch.no_grad():
            probe_before = float(loss_fn(rows[0], seed + 2 ** 36, False).item())
        val_before = None
        if valid_rows:
            with torch.no_grad():
                val_before = sum(float(loss_fn(r, seed + 2 ** 36, False).item()) for r in valid_rows) / len(valid_rows)
        progress(dict(stage="baseline", probe=probe_before, val_loss=val_before))

        out_root = Path(out_root) if out_root else smoke_home
        out_root.mkdir(parents=True, exist_ok=True)
        snap_dir = out_root / "snapshots" / (out_name or task)
        snap_dir.mkdir(parents=True, exist_ok=True)
        snapshots = []

        def evaluate_validation():
            if not valid_rows:
                return None
            with torch.no_grad():
                return sum(float(loss_fn(r, seed + 2 ** 36, False).item()) for r in valid_rows) / len(valid_rows)

        rng = __import__("random").Random(seed)
        order = []
        trace = []
        t_start = time.time()
        for step in range(steps):
            cur_lr = lr_at(step, steps, lr, int(round(warmup_frac * steps)), schedule)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for micro in range(accumulation):
                if not order:
                    order = rows.copy()
                    rng.shuffle(order)
                lv = loss_fn(order.pop(), seed + step * accumulation + micro, True) / accumulation
                if not torch.isfinite(lv):
                    raise ValueError("Non-finite training loss")
                lv.backward()
                total += float(lv.item())
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            opt.step()
            if device_t.type == "cuda":
                torch.cuda.synchronize(device_t)
            ev = dict(stage="step", step=step + 1, steps=steps, loss=total, grad_norm=gn,
                      lr=cur_lr, seconds=round(time.time() - t_start, 2))
            trace.append(ev)
            progress(ev)
            # keep checkpoint state all along (light: CPU copy of factors)
            if (step + 1) % max(1, steps // 4) == 0 or step + 1 == steps:
                probe_v = float(loss_fn(rows[0], seed + 2 ** 36, False).item())
                val_v = evaluate_validation()
                snap_path = snap_dir / f"step_{step + 1:05d}.pt"
                torch.save({k: v.detach().float().cpu().clone() for k, v in factors.items()}, snap_path)
                snapshots.append(dict(step=step + 1, probe=probe_v, val_loss=val_v, path=str(snap_path)))
                progress(dict(stage="checkpoint", step=step + 1, probe=probe_v, val_loss=val_v,
                              snapshot=str(snap_path)))
        # ---- final probe & frozen check ----
        with torch.no_grad():
            probe_after = float(loss_fn(rows[0], seed + 2 ** 36, False).item())
        val_after = evaluate_validation()
        if any(p._version != v for p, v in frozen):
            raise RuntimeError("a frozen base parameter changed")
        nonzero_b = any(p.count_nonzero().item() for k, p in factors.items() if k.endswith(".b"))

        # ---- save (T8-style + client export) ----
        uid = uuid.uuid4().hex
        # T8-style raw factors (metadata "amf") under out_root/adapters/<uid>.safetensors
        from safetensors.torch import save_file
        adir = out_root / "adapters"
        adir.mkdir(exist_ok=True)
        tensors_raw = {k: v.detach().float().cpu().contiguous() for k, v in factors.items()}
        info = dict(task=task, depth=data["depth"], rank=rank, layers=len(layer_list),
                    layer_list=layer_list, proj=proj, alpha=alpha, lr=lr, steps=steps,
                    accumulation=accumulation, seed=seed, optim=optim,
                    optimizer=type(opt).__name__, schedule=schedule, warmup_frac=warmup_frac,
                    ts_mode=ts_mode if task == "dit" else None,
                    dataset=dataset_id, run_id=uid, format="opt-v1",
                    model="ace-music-v1-flash", trainable_params=int(n_params))
        save_file(tensors_raw, str(adir / f"{uid}.safetensors"),
                  metadata={"amf": json.dumps(info)})

        client_dir = None
        if export_client:
            cname = out_name or f"{task}_r{rank}_{len(layer_list)}L"
            client_dir = out_root / "client_export" / cname
            n_t = export_client_lora(factors, alpha, rank, client_dir, task, extra=info)
            progress(dict(stage="export", client_dir=str(client_dir), tensors=n_t))
        best_step = None
        best_val = None
        if snapshots and valid_rows:
            cand = [s for s in snapshots if s.get("val_loss") is not None]
            if cand:
                b = min(cand, key=lambda s: s["val_loss"])
                best_step = b["step"]; best_val = b["val_loss"]
                if export_client:
                    bdir = out_root / "client_export" / (cname + "_best")
                    bfac = torch.load(b["path"], map_location="cpu")
                    export_client_lora(bfac, alpha, rank, bdir, task, extra=dict(info, best_step=best_step))
                    progress(dict(stage="export_best", client_dir=str(bdir), step=best_step, val_loss=best_val))

        report = dict(info, adapter=uid, before=probe_before, after=probe_after,
                      val_before=val_before, val_after=val_after,
                      snapshots=snapshots, best_step=best_step, best_val=best_val,
                      valid_rows=len(valid_rows),
                      best_probe=min(probe_before, probe_after), nonzero_b=bool(nonzero_b),
                      trace=trace, device=str(device_t),
                      peak_mib=round(torch.cuda.max_memory_allocated(device_t) / 2 ** 20, 1) if device_t.type == "cuda" else 0,
                      elapsed_s=round(time.time() - t_start, 1),
                      client_export=str(client_dir) if client_dir else None)
        (out_root / "reports").mkdir(exist_ok=True)
        (out_root / "reports" / f"{uid}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        progress(dict(stage="done", adapter=str(out_root / "adapters" / f"{uid}.safetensors"),
                      client_export=str(client_dir) if client_dir else None))
        return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--home", type=Path, required=True, help="smoke lib dir containing datasets/")
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", default="music", choices=("music", "abc", "dit"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--rank", type=int, default=16, choices=RANKS)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--layers", default="last4", help="last1|last4|last8|all|0,1,23|12-23")
    ap.add_argument("--proj", default="t8", help="t8|full|qvo+mlp")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--accumulation", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--optim", default="adamw", choices=("adamw", "adamw8bit"))
    ap.add_argument("--no-recompute", action="store_false", dest="recompute")
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--schedule", default="cosine", choices=("cosine", "constant"))
    ap.add_argument("--ts-mode", default="logit_normal", choices=("logit_normal", "uniform", "cosine"))
    ap.add_argument("--ts-mu", type=float, default=-0.5)
    ap.add_argument("--ts-sigma", type=float, default=1.0)
    ap.add_argument("--n-ts", type=int, default=1)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--no-client-export", action="store_false", dest="export_client")
    ap.add_argument("--min-frames", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out-name", default=None, help="suffix for client_export dir")
    a = ap.parse_args()

    live_path = None
    if a.out_root:
        a.out_root.mkdir(parents=True, exist_ok=True)
        live_path = a.out_root / f"live_{a.task}.jsonl"

    def emit(e):
        line = json.dumps(e, ensure_ascii=False)
        print("TRACE " + line, flush=True)
        if live_path is not None:
            try:
                with open(live_path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                pass

    report = train_opt(a.home, a.models, a.dataset, task=a.task, device=a.device,
                       steps=a.steps, rank=a.rank, alpha=a.alpha, layers=a.layers,
                       proj=a.proj, lr=a.lr, accumulation=a.accumulation, seed=a.seed,
                       optim=a.optim, recompute=a.recompute, warmup_frac=a.warmup_frac,
                       schedule=a.schedule, ts_mode=a.ts_mode, ts_mu=a.ts_mu, ts_sigma=a.ts_sigma,
                       n_ts=a.n_ts, label_smoothing=a.label_smoothing,
                       export_client=a.export_client, out_root=a.out_root, progress=emit,
                       min_frames=a.min_frames, max_frames=a.max_frames, out_name=a.out_name)
    print("REPORT " + json.dumps({k: report[k] for k in
          ("adapter", "before", "after", "nonzero_b", "trainable_params", "peak_mib",
           "elapsed_s", "client_export", "layers", "layer_list", "proj", "rank", "alpha")},
          ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
