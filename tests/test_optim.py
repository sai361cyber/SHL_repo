"""Stage 7 tests: 4 param groups, no decay on biases / LayerNorm / layer scalars, LR schedule,
loss terms, and how far AdamW can move the layer-weight scalars in a short run.

Run: python tests/test_optim.py
"""
import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from train import (GrammarScorer, build_optimizer, build_scheduler, compute_loss,  # noqa: E402
                   print_param_groups)

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        FAILS.append(name)


def main():
    torch.manual_seed(0)
    lr_seq, lr_head, wd = 1e-4, 1e-3, 0.01
    model = GrammarScorer(d=256, init_score=2.8)
    opt = build_optimizer(model, lr_seq, lr_head, wd)
    print("param groups:")
    print_param_groups(opt)
    for g in opt.param_groups:
        print(f"  {g['group']}: {', '.join(g['names'])}")

    G = {g["group"]: g for g in opt.param_groups}
    check("exactly 4 groups", list(G) == ["seq/decay", "seq/no_decay", "head/decay", "head/no_decay"])
    in_groups = [id(p) for g in opt.param_groups for p in g["params"]]
    trainable = [p for p in model.parameters() if p.requires_grad]
    check("every trainable param in exactly one group", len(in_groups) == len(set(in_groups)) == len(trainable),
          f"in groups={len(in_groups)} trainable={len(trainable)}")
    frozen = {id(p) for p in model.enc.parameters()}
    check("no frozen encoder param in any group", not (frozen & set(in_groups)))

    nd = {id(p) for k in ("seq/no_decay", "head/no_decay") for p in G[k]["params"]}
    biases = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "bias" in n.split(".")[-1]]
    lns = [(f"{mn}.{pn}", p) for mn, m in model.named_modules() if isinstance(m, nn.LayerNorm)
           for pn, p in m.named_parameters() if p.requires_grad]  # frozen encoder LNs are in no group
    scalars = [(n, p) for n, p in model.named_parameters() if n.endswith("layer_logits")]
    check(f"all {len(biases)} biases have no decay", all(id(p) in nd for _, p in biases),
          f"{[n for n, p in biases if id(p) not in nd]}")
    check(f"all {len(lns)} LayerNorm params have no decay (found by module type)",
          all(id(p) in nd for _, p in lns), f"missing={[n for n, p in lns if id(p) not in nd]} of {[n for n, _ in lns]}")
    check(f"both layer-weight scalar vectors have no decay and the head LR",
          len(scalars) == 2 and all(id(p) in {id(q) for q in G['head/no_decay']['params']} for _, p in scalars))
    check("decay groups hold only matrices (dim >= 2)",
          all(p.dim() >= 2 for k in ("seq/decay", "head/decay") for p in G[k]["params"]))
    check("lr / wd per group", [(g["lr"], g["weight_decay"]) for g in opt.param_groups]
          == [(lr_seq, wd), (lr_seq, 0.0), (lr_head, wd), (lr_head, 0.0)])
    seq_names = " ".join(G["seq/decay"]["names"] + G["seq/no_decay"]["names"])
    head_names = " ".join(G["head/decay"]["names"] + G["head/no_decay"]["names"])
    check("seq LR covers projections, Transformer layer, GRU, cross-attention",
          all(k in seq_names for k in ("audio.proj", "audio.encoder", "text.proj", "text.gru", "text.out", "cross.attn")))
    check("head LR covers layer scalars, gate, MLP head",
          all(k in head_names for k in ("layer_logits", "fusion.gate", "head.mlp")) and "cross" not in head_names)

    # ---- schedule: 54 clips / batch 4 = 14 steps/epoch x 5 epochs = 70 optimizer steps
    total = math.ceil(54 / 4) * 5
    sched, W = build_scheduler(opt, total, 0.1)
    lrs = []
    for _ in range(total):
        lrs.append(opt.param_groups[0]["lr"])  # lr used by this optimizer step
        opt.step()
        sched.step()
    print(f"     total={total} warmup={W}  lr_seq by step: " + " ".join(f"{x:.1e}" for x in lrs[:9]) +
          f" ... {lrs[-3]:.1e} {lrs[-2]:.1e} {lrs[-1]:.1e}")
    check("warmup is 10% (7 steps), first step uses lr/7 (not 0)", W == 7 and abs(lrs[0] - lr_seq / 7) < 1e-12)
    check("peak lr reached at step 7", abs(max(lrs) - lr_seq) < 1e-12 and lrs.index(max(lrs)) == 6)
    check("strictly increasing during warmup, non-increasing after",
          all(lrs[i] < lrs[i + 1] for i in range(6)) and all(lrs[i] >= lrs[i + 1] for i in range(6, total - 1)))
    check("cosine ends near 0 but every step has lr > 0", 0 < lrs[-1] < 0.01 * lr_seq, f"last={lrs[-1]:.2e}")
    hl = opt.param_groups[2]["lr"]
    check("head groups follow the same multiplier", abs(hl / lr_head - opt.param_groups[0]["lr"] / lr_seq) < 1e-9)

    # ---- loss terms
    pred, y = torch.tensor([2.0, 3.0, 4.5]), torch.tensor([3.0, 3.0, 2.5])
    tot, l1, mse = compute_loss(pred, y, 0.5, 0.5)
    check("loss = 0.5*L1 + 0.5*MSE", abs(l1 - 1.0) < 1e-6 and abs(mse - 5 / 3) < 1e-6
          and abs(tot - (0.5 * 1.0 + 0.5 * 5 / 3)) < 1e-6, f"L1={l1:.4f} MSE={mse:.4f} total={tot:.4f}")

    # ---- challenge: how far can AdamW move the zero-initialised layer logits in 70 steps?
    for lr in (1e-3, 3e-3, 1e-2):
        logits = nn.Parameter(torch.zeros(13))
        o = torch.optim.AdamW([{"params": [logits], "lr": lr, "weight_decay": 0.0}])
        sc, _ = build_scheduler(o, total, 0.1)
        target = torch.zeros(13); target[6] = 1.0
        for _ in range(total):  # worst case for "not moving": a perfectly consistent gradient
            o.zero_grad()
            (-(torch.softmax(logits, 0) * target).sum()).backward()
            o.step(); sc.step()
        w = torch.softmax(logits, 0)
        print(f"     lr_head={lr:.0e}: after {total} steps max logit move={logits.abs().max().item():.3f}, "
              f"favoured layer weight={w[6].item():.4f} (uniform={1/13:.4f})")

    print(f"\n{len(FAILS)} failed" + (f": {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
