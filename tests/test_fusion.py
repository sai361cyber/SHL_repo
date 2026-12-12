"""Stage 6 tests: cross-modal attention, gated fusion, bounded head (with negative controls).

Run: python tests/test_fusion.py --data_dir <dataset>
"""
import argparse
import os
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from train import (Collate, GatedFusion, GrammarDataset, GrammarScorer, Head,  # noqa: E402
                   add_data_args, lengths_to_pad_mask, load_transcripts, make_split)

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        FAILS.append(name)


def rel(x, y):
    return ((x - y).abs().max() / y.abs().max().clamp(min=1e-12)).item()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    args = p.parse_args()
    torch.manual_seed(0)

    model = GrammarScorer(d=256, init_score=2.8).eval()
    collate = Collate(AutoTokenizer.from_pretrained("bert-base-uncased"))
    tr, _ = make_split(os.path.join(args.data_dir, "csvs", "train.csv"), args.val_frac, args.seed)
    ds = GrammarDataset(tr.iloc[:3].reset_index(drop=True), os.path.join(args.data_dir, "audios", "train"),
                        load_transcripts(args.transcripts), args.max_audio_sec, train=False)
    items = [ds[i] for i in range(3)]
    for it, sec, nw in zip(items, (3, 6, 10), (4, 20, None)):  # deliberately unequal lengths
        it["wav"] = it["wav"][: sec * 16000]
        if nw:
            it["text"] = " ".join(it["text"].split()[:nw])
    b = collate(items)
    out = model(b)
    print(f"     frame_lens={b['frame_lens'].tolist()} text_lens={b['text_lens'].tolist()} "
          f"scores={[round(x, 4) for x in out['score'].tolist()]}")

    # ---- 1. gates sum to 1 per dimension
    g = out["gates"]
    check("gates shape (B, 3 sources, d)", tuple(g.shape) == (3, 3, 256), f"{tuple(g.shape)}")
    err = (g.sum(1) - 1).abs().max().item()
    check("gates sum to 1 over the 3 sources for every (sample, dimension)", err < 1e-6,
          f"max |sum-1|={err:.1e} over {g.shape[0] * g.shape[2]} (sample, dim) pairs")
    check("gates are in [0, 1]", (g >= 0).all().item() and (g <= 1).all().item())
    fu = GatedFusion(256)
    xa, xt, xc = (torch.randn(8, 256) * 100 for _ in range(3))  # large inputs -> saturated softmax
    fused, g2 = fu(xa, xt, xc)
    err2 = (g2.sum(1) - 1).abs().max().item()
    check("gates still sum to 1 with inputs x100 (saturated)", err2 < 1e-6, f"max |sum-1|={err2:.1e}")
    manual = g2[:, 0] * xa + g2[:, 1] * xt + g2[:, 2] * xc
    check("fused == sum_k g_k * v_k", torch.allclose(fused, manual, atol=1e-4))
    check("gates differ per dimension (not one scalar per source)",
          g2[0, 0].std().item() > 1e-3, f"std over dims of gate[0, audio]={g2[0, 0].std().item():.3f}")

    # ---- 2. audio padding does not change c (garbage in the padded frames), and control
    i = 0
    fl, tl = int(b["frame_lens"][i]), int(b["text_lens"][i])
    tseq = out["tseq"][i:i + 1, :tl]
    aseq = out["aseq"][i:i + 1, :fl]
    tmask = torch.zeros(1, tl, dtype=torch.bool)
    c_ref = model.cross(tseq, aseq, tmask, torch.zeros(1, fl, dtype=torch.bool))
    garbage = torch.randn(1, 700, 256) * 10  # 700 extra frames of large noise
    aseq_pad = torch.cat([aseq, garbage], 1)
    amask = lengths_to_pad_mask(torch.tensor([fl]), fl + 700)
    c_pad = model.cross(tseq, aseq_pad, tmask, amask)
    e = rel(c_pad, c_ref)
    check("c unchanged when 700 garbage frames are appended and masked", e < 1e-5, f"rel diff={e:.1e}")
    c_nomask = model.cross(tseq, aseq_pad, tmask, amask, use_audio_mask=False)
    e_ctrl = rel(c_nomask, c_ref)
    check("(control) same garbage WITHOUT the audio key_padding_mask changes c", e_ctrl > 1e-2,
          f"rel diff={e_ctrl:.2f}")
    aseq_zero = torch.cat([aseq, torch.zeros(1, 700, 256)], 1)
    e_zero = rel(model.cross(tseq, aseq_zero, tmask, amask, use_audio_mask=False), c_ref)
    check("(control) even ZERO padding without the mask changes c (zeros still get softmax weight)",
          e_zero > 1e-2, f"rel diff={e_zero:.2f}")

    # ---- 3. end to end: a clip alone == the same clip in the padded batch (c and score)
    errs = []
    for k in range(3):
        o1 = model(collate([items[k]]))
        errs.append((rel(o1["c"][0], out["c"][k]), abs(o1["score"][0] - out["score"][k]).item()))
    print(f"     per clip (c rel diff, |score diff|)={[(f'{x:.1e}', f'{y:.1e}') for x, y in errs]}")
    check("c and score: alone == in padded batch", max(x for x, _ in errs) < 1e-4 and max(y for _, y in errs) < 1e-5)
    o_bad = model(b, use_audio_mask=False)
    e_bad = max(abs(o_bad["score"][k] - out["score"][k]).item() for k in range(2))
    ec_bad = max(rel(o_bad["c"][k], out["c"][k]) for k in range(2))
    check("(control) batch WITHOUT the audio key_padding_mask changes c / score of the padded clips",
          ec_bad > 1e-2, f"c rel diff={ec_bad:.2f}, |score diff|={e_bad:.1e}")

    # ---- 4. predictions stay in range, including extreme logits
    z = torch.tensor([-1e9, -1e4, -100.0, -88.0, -20.0, -17.0, -16.0, -10.0, 0.0, 10.0, 15.0, 16.0,
                      17.0, 20.0, 100.0, 1e4, 1e9, float("inf"), float("-inf")])
    s = Head.bound(z)
    print("     z -> score: " + ", ".join(f"{a:g}->{v:.7f}" for a, v in zip(z.tolist(), s.tolist())))
    check("closed range: 1 <= score <= 5 for every z (incl. +-inf)", (s >= 1).all().item() and (s <= 5).all().item())
    check("no NaN for any z", torch.isfinite(s).all().item())
    strict = (s > 1) & (s < 5)
    zs = torch.linspace(-120, 120, 240001)
    ss = Head.bound(zs)
    inside = zs[(ss > 1) & (ss < 5)]
    print(f"     float32: strictly inside (1, 5) only for z in [{inside.min().item():.2f}, {inside.max().item():.2f}]")
    check("strictly inside (1, 5) for every tested z", strict.all().item(),
          f"{(~strict).sum().item()} of {len(z)} hit exactly 1 or 5")
    big = model.head(torch.randn(16, 256) * 1e3)[0]
    check("head on fused inputs x1000 stays in [1, 5]", (big >= 1).all().item() and (big <= 5).all().item(),
          f"min={big.min().item():.4f} max={big.max().item():.4f}")
    model.train()
    m0 = model.head(torch.zeros(1, 256))[0]
    model.eval()
    check("init: head starts at the train mean 2.8 on a zero input", abs(model.head(torch.zeros(1, 256))[0].item() - 2.8) < 0.3,
          f"score(0)={model.head(torch.zeros(1, 256))[0].item():.4f} (train-mode {m0.item():.4f})")

    print(f"\n{len(FAILS)} failed" + (f": {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
