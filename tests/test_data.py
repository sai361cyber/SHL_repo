"""Stage 3 tests: Dataset, augmentation, worker seeding.

Run: python tests/test_data.py --data_dir <dataset>   (prints each check and its numbers; exits 1 on failure)
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from audio_io import load_audio  # noqa: E402
from train import (GrammarDataset, add_data_args, load_transcripts, make_loader_generator,  # noqa: E402
                   make_split, truncate_words)

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        FAILS.append(name)


def list_collate(batch):  # module-level so spawn workers (macOS) can pickle it
    return batch


def run(ds, num_workers, seed, epochs=(0,), batch_size=4):
    """Return per-epoch lists of batches as (ids, wavs, gains, snrs, workers)."""
    out = []
    for e in epochs:
        ds.set_epoch(e)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                        collate_fn=list_collate, generator=make_loader_generator(seed),
                        persistent_workers=False)
        out.append([[(b["id"], b["wav"], b["gain_db"], b["snr_db"], b["worker"]) for b in batch]
                    for batch in dl])
    return out


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    args = p.parse_args()
    adir = os.path.join(args.data_dir, "audios", "train")
    tr, va = make_split(os.path.join(args.data_dir, "csvs", "train.csv"), args.val_frac, args.seed)
    tx = load_transcripts(args.transcripts)

    # ---- split
    check("split sizes 54/14", (len(tr), len(va)) == (54, 14), f"train={len(tr)} val={len(va)}")
    check("split is disjoint", not set(tr.filename) & set(va.filename))
    tr2, va2 = make_split(os.path.join(args.data_dir, "csvs", "train.csv"), args.val_frac, args.seed)
    check("split is deterministic for a fixed seed", list(va.filename) == list(va2.filename))
    vc, tc = va["label"].value_counts(), tr["label"].value_counts()
    counts = vc.add(tc, fill_value=0).astype(int)
    print("     val label counts:  ", vc.sort_index().to_dict())
    print("     train label counts:", tc.sort_index().to_dict())
    check("1.0 in train, 1.5 in val", tc.get(1.0, 0) == 1 and vc.get(1.5, 0) == 1)
    check("4.0, 4.5 and 5.0 have exactly 1 clip in val, the rest in train",
          all(vc.get(v, 0) == 1 and tc.get(v, 0) == counts[v] - 1 for v in (4.0, 4.5, 5.0)))
    check("every label value except 1.0 has >= 1 clip in val",
          set(vc.index) == set(counts.index) - {1.0}, f"val values={sorted(vc.index)}")
    check("every label value in val also occurs in train, except 1.5",
          set(vc.index) - set(tc.index) == {1.5}, f"val-only={sorted(set(vc.index) - set(tc.index))}")
    if os.environ.get("SPLIT_ONLY"):
        print(f"\n{len(FAILS)} failed"); sys.exit(1 if FAILS else 0)

    sub = tr.iloc[:12].reset_index(drop=True)  # 12 clips keeps the test quick
    ds_tr = GrammarDataset(sub, adir, tx, args.max_audio_sec, train=True, seed=args.seed)

    # ---- 1. measured SNR and gain ranges
    snr_err, snrs, gains = [], [], []
    for epoch in range(3):
        ds_tr.set_epoch(epoch)
        for i in range(len(sub)):
            clean = load_audio(os.path.join(adir, f"{sub.filename[i]}.wav"), max_sec=args.max_audio_sec)
            item = ds_tr[i]
            g = 10 ** (item["gain_db"] / 20)
            sig = clean.astype(np.float64) * g
            noise = item["wav"].numpy().astype(np.float64) - sig
            measured = 10 * np.log10(np.mean(sig ** 2) / np.mean(noise ** 2))
            snr_err.append(abs(measured - item["snr_db"]))
            snrs.append(measured)
            gains.append(item["gain_db"])
    check("measured SNR within [15, 30] dB", 15 - 0.1 <= min(snrs) and max(snrs) <= 30 + 0.1,
          f"min={min(snrs):.2f} max={max(snrs):.2f} over {len(snrs)} draws")
    check("measured SNR matches drawn SNR", max(snr_err) < 0.2, f"max |err|={max(snr_err):.3f} dB")
    check("gain within [-6, 6] dB", -6 <= min(gains) and max(gains) <= 6,
          f"min={min(gains):.2f} max={max(gains):.2f}")
    noise_gauss = noise / noise.std()
    kurt = float(np.mean(noise_gauss ** 4))
    check("added noise is Gaussian (kurtosis ~3)", abs(kurt - 3) < 0.1, f"kurtosis={kurt:.3f}")

    # ---- 2. augmentation off for validation
    ds_va = GrammarDataset(va.iloc[:4].reset_index(drop=True), adir, tx, args.max_audio_sec, train=False)
    same = []
    for e in (0, 1):
        ds_va.set_epoch(e)
        for i in range(4):
            raw = load_audio(os.path.join(adir, f"{va.filename[i]}.wav"), max_sec=args.max_audio_sec)
            it = ds_va[i]
            same.append(np.array_equal(it["wav"].numpy(), raw) and np.isnan(it["gain_db"]))
    check("val items equal the raw decoded audio (no aug), any epoch", all(same))
    check("truncation to max_audio_sec", ds_va[0]["wav"].shape[0] <= int(args.max_audio_sec * 16000),
          f"len={ds_va[0]['wav'].shape[0]}")

    # ---- 3. two workers do not repeat each other's draws
    (ep,) = run(ds_tr, num_workers=2, seed=args.seed)
    items = [x for batch in ep for x in batch]
    workers = sorted({x[4] for x in items})
    draws = [(round(x[2], 9), round(x[3], 9)) for x in items]
    check("both workers were used", workers == [0, 1], f"workers={workers}")
    check("no two samples share a (gain, snr) draw", len(set(draws)) == len(draws),
          f"{len(set(draws))} unique / {len(draws)}")
    w0 = {d for x, d in zip(items, draws) if x[4] == 0}
    w1 = {d for x, d in zip(items, draws) if x[4] == 1}
    check("worker 0 and worker 1 draw sets are disjoint", not (w0 & w1), f"|w0|={len(w0)} |w1|={len(w1)}")

    # ---- 4. same seed -> same batches; different seed -> different; 0 vs 2 workers identical
    def sig(epochs):
        return [[(x[0], x[2], x[3], x[1].sum().item()) for x in b] for ep in epochs for b in ep]
    a = sig(run(ds_tr, 2, args.seed, epochs=(0, 1)))
    b = sig(run(ds_tr, 2, args.seed, epochs=(0, 1)))
    c = sig(run(ds_tr, 2, args.seed + 1, epochs=(0, 1)))
    z = sig(run(ds_tr, 0, args.seed, epochs=(0, 1)))
    check("same seed, 2 workers: identical batches (order, ids, draws, audio)", a == b)
    check("different seed: different batches", a != c)
    check("num_workers=0 gives the same run as num_workers=2", a == z)

    # ---- 5. draws change between epochs (set_epoch reaches the workers)
    e0, e1 = run(ds_tr, 2, args.seed, epochs=(0, 1))
    d0 = {x[0]: (x[2], x[3]) for bt in e0 for x in bt}
    d1 = {x[0]: (x[2], x[3]) for bt in e1 for x in bt}
    check("every sample gets a new draw in epoch 1", all(d0[k] != d1[k] for k in d0))

    # ---- znorm would erase the gain (why pre-processing is off by default)
    ds_z = GrammarDataset(sub.iloc[:1], adir, tx, args.max_audio_sec, train=False, znorm=True)
    zn_clean = ds_z[0]["wav"].numpy().astype(np.float64)
    x = load_audio(os.path.join(adir, f"{sub.filename[0]}.wav"), max_sec=args.max_audio_sec)
    xg = x * np.float32(10 ** (6 / 20))  # +6 dB gain, no noise
    zn_gain = (xg - xg.mean()) / (xg.std() + 1e-7)
    diff = float(np.abs(zn_gain - zn_clean).max())
    check("(info) z-norm maps a +6 dB clip back onto the clean clip -> gain cancelled",
          diff < 1e-4, f"max |znorm(g*x) - znorm(x)| = {diff:.2e}")

    # ---- transcript truncation
    t = "a b c d e f g h i j"
    check("truncate_words keeps ceil(n * 30/60) words", truncate_words(t, 30, 60) == "a b c d e")
    check("truncate_words leaves short clips alone", truncate_words(t, 30, 25) == t)
    full = tx[sub.filename[0]]
    kept = ds_tr[0]["text"]
    print(f"     {sub.filename[0]}: {len(full.split())} words -> {len(kept.split())} kept")

    print(f"\n{len(FAILS)} failed" + (f": {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
