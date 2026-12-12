"""Inference: load a checkpoint, print Pearson and RMSE, write preds.csv in the original file order.

Spec: "test.py: a single .py code file for model inference; loads the checkpoint, prints the same
metrics, and writes preds.csv with the sample id, true score and predicted score in the original
file order." The model classes are imported from train.py, so the architecture is defined once.

  python test.py --ckpt checkpoints/best.pt --split val  --out results/preds.csv
  python test.py --ckpt checkpoints/best.pt --split test --out results/preds_test.csv   (no labels)
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train import (Collate, GrammarDataset, GrammarScorer, load_trainable_state, load_transcripts,
                   predict, regression_metrics, seed_everything)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "best.pt"))
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--data_dir", default=None, help="defaults to the one stored in the checkpoint")
    p.add_argument("--out", default="preds.csv")
    p.add_argument("--num_workers", type=int, default=0)
    args = p.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    data_dir = args.data_dir or a["data_dir"]
    seed_everything(a["seed"])
    print(f"checkpoint {args.ckpt}: epoch {ck['epoch']}, stored val Pearson={ck['val_pearson']:.4f} "
          f"RMSE={ck['val_rmse']:.4f}")

    if args.split == "val":
        full = pd.read_csv(os.path.join(data_dir, "csvs", "train.csv"))
        val_ids = set(ck["val_ids"])
        df = full[full["filename"].isin(val_ids)].reset_index(drop=True)  # original file order
        assert len(df) == len(val_ids), "val ids in checkpoint not all found in train.csv"
        adir = os.path.join(data_dir, "audios", "train")
    else:
        df = pd.read_csv(os.path.join(data_dir, "csvs", "test.csv"))  # unlabelled
        adir = os.path.join(data_dir, "audios", "test")

    from transformers import AutoTokenizer
    model = GrammarScorer(a["d"], a["w2v"], a["bert"], init_score=ck["train_mean"], dropout=a["dropout"])
    load_trainable_state(model, ck["model"])
    model.eval()
    ds = GrammarDataset(df, adir, load_transcripts(a["transcripts"]), a["max_audio_sec"], train=False,
                        seed=a["seed"], truncate_text=bool(a["truncate_text"]), znorm=bool(a["znorm"]))
    dl = DataLoader(ds, batch_size=a["batch_size"], shuffle=False, num_workers=args.num_workers,
                    collate_fn=Collate(AutoTokenizer.from_pretrained(a["bert"])))
    ids, y, pr, (tot, l1, mse) = predict(model, dl, a["l1_weight"], a["mse_weight"])
    assert ids == list(df["filename"]), "prediction order differs from file order"

    if args.split == "val":
        pear, rmse = regression_metrics(pr, y)
        print(f"{args.split}: n={len(ids)} | L1={l1:.4f} MSE={mse:.4f} total={tot:.4f} "
              f"| Pearson={pear:.4f} RMSE={rmse:.4f}")
        true = y
    else:
        print(f"test: n={len(ids)} | no labels in test.csv, so Pearson/RMSE cannot be computed")
        true = [np.nan] * len(ids)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.DataFrame({"filename": ids, "true_score": true, "pred_score": np.round(pr, 4)}).to_csv(args.out, index=False)
    print(f"wrote {len(ids)} rows to {args.out}")


if __name__ == "__main__":
    main()
