"""Step 0 (offline, run once): make transcripts with Whisper.

The brief scores grammar "from an audio clip and its transcript", but the dataset has
no transcripts (the CSVs only hold filename and label). So we produce them with an ASR
model and cache them in dataset/transcripts.csv. This is the usual ASR -> text recipe
in spoken-grammar scoring (e.g. Whisper + text model solutions for the SHL Kaggle task).

Transcripts come from the clean, un-augmented audio, so train and test see the same
kind of text. Whisper handles >30 s clips through the pipeline's chunking.

Usage: python transcribe.py --data_dir dataset --asr_model openai/whisper-base.en
"""
import argparse
import os

import pandas as pd
import torch
from transformers import pipeline

from audio_io import load_audio, TARGET_SR


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="dataset")
    p.add_argument("--asr_model", default="openai/whisper-base.en")
    p.add_argument("--max_audio_sec", type=float, default=60.0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.join(args.data_dir, "transcripts.csv")

    torch.manual_seed(0)
    asr = pipeline("automatic-speech-recognition", model=args.asr_model, device="cpu",
                   chunk_length_s=30)
    rows = []
    for split in ["train", "test"]:
        df = pd.read_csv(os.path.join(args.data_dir, "csvs", f"{split}.csv"))
        for i, fid in enumerate(df["filename"]):
            wav = load_audio(os.path.join(args.data_dir, "audios", split, f"{fid}.wav"),
                             max_sec=args.max_audio_sec)
            # greedy decoding -> deterministic transcripts
            text = asr({"raw": wav, "sampling_rate": TARGET_SR})["text"].strip()
            rows.append({"filename": fid, "split": split, "transcript": text})
            print(f"[{split} {i + 1}/{len(df)}] {fid} ({len(wav) / TARGET_SR:.1f}s): {text[:90]}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} transcripts to {out}")


if __name__ == "__main__":
    main()
