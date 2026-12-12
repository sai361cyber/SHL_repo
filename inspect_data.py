"""Stage 2: inspect the unzipped dataset before designing anything.

Prints: CSV columns and dtypes, label distribution, missing/extra audio files,
the real container/codec/sample-rate/channel layout of every clip (the brief says
"mono 16 kHz .wav" -- we check instead of assuming), clip durations, and a rough
per-clip noise-floor SNR estimate to decide whether denoising is worth it.

Usage: python inspect_data.py --data_dir /path/to/dataset
"""
import argparse
import os
from collections import Counter

import av
import numpy as np
import pandas as pd


def probe(path):
    """Header info + decoded 16 kHz mono signal (PyAV reads WAV and MP4/AAC alike)."""
    with av.open(path) as c:
        s = c.streams.audio[0]
        info = dict(container=c.format.name, codec=s.codec_context.name,
                    sr=s.codec_context.sample_rate, ch=s.codec_context.channels)
        rs = av.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks = [o.to_ndarray().reshape(-1) for f in c.decode(audio=0) for o in rs.resample(f)]
        chunks += [o.to_ndarray().reshape(-1) for o in rs.resample(None)]
    wav = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    info["dur"] = len(wav) / 16000
    info["peak"] = float(np.abs(wav).max()) if len(wav) else 0.0
    # Noise-floor SNR proxy: 25 ms frame energies, loud frames (p95) vs quiet frames (p10).
    # Not a true SNR, but low values flag clips whose pauses are filled with background noise.
    n = 400
    fr = wav[: len(wav) // n * n].reshape(-1, n)
    e = (fr.astype(np.float64) ** 2).mean(1) + 1e-12
    info["snr_proxy_db"] = float(10 * np.log10(np.percentile(e, 95) / np.percentile(e, 10))) if len(e) else np.nan
    info["clip_frac"] = float((np.abs(wav) > 0.999).mean()) if len(wav) else 0.0
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="dataset")
    args = ap.parse_args()
    d = args.data_dir
    pd.set_option("display.width", 140)

    for split in ["train", "test"]:
        csv = os.path.join(d, "csvs", f"{split}.csv")
        df = pd.read_csv(csv)
        adir = os.path.join(d, "audios", split)
        print(f"\n===== {split}: {csv} =====")
        print(f"rows={len(df)} columns={list(df.columns)} dtypes={dict(df.dtypes.astype(str))}")
        print(f"null cells per column: {df.isna().sum().to_dict()}")
        print(f"duplicate filenames: {df['filename'].duplicated().sum()}")
        if "label" in df:
            lab = df["label"]
            print(f"label min={lab.min()} max={lab.max()} mean={lab.mean():.3f} std={lab.std():.3f}")
            print(f"non-integer labels: {(lab % 1 != 0).sum()} of {len(lab)}")
            print("label counts:\n" + lab.value_counts().sort_index().to_string())

        on_disk = {os.path.splitext(f)[0] for f in os.listdir(adir) if not f.startswith(".")}
        listed = set(df["filename"].astype(str))
        print(f"files on disk={len(on_disk)} | missing (in csv, not on disk)={sorted(listed - on_disk)}"
              f" | extra (on disk, not in csv)={sorted(on_disk - listed)}")

        rows = []
        for fid in df["filename"]:
            p = os.path.join(adir, f"{fid}.wav")
            if not os.path.exists(p):
                continue
            try:
                rows.append({"filename": fid, **probe(p)})
            except Exception as ex:  # unreadable file
                rows.append({"filename": fid, "error": repr(ex)})
        info = pd.DataFrame(rows)
        if "error" in info:
            print("UNREADABLE:\n" + info[info["error"].notna()][["filename", "error"]].to_string())
            info = info[info["error"].isna()]
        print(f"containers: {dict(Counter(info['container']))}")
        print(f"codecs: {dict(Counter(info['codec']))}")
        print(f"sample rates: {dict(Counter(info['sr']))}")
        print(f"channels: {dict(Counter(info['ch']))}")
        print("duration (s): " + info["dur"].describe(percentiles=[.1, .5, .9]).round(2).to_dict().__repr__())
        print(f"clips > 60 s: {(info['dur'] > 60).sum()} | < 10 s: {(info['dur'] < 10).sum()}")
        print(f"peak amplitude: min={info['peak'].min():.3f} median={info['peak'].median():.3f}"
              f" | clips with >0.1% clipped samples: {(info['clip_frac'] > 1e-3).sum()}")
        print("noise-floor SNR proxy (dB, lower = noisier): "
              + info["snr_proxy_db"].describe(percentiles=[.1, .5, .9]).round(1).to_dict().__repr__())
        cols = ["filename", "snr_proxy_db", "dur", "sr", "container"]
        if "label" in df:
            info = info.merge(df, on="filename")
            cols.append("label")
            r = np.corrcoef(info["snr_proxy_db"], info["label"])[0, 1]
            print(f"Pearson(SNR proxy, label) = {r:.3f}  (if large, noise is confounded with score)")
            r = np.corrcoef(info["dur"], info["label"])[0, 1]
            print(f"Pearson(duration, label)  = {r:.3f}")
        print("10 noisiest clips:\n" + info.sort_values("snr_proxy_db")[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
