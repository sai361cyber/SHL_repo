"""Audio decoding shared by train.py, test.py and transcribe.py.

The brief says every clip is a mono 16 kHz .wav. inspect_data.py shows otherwise: 21/68 train
".wav" files are MP4/AAC, sample rates are 8 to 48 kHz, 6 clips are stereo. So we decode with
PyAV (bundled FFmpeg reads WAV and MP4) and resample everything to 16 kHz mono float32.
"""
from typing import Optional, Tuple

import av
import numpy as np

TARGET_SR = 16000


def load_audio(path: str, max_sec: Optional[float] = None, sr: int = TARGET_SR,
               return_full_dur: bool = False):
    """Decode, downmix to mono, resample to `sr`, keep only the first `max_sec` seconds.

    Decoding stops as soon as `max_sec` is reached, so a 60 s clip truncated to 30 s costs half.
    With return_full_dur=True also returns the clip's full length in seconds from the container
    header (checked equal to the decoded length on WAV and AAC files: 45.06 s, 61.0195 s).
    """
    max_samples = None if max_sec is None else int(round(max_sec * sr))
    resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
    chunks, n = [], 0
    with av.open(path) as container:
        full_dur = container.duration / 1e6 if container.duration else float("nan")
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                x = out.to_ndarray().reshape(-1)
                chunks.append(x)
                n += x.shape[0]
            if max_samples is not None and n >= max_samples:
                break
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    wav = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(1, np.float32)
    if max_samples is not None:
        wav = wav[:max_samples]
    if return_full_dur:
        if not np.isfinite(full_dur):
            full_dur = len(wav) / sr
        return wav, full_dur
    return wav
