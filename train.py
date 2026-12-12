"""Spoken grammar scoring (1-5) from audio + transcript. Training script (single file, CPU).

Built in stages; this file grows section by section:
  [stage 3] data: split, Dataset (read on request -> truncate -> train-only augment -> pre-process),
            per-sample RNG seeding
  [stage 4] collate_fn, padding masks, wav2vec2 frame-length formula
  [stage 5] frozen encoders, layer-weighted sums, audio stream (a), text stream (t)
  [stage 6] cross-modal attention (c), three-way gated fusion, MLP head bounded to (1, 5)
  [stage 7] loss (weighted L1 + MSE), AdamW with 4 param groups, warmup + cosine per optimizer step
  [stage 8] metrics, training loop, checkpoint, main()

Run: python train.py --data_dir <dataset> --epochs 5 --num_workers 2
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset, get_worker_info

from audio_io import load_audio, TARGET_SR

HERE = os.path.dirname(os.path.abspath(__file__))


# ============================================================================ reproducibility
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================================ split
LABEL_BINS = [0.0, 2.0, 2.5, 3.0, 5.0]  # (0,2.0] (2.0,2.5] (2.5,3.0] (3.0,5.0] -> 17/12/25/14 clips


def make_split(train_csv: str, val_frac: float = 0.2, seed: int = 42,
               force_train=(1.0,), force_val=(1.5,)):
    """Stratified split on 4 label bins, with fixed placement of rare label values.

    Rare values first (a first seed-42 split put both 1.0 and 1.5 in val, leaving train with
    nothing below 2.0; a second put two of the three 5.0 clips in val):
      - label values in force_train / force_val go entirely to train / val
        (default: 1.0 -> train as the low anchor, 1.5 -> val to test <2.0 generalisation);
      - any other label value with <= 3 clips (4.0, 4.5, 5.0): exactly 1 to val, the rest to train;
      - every other label value gets at least 1 clip in val (so 3.5 is always tested).
    The remaining clips are stratified on LABEL_BINS (raw labels can't be: too many singletons),
    and the remaining val slots, round(val_frac * N) minus the ones placed above, are shared across
    bins by largest remainder so the total is exact (68 clips -> 14 val).
    """
    df = pd.read_csv(train_csv)
    rng = np.random.RandomState(seed)
    is_val = np.zeros(len(df), bool)
    fixed = np.zeros(len(df), bool)
    counts = df["label"].value_counts()
    for v in sorted(counts.index):
        idx = np.where(df["label"].to_numpy() == v)[0]
        rng.shuffle(idx)
        if v in force_train or v in force_val:
            fixed[idx] = True
            is_val[idx] = v in force_val
        elif counts[v] <= 3:
            fixed[idx] = True
            is_val[idx[0]] = True
        else:  # guarantee one val clip, leave the rest to stratification
            fixed[idx[0]] = True
            is_val[idx[0]] = True
    n_val = int(round(val_frac * len(df))) - int(is_val.sum())
    bins = pd.cut(df["label"], LABEL_BINS, labels=False).to_numpy()
    free = ~fixed
    sizes = np.bincount(bins[free], minlength=len(LABEL_BINS) - 1)
    quota = sizes * n_val / free.sum()
    take = np.floor(quota).astype(int)
    for b in np.argsort(-(quota - take), kind="stable")[: n_val - take.sum()]:
        take[b] += 1
    for b in range(len(sizes)):
        idx = np.where(free & (bins == b))[0]
        rng.shuffle(idx)
        is_val[idx[: take[b]]] = True
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def load_transcripts(path: str) -> dict:
    """Cached Whisper base.en transcripts (made by transcribe.py; the dataset ships none)."""
    df = pd.read_csv(path, keep_default_na=False)
    return dict(zip(df["filename"], df["transcript"]))


def truncate_words(text: str, max_sec: float, full_dur: float) -> str:
    """Approximate text/audio alignment: keep the share of words that matches the kept audio,
    ceil(n_words * min(1, max_sec / full_dur)). Assumes a constant speaking rate (it isn't)."""
    words = text.split()
    if not words or not full_dur or full_dur <= max_sec:
        return text
    keep = math.ceil(len(words) * max_sec / full_dur)
    return " ".join(words[:keep])


# ============================================================================ dataset
class GrammarDataset(Dataset):
    """Spec: "A custom Data loader that reads each wav from disk when the sample is requested.
    Truncate to the first --max_audio_sec seconds, apply the train-only augmentation below, then
    execute any pre-processing (if any)."

    Seeding (option B): the augmentation RNG is keyed on (seed, epoch, sample index), so a draw does
    not depend on which worker loads the sample. Different samples -> different streams (workers
    never repeat each other), set_epoch() -> new draws every epoch, fixed seed -> same run for any
    --num_workers. The loop must call set_epoch(e) before iterating; persistent_workers must stay
    False so workers receive the updated copy.
    """

    def __init__(self, df, audio_dir, transcripts, max_audio_sec=30.0, train=False, seed=42,
                 truncate_text=True, znorm=False):
        self.ids = df["filename"].astype(str).tolist()
        self.labels = (df["label"].astype(float).tolist() if "label" in df
                       else [float("nan")] * len(df))
        self.audio_dir, self.transcripts = audio_dir, transcripts
        self.max_audio_sec, self.train, self.seed = max_audio_sec, train, seed
        self.truncate_text, self.znorm = truncate_text, znorm
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.ids)

    def rng_for(self, idx: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.epoch, idx])

    @staticmethod
    def augment(wav: np.ndarray, rng: np.random.Generator):
        """Spec: "Random gain of up to plus or minus 6 dB, then additive Gaussian noise at a random
        signal-to-noise ratio between 15 and 30 dB." SNR is relative to the gained signal's power."""
        gain_db = rng.uniform(-6.0, 6.0)
        wav = wav * np.float32(10.0 ** (gain_db / 20.0))
        snr_db = rng.uniform(15.0, 30.0)
        p_sig = float(np.mean(wav.astype(np.float64) ** 2))
        noise_std = math.sqrt(p_sig / 10.0 ** (snr_db / 10.0))
        noise = rng.standard_normal(wav.shape[0]).astype(np.float32) * np.float32(noise_std)
        return (wav + noise).astype(np.float32), gain_db, snr_db

    def __getitem__(self, idx):
        fid = self.ids[idx]
        # 1. read from disk now, 2. truncate (decoding stops at max_audio_sec)
        wav, full_dur = load_audio(os.path.join(self.audio_dir, f"{fid}.wav"),
                                   max_sec=self.max_audio_sec, return_full_dur=True)
        # 3. train-only augmentation
        gain_db = snr_db = float("nan")
        if self.train:
            wav, gain_db, snr_db = self.augment(wav, self.rng_for(idx))
        # 4. pre-processing: none by default. Per-clip z-normalisation (--znorm) would divide the
        #    random gain back out, turning the required gain augmentation into a no-op.
        if self.znorm:
            wav = (wav - wav.mean()) / (wav.std() + 1e-7)
        text = self.transcripts.get(fid, "")
        if self.truncate_text:
            text = truncate_words(text, self.max_audio_sec, full_dur)
        wi = get_worker_info()
        return {"id": fid, "idx": idx, "wav": torch.from_numpy(wav), "text": text,
                "label": self.labels[idx], "gain_db": gain_db, "snr_db": snr_db,
                "worker": -1 if wi is None else wi.id}


# ============================================================================ collate and masks
# wav2vec 2.0 feature encoder: 7 conv layers, no padding. Each maps L -> floor((L - k) / s) + 1.
W2V_CONV_KERNELS = (10, 3, 3, 3, 3, 2, 2)
W2V_CONV_STRIDES = (5, 2, 2, 2, 2, 2, 2)


def w2v_frame_lengths(n_samples: torch.Tensor, kernels=W2V_CONV_KERNELS,
                      strides=W2V_CONV_STRIDES) -> torch.Tensor:
    """Number of wav2vec2 output frames for n_samples input samples (applied layer by layer).

    Closed form for the base config: receptive field 400 samples (25 ms), hop 320 (20 ms), so
    T = floor((L - 400) / 320) + 1 for L >= 400 (e.g. 30 s = 480000 samples -> 1499 frames).
    tests/test_collate.py checks both forms against the real model output.
    """
    n = n_samples.clone().long()
    for k, s in zip(kernels, strides):
        n = torch.div(n - k, s, rounding_mode="floor") + 1
    return n.clamp(min=0)


def lengths_to_pad_mask(lengths: torch.Tensor, max_len: int = None) -> torch.Tensor:
    """(B,) lengths -> (B, T) bool, True = PADDING. This is PyTorch's key_padding_mask convention
    (nn.MultiheadAttention / TransformerEncoderLayer); the HF attention_mask is the inverse."""
    max_len = int(lengths.max()) if max_len is None else max_len
    return torch.arange(max_len, device=lengths.device)[None, :] >= lengths[:, None]


class Collate:
    """Pads raw audio to the longest clip in the batch and tokenizes the transcripts.

    Returns, per batch of B:
      wav (B, S) zero-padded float, wav_lens (B,) true sample counts,
      frame_lens (B,) wav2vec2 frames per clip, audio_pad_mask (B, T_frames) True = pad,
      input_ids / text_attn (B, N) HF convention 1 = real token, text_pad_mask (B, N) True = pad,
      text_lens (B,) real tokens incl. [CLS]/[SEP], labels (B,), ids (list, for preds.csv order).
    A module-level class (not a lambda) so spawn-started workers on macOS can pickle it.
    """

    def __init__(self, tokenizer, max_tokens: int = 512):
        self.tok, self.max_tokens = tokenizer, max_tokens

    def __call__(self, batch):
        wav_lens = torch.tensor([b["wav"].shape[0] for b in batch], dtype=torch.long)
        wav = torch.zeros(len(batch), int(wav_lens.max()))
        for i, b in enumerate(batch):
            wav[i, : wav_lens[i]] = b["wav"]
        frame_lens = w2v_frame_lengths(wav_lens)
        enc = self.tok([b["text"] for b in batch], padding=True, truncation=True,
                       max_length=self.max_tokens, return_tensors="pt")
        text_attn = enc["attention_mask"]
        return {
            "ids": [b["id"] for b in batch],
            "idx": torch.tensor([b["idx"] for b in batch]),
            "wav": wav, "wav_lens": wav_lens,
            "frame_lens": frame_lens, "audio_pad_mask": lengths_to_pad_mask(frame_lens),
            "input_ids": enc["input_ids"], "text_attn": text_attn,
            "text_pad_mask": text_attn == 0, "text_lens": text_attn.sum(1),
            "labels": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
            "gain_db": torch.tensor([b["gain_db"] for b in batch]),
            "snr_db": torch.tensor([b["snr_db"] for b in batch]),
        }


# ============================================================================ model: encoders and streams
class LayerWeightedSum(nn.Module):
    """Spec: "Combine all of its hidden layers with a learnable softmax-weighted sum (one scalar per
    layer)." Logits start at 0, so the initial weights are uniform 1/L."""

    def __init__(self, n_layers: int):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))

    def weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # (L, B, T, H) -> (B, T, H)
        return torch.einsum("l,lbth->bth", self.weights(), hidden)


class FrozenEncoders(nn.Module):
    """Spec: "Pick a pretrained audio encoder: wav2vec 2.0) and freeze it." / "...BERT and freeze it."

    Frozen = requires_grad False + run under no_grad + held in eval() even when the parent model is
    put in train() (otherwise wav2vec2 would apply SpecAugment time masking and LayerDrop, and BERT
    dropout, during training).

    wav2vec2-base uses group norm over time in its conv encoder, so zero padding changes the
    features of real frames (measured: 61% relative change for a 10 s clip padded to 30 s, 92% with
    attention_mask). So each clip is encoded alone at its true length and the hidden states are
    padded afterwards (decision A, stage 4).
    """

    def __init__(self, w2v_name="facebook/wav2vec2-base", bert_name="bert-base-uncased"):
        super().__init__()
        from transformers import AutoModel, Wav2Vec2Model
        self.w2v = Wav2Vec2Model.from_pretrained(w2v_name)
        self.bert = AutoModel.from_pretrained(bert_name)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        self.n_audio_layers = self.w2v.config.num_hidden_layers + 1  # + CNN/projection output
        self.n_text_layers = self.bert.config.num_hidden_layers + 1  # + embedding output
        self.audio_dim, self.text_dim = self.w2v.config.hidden_size, self.bert.config.hidden_size

    def train(self, mode: bool = True):
        return super().train(False)  # always eval

    @torch.no_grad()
    def encode_audio(self, wav, wav_lens, frame_lens):
        """-> (L, B, T_max, H) hidden states, zero beyond each clip's frame_lens."""
        T = int(frame_lens.max())
        out = wav.new_zeros(self.n_audio_layers, wav.shape[0], T, self.audio_dim)
        for i in range(wav.shape[0]):
            hs = self.w2v(wav[i: i + 1, : wav_lens[i]], output_hidden_states=True).hidden_states
            h = torch.stack(hs, 0)[:, 0]  # (L, T_i, H)
            assert h.shape[1] == frame_lens[i], (h.shape, frame_lens[i])
            out[:, i, : h.shape[1]] = h
        return out

    @torch.no_grad()
    def encode_text(self, input_ids, text_attn):
        hs = self.bert(input_ids=input_ids, attention_mask=text_attn, output_hidden_states=True).hidden_states
        return torch.stack(hs, 0)  # (L, B, N, H)


class AttentionPool(nn.Module):
    """Masked attention pooling: one learned score per frame, softmax over real frames only."""

    def __init__(self, d: int):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x, pad_mask):  # x (B, T, d), pad_mask (B, T) True = pad
        s = self.score(x).squeeze(-1).masked_fill(pad_mask, float("-inf"))
        w = torch.softmax(s, dim=1)  # padded frames get weight exactly 0
        return torch.einsum("bt,btd->bd", w, x)


class AudioStream(nn.Module):
    """Spec: "Combine all of its hidden layers with a learnable softmax-weighted sum (one scalar per
    layer). Project to d, apply one Transformer encoder layer (4 heads) with a key padding mask,
    then masked attention pooling to get the audio vector a. Keep the frame sequence for step 3."
    """

    def __init__(self, n_layers, in_dim, d=256, n_heads=4, dropout=0.1):
        super().__init__()
        self.layer_sum = LayerWeightedSum(n_layers)
        self.proj = nn.Linear(in_dim, d)
        self.encoder = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout,
                                                  batch_first=True)
        self.pool = AttentionPool(d)

    def forward(self, hidden, pad_mask):  # hidden (L, B, T, H)
        x = self.proj(self.layer_sum(hidden))
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        x = x.masked_fill(pad_mask[..., None], 0.0)  # keep padded frames at exactly 0
        return self.pool(x, pad_mask), x  # a (B, d), frame sequence (B, T, d)


class TextStream(nn.Module):
    """Spec: "Combine its hidden layers with a learnable softmax-weighted sum. Project to d and run a
    bidirectional GRU on packed sequences, so padded tokens influence neither direction. Concatenate
    masked mean and max pooling, project to d, and call the result the text vector t. Keep the token
    sequence for step 3."  GRU hidden is d/2 per direction so the token sequence is d wide.
    """

    def __init__(self, n_layers, in_dim, d=256):
        super().__init__()
        assert d % 2 == 0
        self.layer_sum = LayerWeightedSum(n_layers)
        self.proj = nn.Linear(in_dim, d)
        self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * d, d)

    def forward(self, hidden, pad_mask, lengths):  # hidden (L, B, N, H)
        x = self.proj(self.layer_sum(hidden))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        y, _ = self.gru(packed)
        y, _ = pad_packed_sequence(y, batch_first=True, total_length=x.shape[1])  # pads are 0
        real = (~pad_mask)[..., None].float()
        mean = (y * real).sum(1) / real.sum(1).clamp(min=1.0)
        mx = y.masked_fill(pad_mask[..., None], float("-inf")).max(1).values
        return self.out(torch.cat([mean, mx], -1)), y  # t (B, d), token sequence (B, N, d)


class CrossModal(nn.Module):
    """Spec: "Text tokens attend to audio frames (queries from the text sequence, keys and values from
    the audio sequence, with a key padding mask for the audio). Add a residual connection and
    LayerNorm, then masked mean pooling to get the cross vector c." Pooling is over real tokens."""

    def __init__(self, d=256, n_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, tseq, aseq, text_pad_mask, audio_pad_mask, use_audio_mask=True):
        att, _ = self.attn(tseq, aseq, aseq, need_weights=False,
                           key_padding_mask=audio_pad_mask if use_audio_mask else None)
        h = self.norm(tseq + att)
        real = (~text_pad_mask)[..., None].float()
        return (h * real).sum(1) / real.sum(1).clamp(min=1.0)  # c (B, d)


class GatedFusion(nn.Module):
    """Spec: "Compute gate logits per source and per dimension from the concatenation of all three
    vectors, apply a softmax across the three sources (the weights sum to 1 for each dimension), and
    take the weighted sum." Gate logits: Linear(3d -> 3d) viewed as (B, 3 sources, d)."""

    def __init__(self, d=256):
        super().__init__()
        self.d = d
        self.gate = nn.Linear(3 * d, 3 * d)

    def forward(self, a, t, c):
        v = torch.stack([a, t, c], 1)  # (B, 3, d)
        g = torch.softmax(self.gate(torch.cat([a, t, c], -1)).view(-1, 3, self.d), dim=1)
        return (g * v).sum(1), g  # fused (B, d), gates (B, 3, d)


class Head(nn.Module):
    """Spec: "Pass the fused vector through an MLP that outputs one score. Keep predictions in the 1
    to 5 range and state how you do it."  score = 1 + 4 * sigmoid(z): smooth, gradient everywhere
    (a hard clamp has zero gradient outside the range, so a model stuck outside never recovers).
    Strictness: in float32, 1 + 4*sigmoid(z) rounds to exactly 1.0 for z < -18.0 and to exactly 5.0
    for z > 16.6 (measured in tests/test_fusion.py). So the sigmoid is squeezed into
    [EPS, 1 - EPS] with EPS = 1e-6: score in [1.000004, 4.999996] for every z including +-inf,
    while the gradient stays 4*(1-2*EPS)*sigmoid'(z), i.e. unchanged in practice."""

    EPS = 1e-6

    def __init__(self, d=256, hidden=128, dropout=0.1, init_score=None):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        if init_score is not None:  # start at the train-set mean: bias = logit((mean - 1) / 4)
            p = min(max((init_score - 1.0) / 4.0, 1e-3), 1 - 1e-3)
            nn.init.constant_(self.mlp[-1].bias, math.log(p / (1 - p)))

    @staticmethod
    def bound(z):
        return 1.0 + 4.0 * (Head.EPS + (1.0 - 2.0 * Head.EPS) * torch.sigmoid(z))

    def forward(self, x):
        z = self.mlp(x).squeeze(-1)
        return self.bound(z), z


class GrammarScorer(nn.Module):
    def __init__(self, d=256, w2v_name="facebook/wav2vec2-base", bert_name="bert-base-uncased",
                 init_score=None, dropout=0.1):
        super().__init__()
        self.enc = FrozenEncoders(w2v_name, bert_name)
        self.audio = AudioStream(self.enc.n_audio_layers, self.enc.audio_dim, d, dropout=dropout)
        self.text = TextStream(self.enc.n_text_layers, self.enc.text_dim, d)
        self.cross = CrossModal(d, dropout=dropout)
        self.fusion = GatedFusion(d)
        self.head = Head(d, dropout=dropout, init_score=init_score)

    def forward(self, b, use_audio_mask=True):
        ha = self.enc.encode_audio(b["wav"], b["wav_lens"], b["frame_lens"])
        ht = self.enc.encode_text(b["input_ids"], b["text_attn"])
        return self.forward_from_hidden(ha, ht, b, use_audio_mask)

    def forward_from_hidden(self, ha, ht, b, use_audio_mask=True):
        a, aseq = self.audio(ha, b["audio_pad_mask"])
        t, tseq = self.text(ht, b["text_pad_mask"], b["text_lens"])
        c = self.cross(tseq, aseq, b["text_pad_mask"], b["audio_pad_mask"], use_audio_mask)
        fused, gates = self.fusion(a, t, c)
        score, z = self.head(fused)
        return {"score": score, "z": z, "a": a, "t": t, "c": c, "gates": gates,
                "aseq": aseq, "tseq": tseq}


# ============================================================================ loss, optimizer, schedule
def compute_loss(pred, target, w_l1: float, w_mse: float):
    """Spec: "The training loss is a weighted sum of two loss function terms ... L1 loss on the score.
    MSE loss on the score." Returns (total, l1, mse): the three terms printed every epoch."""
    l1 = torch.nn.functional.l1_loss(pred, target)
    mse = torch.nn.functional.mse_loss(pred, target)
    return w_l1 * l1 + w_mse * mse, l1, mse


HEAD_GROUP_KEYS = ("layer_sum.layer_logits", "fusion.", "head.")


def param_groups(model: nn.Module, lr_seq: float, lr_head: float, weight_decay: float = 0.01):
    """Spec: "AdamW with weight decay 0.01, not applied to biases, LayerNorm parameters or the
    layer-weight scalars." / "Two rates: one for the sequence layers (projections, Transformer layer,
    GRU, cross-attention) ... and one for the layer-weight scalars, gate and MLP head" -> 4 groups.

    seq  = everything trainable that is not head: audio.proj, audio.encoder, audio.pool (attention
           pooling score, part of the sequence path), text.proj, text.gru, text.out (projection),
           cross.attn, cross.norm.
    head = both layer_logits, fusion.gate, head.mlp.
    no_decay = any *bias* (incl. GRU bias_ih/bias_hh, MHA in_proj_bias), every parameter of an
           nn.LayerNorm module (found by type, not by name), and the layer_logits scalars.
    Frozen encoder parameters are in no group.
    """
    ln_params = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    groups = {k: [] for k in ("seq/decay", "seq/no_decay", "head/decay", "head/no_decay")}
    names = {k: [] for k in groups}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        rate = "head" if any(k in n for k in HEAD_GROUP_KEYS) else "seq"
        no_decay = "bias" in n.split(".")[-1] or id(p) in ln_params or n.endswith("layer_logits")
        key = f"{rate}/{'no_decay' if no_decay else 'decay'}"
        groups[key].append(p)
        names[key].append(n)
    out = []
    for k, ps in groups.items():
        rate, dec = k.split("/")
        out.append({"params": ps, "names": names[k], "group": k,
                    "lr": lr_head if rate == "head" else lr_seq,
                    "weight_decay": weight_decay if dec == "decay" else 0.0})
    return out


def build_optimizer(model, lr_seq, lr_head, weight_decay=0.01):
    return torch.optim.AdamW(param_groups(model, lr_seq, lr_head, weight_decay))


def print_param_groups(opt):
    for g in opt.param_groups:
        print(f"  group {g['group']:<14} lr={g['lr']:.1e} weight_decay={g['weight_decay']:<5} "
              f"tensors={len(g['params']):>3} params={sum(p.numel() for p in g['params']):>9,}")


def build_scheduler(opt, total_steps: int, warmup_frac: float = 0.1):
    """Spec: "Linear warmup followed by cosine decay, stepped once per optimizer step."
    Multiplier for optimizer step s = 1..total (scheduler.step() after each opt.step()):
      warmup: s / W for s <= W  (W = max(1, round(warmup_frac * total)); first step uses lr/W, not 0)
      cosine: 0.5 * (1 + cos(pi * (s - W) / (total - W + 1))): decays towards 0, last step still > 0.
    LambdaLR evaluates the lambda at index i = s - 1 for the lr used by step s."""
    W = max(1, int(round(warmup_frac * total_steps)))

    def mult(i):
        s = i + 1
        if s <= W:
            return s / W
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - W) / (total_steps - W + 1))))
    return torch.optim.lr_scheduler.LambdaLR(opt, mult), W


def make_loader_generator(seed: int) -> torch.Generator:
    """Seeded generator for the DataLoader: fixes shuffle order and per-epoch worker base seeds."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def add_data_args(p: argparse.ArgumentParser):
    p.add_argument("--data_dir", default=os.path.join(HERE, "..", "SHL_assess", "dataset"))
    p.add_argument("--transcripts", default=os.path.join(HERE, "data", "transcripts.csv"))
    p.add_argument("--max_audio_sec", type=float, default=30.0)
    p.add_argument("--truncate_text", type=int, default=1, help="1: cut transcript by word share")
    p.add_argument("--znorm", type=int, default=0, help="1: per-clip z-norm (cancels the gain aug)")
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)


def add_model_args(p: argparse.ArgumentParser):
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--w2v", default="facebook/wav2vec2-base")
    p.add_argument("--bert", default="bert-base-uncased")
    p.add_argument("--dropout", type=float, default=0.1)


# ============================================================================ metrics
def regression_metrics(pred, true):
    """Spec: "Pearson correlation and RMSE, computed over the whole validation set from all
    predictions." Called once on the concatenated predictions, never averaged over batches."""
    pred, true = np.asarray(pred, np.float64), np.asarray(true, np.float64)
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    if pred.std() < 1e-12 or true.std() < 1e-12:
        pearson = float("nan")  # undefined for a constant predictor
    else:
        pearson = float(np.corrcoef(pred, true)[0, 1])
    return pearson, rmse


@torch.no_grad()
def predict(model, loader, w_l1=0.5, w_mse=0.5):
    """Returns ids, labels, preds in loader order (shuffle=False -> dataset order) and loss terms."""
    model.eval()
    ids, labels, preds = [], [], []
    for b in loader:
        out = model(b)
        ids += b["ids"]
        labels += b["labels"].tolist()
        preds += out["score"].tolist()
    y, p = torch.tensor(labels), torch.tensor(preds)
    terms = compute_loss(p, y, w_l1, w_mse) if torch.isfinite(y).all() else (torch.tensor(float("nan")),) * 3
    return ids, labels, preds, [float(t) for t in terms]


def trainable_state_dict(model):
    """Checkpoint only what is trained: the frozen encoders are reloaded from the hub (saves ~800 MB)."""
    return {k: v for k, v in model.state_dict().items() if not k.startswith("enc.")}


def load_trainable_state(model, state):
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.startswith("enc.")]
    assert not bad_missing and not unexpected, (bad_missing, unexpected)


def make_loaders(args, tokenizer):
    tr_df, va_df = make_split(os.path.join(args.data_dir, "csvs", "train.csv"), args.val_frac, args.seed)
    tx = load_transcripts(args.transcripts)
    adir = os.path.join(args.data_dir, "audios", "train")
    kw = dict(transcripts=tx, max_audio_sec=args.max_audio_sec, seed=args.seed,
              truncate_text=bool(args.truncate_text), znorm=bool(args.znorm))
    tr_ds = GrammarDataset(tr_df, adir, train=True, **kw)
    va_ds = GrammarDataset(va_df, adir, train=False, **kw)
    collate = Collate(tokenizer)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                       collate_fn=collate, generator=make_loader_generator(args.seed), persistent_workers=False)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                       collate_fn=collate, persistent_workers=False)
    return tr_df, va_df, tr_ds, tr_dl, va_dl


# ============================================================================ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    add_model_args(p)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--l1_weight", type=float, default=0.5)
    p.add_argument("--mse_weight", type=float, default=0.5)
    p.add_argument("--lr_seq", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_frac", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0, help="clip total grad norm; <=0 disables")
    p.add_argument("--max_train_batches", type=int, default=0, help="smoke test: stop each epoch early")
    p.add_argument("--out_dir", default=os.path.join(HERE, "checkpoints"))
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    seed_everything(args.seed)
    print("args:", json.dumps(vars(args)))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.bert)
    tr_df, va_df, tr_ds, tr_dl, va_dl = make_loaders(args, tok)
    pd.concat([tr_df.assign(split="train"), va_df.assign(split="val")]).to_csv(
        os.path.join(args.out_dir, "split.csv"), index=False)
    train_mean = float(tr_df["label"].mean())
    print(f"split: train={len(tr_df)} val={len(va_df)} | train mean={train_mean:.3f} "
          f"| val labels={va_df['label'].value_counts().sort_index().to_dict()}")

    model = GrammarScorer(args.d, args.w2v, args.bert, init_score=train_mean, dropout=args.dropout)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: frozen={n_frozen:,} trainable={n_train:,}")                       # spec print 1

    opt = build_optimizer(model, args.lr_seq, args.lr_head, args.weight_decay)
    print("optimizer param groups:")
    print_param_groups(opt)                                                                  # spec print 2
    steps_per_epoch = len(tr_dl) if not args.max_train_batches else min(len(tr_dl), args.max_train_batches)
    total_steps = steps_per_epoch * args.epochs
    sched, warm = build_scheduler(opt, total_steps, args.warmup_frac)
    print(f"schedule: {total_steps} optimizer steps ({steps_per_epoch}/epoch), warmup {warm}, cosine after")
    base_rmse = float(np.sqrt(np.mean((va_df["label"].to_numpy() - train_mean) ** 2)))
    print(f"baseline (predict train mean): val RMSE={base_rmse:.4f}, Pearson undefined")

    trainable = [p for p in model.parameters() if p.requires_grad]
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_ds.set_epoch(epoch)  # new augmentation draws each epoch (option B seeding)
        model.train()
        sums, n_seen, gnorms = np.zeros(3), 0, []
        for step, b in enumerate(tr_dl):
            if args.max_train_batches and step >= args.max_train_batches:
                break
            out = model(b)
            total, l1, mse = compute_loss(out["score"], b["labels"], args.l1_weight, args.mse_weight)
            opt.zero_grad(set_to_none=True)
            total.backward()
            gn = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip if args.grad_clip > 0 else float("inf"))
            lr_used = (opt.param_groups[0]["lr"], opt.param_groups[2]["lr"])  # lr this step uses
            opt.step()
            sched.step()  # once per optimizer step
            bs = len(b["ids"])
            sums += bs * np.array([total.item(), l1.item(), mse.item()])
            n_seen += bs
            gnorms.append(float(gn))
            print(f"  epoch {epoch} step {step + 1}/{steps_per_epoch} total={total.item():.4f} "
                  f"L1={l1.item():.4f} MSE={mse.item():.4f} grad_norm={float(gn):.3f} "
                  f"lr_seq={lr_used[0]:.2e} lr_head={lr_used[1]:.2e}", flush=True)
        tr_total, tr_l1, tr_mse = sums / max(1, n_seen)
        ids, y, pr, (va_total, va_l1, va_mse) = predict(model, va_dl, args.l1_weight, args.mse_weight)
        pear, rmse = regression_metrics(pr, y)
        print(f"epoch {epoch}/{args.epochs} | train L1={tr_l1:.4f} MSE={tr_mse:.4f} total={tr_total:.4f} "
              f"| grad_norm mean={np.mean(gnorms):.3f} max={np.max(gnorms):.3f} (pre-clip) "
              f"| val L1={va_l1:.4f} MSE={va_mse:.4f} | val Pearson={pear:.4f} RMSE={rmse:.4f} "
              f"| pred range [{min(pr):.2f}, {max(pr):.2f}] | {time.time() - t0:.0f}s", flush=True)  # spec print 3
        ckpt = {"model": trainable_state_dict(model), "args": vars(args), "epoch": epoch,
                "val_pearson": pear, "val_rmse": rmse, "train_mean": train_mean,
                "val_ids": list(va_df["filename"]), "optimizer": opt.state_dict(), "scheduler": sched.state_dict()}
        torch.save(ckpt, os.path.join(args.out_dir, "last.pt"))                               # spec: checkpoint
        if rmse < best:
            best = rmse
            torch.save(ckpt, os.path.join(args.out_dir, "best.pt"))
            print(f"  saved last.pt and best.pt (val RMSE {rmse:.4f})")
        else:
            print("  saved last.pt")
    for name, m in (("audio", model.audio), ("text", model.text)):
        w = m.layer_sum.weights().detach()
        print(f"{name} layer weights: " + " ".join(f"{x:.4f}" for x in w.tolist()))


if __name__ == "__main__":
    main()
