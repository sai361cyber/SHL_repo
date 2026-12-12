"""Stage 5 tests: frozen encoders, layer weights, padding invariance of the audio and text streams.

Run: python tests/test_streams.py --data_dir <dataset>
"""
import argparse
import os
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from train import (AudioStream, Collate, FrozenEncoders, GrammarDataset, TextStream,  # noqa: E402
                   add_data_args, load_transcripts, make_split)

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        FAILS.append(name)


def streams_forward(enc, audio, text, b):
    ha = enc.encode_audio(b["wav"], b["wav_lens"], b["frame_lens"])
    ht = enc.encode_text(b["input_ids"], b["text_attn"])
    a, aseq = audio(ha, b["audio_pad_mask"])
    t, tseq = text(ht, b["text_pad_mask"], b["text_lens"])
    return a, aseq, t, tseq


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--d", type=int, default=256)
    args = p.parse_args()
    torch.manual_seed(0)

    enc = FrozenEncoders()
    audio = AudioStream(enc.n_audio_layers, enc.audio_dim, args.d)
    text = TextStream(enc.n_text_layers, enc.text_dim, args.d)
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    collate = Collate(tok)

    tr, _ = make_split(os.path.join(args.data_dir, "csvs", "train.csv"), args.val_frac, args.seed)
    ds = GrammarDataset(tr.iloc[:3].reset_index(drop=True), os.path.join(args.data_dir, "audios", "train"),
                        load_transcripts(args.transcripts), args.max_audio_sec, train=False)
    items = [ds[i] for i in range(3)]
    # deliberately unequal lengths (real clips are ~all 30 s): 3 s, 6 s, 10 s audio; 4, 20, all words
    for it, sec, nw in zip(items, (3, 6, 10), (4, 20, None)):
        it["wav"] = it["wav"][: sec * 16000]
        if nw:
            it["text"] = " ".join(it["text"].split()[:nw])
    b = collate(items)
    print(f"     frame_lens={b['frame_lens'].tolist()} text_lens={b['text_lens'].tolist()}")

    import copy
    init_state = (copy.deepcopy(audio.state_dict()), copy.deepcopy(text.state_dict()))

    # ---- 1. frozen encoders get no gradients; every trainable stream parameter does
    audio.train(); text.train(); enc.train()
    check("encoders stay in eval() after .train()", not enc.training and not enc.w2v.training
          and not enc.bert.training)
    a, aseq, t, tseq = streams_forward(enc, audio, text, b)
    (a.pow(2).sum() + t.pow(2).sum() + aseq.pow(2).mean() + tseq.pow(2).mean()).backward()
    enc_params = list(enc.parameters())
    check("all encoder params have requires_grad=False", all(not q.requires_grad for q in enc_params),
          f"{len(enc_params)} tensors, {sum(q.numel() for q in enc_params):,} params")
    check("all encoder params have .grad None after backward", all(q.grad is None for q in enc_params))
    tp = [(n, q) for m in (audio, text) for n, q in m.named_parameters()]
    no_grad = [n for n, q in tp if q.grad is None or q.grad.abs().sum() == 0]
    check("every trainable stream param got a nonzero grad", not no_grad, f"missing={no_grad}")
    print(f"     frozen={sum(q.numel() for q in enc_params):,} "
          f"trainable(streams)={sum(q.numel() for _, q in tp):,}")

    # ---- 2. layer weights: one scalar per layer, sum to 1, still after updates
    opt = torch.optim.SGD([q for _, q in tp], lr=0.5)  # big enough that the logits visibly move
    for _ in range(3):
        opt.zero_grad()
        a, aseq, t, tseq = streams_forward(enc, audio, text, b)
        (a.sum() - t.sum()).backward()
        opt.step()
    for name, m in (("audio", audio), ("text", text)):
        w = m.layer_sum.weights()
        check(f"{name} layer weights: {len(w)} scalars, sum to 1, non-negative, moved from uniform",
              abs(w.sum().item() - 1) < 1e-6 and (w >= 0).all().item() and w.std().item() > 1e-4,
              f"sum={w.sum().item():.8f} min={w.min().item():.4f} max={w.max().item():.4f}")
    check("13 audio layers (CNN out + 12 transformer) and 13 text layers (emb + 12)",
          enc.n_audio_layers == 13 and enc.n_text_layers == 13)

    # ---- 3. a clip alone gives the same output as the same clip inside the padded batch
    # Uses the freshly initialised streams: the 3 big SGD steps above push the LayerNorm biases so far
    # that a and t become nearly constant, which would make any invariance test pass trivially
    # (found when the wav2vec2 control below stopped detecting a 78% change in hidden states).
    audio.load_state_dict(init_state[0]); text.load_state_dict(init_state[1])
    audio.eval(); text.eval()
    with torch.no_grad():
        A, ASEQ, Tv, TSEQ = streams_forward(enc, audio, text, b)
        errs, rels = [], []
        for i in range(3):
            bi = collate([items[i]])
            a1, aseq1, t1, tseq1 = streams_forward(enc, audio, text, bi)
            fl, tl = int(b["frame_lens"][i]), int(b["text_lens"][i])
            pairs = [(a1[0], A[i]), (t1[0], Tv[i]), (aseq1[0, :fl], ASEQ[i, :fl]), (tseq1[0, :tl], TSEQ[i, :tl])]
            errs.append(max((x - y).abs().max().item() for x, y in pairs))
            # relative to the output's scale: float32 rounding differs between a batch of 1 and 3
            # (BERT matmuls of different shapes), and grows with the weights' magnitude
            rels.append(max(((x - y).abs().max() / y.abs().max()).item() for x, y in pairs))
        print(f"     max |diff| per clip={[f'{e:.1e}' for e in errs]}  relative={[f'{r:.1e}' for r in rels]}")
        check("alone == in padded batch for a, t, frame and token sequences (rel. tol 1e-4)",
              max(rels) < 1e-4, f"max relative diff={max(rels):.1e}")
        check("padded positions of the sequences are exactly 0",
              all(ASEQ[i, int(b['frame_lens'][i]):].abs().sum() == 0 and
                  TSEQ[i, int(b['text_lens'][i]):].abs().sum() == 0 for i in range(3)))
        check("no NaN/inf in a, t", torch.isfinite(A).all().item() and torch.isfinite(Tv).all().item())

        # negative controls: the test must be able to fail
        ha_batched = torch.stack(enc.w2v(b["wav"], output_hidden_states=True).hidden_states, 0)
        a_bad, _ = audio(ha_batched, b["audio_pad_mask"])
        a1, _, _, _ = streams_forward(enc, audio, text, collate([items[0]]))
        e_bad = ((a_bad[0] - a1[0]).abs().max() / a1[0].abs().max()).item()
        h1 = enc.encode_audio(*[collate([items[0]])[k] for k in ("wav", "wav_lens", "frame_lens")])
        fl0 = int(b["frame_lens"][0])
        h_rel = ((ha_batched[:, 0, :fl0] - h1[:, 0]).norm() / h1[:, 0].norm()).item()
        check("(control) batched zero-padded wav2vec2 DOES change the 3 s clip", e_bad > 1e-4 and h_rel > 0.05,
              f"hidden states rel. change={h_rel:.2f}, a rel. diff={e_bad:.1e} (vs ~1e-5 with option A)")
        ht = enc.encode_text(b["input_ids"], b["text_attn"])
        x = text.proj(text.layer_sum(ht))
        y_unpacked, _ = text.gru(x)  # no packing: backward direction starts on [PAD] tokens
        tl0 = int(b["text_lens"][0])
        e_gru = (y_unpacked[0, :tl0] - TSEQ[0, :tl0]).abs().max().item()
        check("(control) GRU without packing DOES change the short transcript's tokens", e_gru > 1e-3,
              f"max |diff|={e_gru:.3f}")

    print(f"\n{len(FAILS)} failed" + (f": {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
