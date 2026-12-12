"""Stage 4 tests: wav2vec2 frame-length formula and collate masks.

Run: python tests/test_collate.py --data_dir <dataset>
"""
import argparse
import os
import sys

import torch
from transformers import AutoTokenizer, Wav2Vec2Model

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from train import (Collate, GrammarDataset, add_data_args, lengths_to_pad_mask,  # noqa: E402
                   load_transcripts, make_split, w2v_frame_lengths)

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        FAILS.append(name)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--w2v", default="facebook/wav2vec2-base")
    p.add_argument("--bert", default="bert-base-uncased")
    args = p.parse_args()
    torch.manual_seed(0)

    # ---- 1. formula vs the real model, including boundary lengths
    w2v = Wav2Vec2Model.from_pretrained(args.w2v).eval()
    cfg = w2v.config
    check("config conv kernels/strides match the constants",
          tuple(cfg.conv_kernel) == (10, 3, 3, 3, 3, 2, 2) and tuple(cfg.conv_stride) == (5, 2, 2, 2, 2, 2, 2),
          f"kernel={cfg.conv_kernel} stride={cfg.conv_stride}")
    lens = [400, 401, 719, 720, 721, 16000, 16001, 160007, int(23.78 * 16000), 480000]
    rows, ok_all = [], True
    for L in lens:
        x = torch.randn(1, L)
        real_conv = w2v.feature_extractor(x).shape[-1]
        real_full = w2v(x, output_hidden_states=True)
        real_last = real_full.last_hidden_state.shape[1]
        real_hid = {h.shape[1] for h in real_full.hidden_states}
        f = int(w2v_frame_lengths(torch.tensor([L]))[0])
        hf = int(w2v._get_feat_extract_output_lengths(torch.tensor([L]))[0])
        closed = (L - 400) // 320 + 1
        ok = f == real_conv == real_last == hf == closed and real_hid == {f}
        ok_all &= ok
        rows.append(f"     L={L:>6}  formula={f:>5}  closed={closed:>5}  HF={hf:>5}  conv_out={real_conv:>5}"
                    f"  last_hidden={real_last:>5}  all {len(real_full.hidden_states)} layers={sorted(real_hid)}")
    print("\n".join(rows))
    check("formula == closed form == HF helper == real conv output == every hidden layer length", ok_all)

    Ls = torch.arange(400, 200_001)
    check("closed form floor((L-400)/320)+1 equals layer-by-layer formula for every L in [400, 200000]",
          torch.equal(w2v_frame_lengths(Ls), (Ls - 400) // 320 + 1))

    # ---- 2. collate on a deliberately padded batch (real clips are ~all 30 s after truncation)
    tok = AutoTokenizer.from_pretrained(args.bert)
    tr, _ = make_split(os.path.join(args.data_dir, "csvs", "train.csv"), args.val_frac, args.seed)
    ds = GrammarDataset(tr.iloc[:3].reset_index(drop=True), os.path.join(args.data_dir, "audios", "train"),
                        load_transcripts(args.transcripts), args.max_audio_sec, train=False)
    items = [ds[i] for i in range(3)]
    crop = [10 * 16000, int(23.78 * 16000), 30 * 16000]  # 10 s, the shortest real clip, 30 s
    for it, c in zip(items, crop):
        it["wav"] = it["wav"][:c]
    items[0]["text"] = " ".join(items[0]["text"].split()[:5])  # short transcript -> text padding
    b = Collate(tok)(items)

    print(f"     wav {tuple(b['wav'].shape)} wav_lens={b['wav_lens'].tolist()} frame_lens={b['frame_lens'].tolist()}")
    print(f"     input_ids {tuple(b['input_ids'].shape)} text_lens={b['text_lens'].tolist()}")
    check("wav_lens are the true sample counts", b["wav_lens"].tolist() == crop)
    check("padding region of wav is exactly zero",
          all(float(b["wav"][i, n:].abs().sum()) == 0 for i, n in enumerate(crop)))
    check("real region of wav is untouched",
          all(torch.equal(b["wav"][i, :n], items[i]["wav"]) for i, n in enumerate(crop)))
    check("frame_lens [499, 1188, 1499]", b["frame_lens"].tolist() == [499, 1188, 1499], f"{b['frame_lens'].tolist()}")
    m = b["audio_pad_mask"]
    check("audio_pad_mask shape (B, max frames)", tuple(m.shape) == (3, 1499), f"{tuple(m.shape)}")
    check("audio_pad_mask: False on real frames, True on padding (key_padding_mask convention)",
          all((~m[i, :n]).all() and m[i, n:].all() for i, n in enumerate(b["frame_lens"].tolist())))
    check("real-frame count per row == frame_lens", ((~m).sum(1) == b["frame_lens"]).all().item())
    # padded batch through the real model: the model's own output length equals the mask width
    out_T = w2v(b["wav"]).last_hidden_state.shape[1]
    check("model output length on the padded batch == mask width", out_T == m.shape[1], f"T={out_T}")

    tm = b["text_pad_mask"]
    check("text_pad_mask is the inverse of HF attention_mask", torch.equal(tm, b["text_attn"] == 0))
    check("text padding positions hold the [PAD] id",
          (b["input_ids"][tm] == tok.pad_token_id).all().item())
    check("every row starts with [CLS] and its last real token is [SEP]",
          all(b["input_ids"][i, 0] == tok.cls_token_id and b["input_ids"][i, n - 1] == tok.sep_token_id
              for i, n in enumerate(b["text_lens"].tolist())))
    check("row 0 (5 words) is padded", tm[0].any().item(), f"text_lens={b['text_lens'].tolist()}")
    check("lengths_to_pad_mask edge case: full-length row has no padding",
          not lengths_to_pad_mask(torch.tensor([3, 5]))[1].any())

    print(f"\n{len(FAILS)} failed" + (f": {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
