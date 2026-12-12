# Spoken grammar scoring (SHL assignment)

PyTorch pipeline that scores the grammar of spoken English (1 to 5) from an audio clip and its
transcript: frozen wav2vec 2.0 + frozen BERT, trainable sequence layers, text-to-audio
cross-attention, three-way gated fusion, MLP head. Runs on CPU (built and run on a MacBook Air).

## Quick start

```bash
pip install -r requirements.txt
# unzip the provided dataset so that <dataset>/csvs/train.csv and <dataset>/audios/train/*.wav exist
python inspect_data.py --data_dir <dataset>                          # what the data really looks like
python train.py --data_dir <dataset> --epochs 5 --num_workers 2      # prints counts, 4 groups, per-epoch metrics; saves checkpoints/
python test.py  --ckpt checkpoints/best.pt --split val --out results/preds.csv
python tests/test_data.py --data_dir <dataset>                       # each tests/*.py prints PASS/FAIL per check
```

`data/transcripts.csv` is included (see "Transcripts" below), so `transcribe.py` does not need to be rerun.

## Files

| file | purpose |
|---|---|
| `train.py` | everything needed for training in one file: split, Dataset + augmentation, collate + masks, model, loss, optimizer groups, schedule, metrics, loop, checkpoint |
| `test.py` | loads the checkpoint, prints Pearson / RMSE, writes `preds.csv` (filename, true score, predicted score) in original file order |
| `audio_io.py` | decodes WAV or MP4/AAC, downmixes to mono, resamples to 16 kHz, truncates |
| `inspect_data.py` | columns, label distribution, missing files, codecs, sample rates, durations, noise floor |
| `transcribe.py` | Whisper base.en ASR that produced `data/transcripts.csv` (the dataset has no transcripts) |
| `tests/` | verification scripts, one per stage (see "What I verified") |
| `results/` | real outputs: every test run (failed ones kept), training log, `preds.csv` |
| `checkpoints/` | `best.pt` (trainable weights + args + split), `split.csv` |

## What the data actually looks like (`inspect_data.py`)

| the brief says | the data shows |
|---|---|
| mono 16 kHz .wav | 21/68 train ".wav" files are MP4/AAC; sample rates 8 / 16 / 22.05 / 44.1 / 48 kHz; 6 stereo. `audio_io.py` decodes all of them with PyAV |
| integer score 1 to 5 | 22/68 labels are half points; 1.0 and 1.5 occur once each; skewed to 2.0 to 3.0 (mean 2.85) |
| "an audio clip and its transcript" | no transcripts in the zip (only `csvs/` and `audios/`) |
| up to 60 s | 24 to 61.02 s; 33 clips slightly over 60 s |
| ~100 samples | 68 labelled train + 32 **unlabelled** test |
| (not stated) | noise-floor SNR proxy: median 37 dB, 10% of train clips below 24 dB, minimum 13.3 dB, i.e. some clips are already noisier than the 15 dB floor of the required augmentation |

## Spec ambiguities and how I resolved them

1. **Transcripts.** None are provided. `data/transcripts.csv` was produced by Whisper base.en (`transcribe.py`,
   greedy decoding). Whisper tends to "clean up" disfluent speech, which can hide exactly the grammar errors
   being scored; this is a known limitation of the text stream.
2. **Audio truncated to 30 s, transcript covers the whole clip.** `--truncate_text 1` (default) keeps
   `ceil(n_words * max_audio_sec / duration)` words. It assumes a constant speaking rate, which hesitant
   (low-score) speakers violate; cross-attention tolerates imperfect alignment.
3. **Labels are half points** -> continuous regression target.
4. **`test.csv` has no labels** -> metrics come from a held-out split of `train.csv`; `test.py --split test`
   writes predictions with an empty true-score column.
5. **"the three loss terms"** -> L1, MSE and the weighted total, printed every step and per epoch.
6. **Which LR group attention pooling and the post-pooling projection belong to** -> sequence group
   (they are on the sequence path); head group = layer scalars, gate, MLP head.
7. **"then execute any pre-processing (if any)" after augmentation** -> no pre-processing. Per-clip
   z-normalisation would divide the random gain back out (measured: max |znorm(g*x) - znorm(x)| = 2.9e-6),
   making the required gain augmentation a no-op. Denoising was considered and rejected for the same
   reason (spectral gating removes exactly the stationary Gaussian noise the augmentation adds).

## Model (maps one-to-one to the brief)

1. **Audio:** frozen `facebook/wav2vec2-base`, softmax-weighted sum of all 13 hidden states -> Linear(768, 256)
   -> 1 `TransformerEncoderLayer` (4 heads, `src_key_padding_mask`) -> masked attention pooling = **a**.
   wav2vec2-base uses group norm over time, so zero padding changes real-frame features (measured 61%,
   92% with `attention_mask`); the frozen encoder therefore runs on each clip at its true length and the
   hidden states are padded afterwards. Frame lengths: `T = floor((L - 400) / 320) + 1`.
2. **Text:** frozen `bert-base-uncased`, softmax-weighted sum of 13 hidden states -> Linear(768, 256) ->
   BiGRU (128 per direction) on `pack_padded_sequence` -> [masked mean ; masked max] -> Linear = **t**.
3. **Cross-modal:** `MultiheadAttention(query=text tokens, key=value=audio frames, key_padding_mask=audio pads)`,
   residual + LayerNorm, masked mean over real tokens = **c**.
4. **Fusion:** `g = softmax(Linear([a; t; c]).view(B, 3, d), dim=1)`, `fused = sum_k g_k * v_k`.
5. **Head:** MLP(256 -> 128 -> 1) -> `score = 1 + 4 * (eps + (1 - 2 eps) * sigmoid(z))`, eps = 1e-6. Smooth,
   gradient everywhere (a hard clamp has zero gradient outside the range); the eps squeeze keeps scores
   strictly inside (1, 5) in float32, where plain sigmoid rounds to exactly 1 or 5 for z < -18 or z > 16.6.
   Output bias starts at logit((train mean - 1) / 4).
6. Frozen encoders: `requires_grad=False`, run under `no_grad`, and forced back to `eval()` whenever the model
   is put in `train()` (otherwise wav2vec2 SpecAugment / LayerDrop and BERT dropout would be active).

Parameters: frozen 203,853,952; trainable 2,236,188.

## Design decisions

| stage | options considered | chosen | why |
|---|---|---|---|
| split | 80/20 stratified on raw labels / on 4 bins / k-fold | 80/20 (54/14), 4 label bins, seed 42, plus rare-label rules | raw labels can't be stratified (singletons). A first split put both 1.0 and 1.5 in val; rule: 1.0 -> train, 1.5 -> val, labels with <= 3 clips send exactly 1 to val, every other label >= 1 in val |
| max_audio_sec | 60 / 30 | 30 (CLI arg) | 2-3x faster on CPU; removes a duration shortcut (r(duration, label) = 0.29) |
| batch size | 4 / 8 | 4 | 14 optimizer steps / epoch so warmup + cosine is meaningful |
| denoising | none / spectral gating / denoise ASR input only | none | fights the required augmentation; no re-transcription in a 90-minute window |
| worker seeding | A: `worker_init_fn` / B: per-sample RNG keyed on (seed, epoch, index) | B | draws independent of worker assignment: non-repeating by construction, identical run for any `--num_workers` |
| padding in wav2vec2 | A: per-clip encode / B: batched zero padding / C: wav2vec2-large-lv60 | A | exact padding invariance (B changes features 61-92%); C is ~3x slower |
| d, checkpoints | | 256, wav2vec2-base, bert-base-uncased | CPU budget |
| bounding | clamp / sigmoid / tanh / ordinal classes | eps-squeezed sigmoid | see Model 5 |
| loss | | `--l1_weight 0.5 --mse_weight 0.5` | MSE matches the RMSE metric; L1 keeps gradients when \|e\| < 1 and limits the pull of extreme labels |
| LRs | 1e-5 / 1e-4 seq; 1e-3 / 3e-3 / 1e-2 head | `--lr_seq 1e-4 --lr_head 1e-3`, 10% warmup + cosine per optimizer step | sequence layers are freshly initialised and see only ~70 steps; Adam moves a weight ~lr per step, so 1e-5 changes them ~1% |
| grad clipping (not in spec) | | 1.0, `--grad_clip 0` disables | pre-clip norms are 1 to 9; printed before clipping |

## What I verified

Every row is a check that can fail; the output files are the real runs. Failed runs are kept.

| # | claim | evidence | result |
|---|---|---|---|
| 1 | all 100 listed files exist and decode; real formats/rates/durations | `inspect_data.py` | 0 missing, 0 unreadable |
| 2 | split is 54/14, disjoint, deterministic, rare-label rules hold | `results/stage3_test_data.txt`, `tests/test_data.py` | PASS |
| 3 | measured SNR of added noise in [15, 30] dB and equal to the drawn SNR | stage 3 | 15.29 to 29.29 dB over 36 draws, max error 0.019 dB; noise kurtosis 3.01 |
| 4 | gain within +-6 dB | stage 3 | -5.86 to 5.58 dB |
| 5 | augmentation off for validation | stage 3 | val items bit-identical to raw decoded audio, any epoch |
| 6 | the 2 workers do not repeat draws | stage 3 | both workers used, 12/12 unique draws, worker draw sets disjoint |
| 7 | same seed -> same batches; other seed differs; 0 workers == 2 workers; new draws each epoch | stage 3 | PASS |
| 8 | frame-length formula == real wav2vec2 output | `results/stage4_test_collate.txt` | equal at 10 lengths incl. 400/719/720/16000/16001, all 13 layers, HF helper; closed form == layer-by-layer for every L in [400, 200000] |
| 9 | masks correct on a deliberately padded batch (10 s / 23.8 s / 30 s) | stage 4 | frame_lens [499, 1188, 1499], padding exactly 0 |
| 10 | frozen encoders get no grads; every trainable param does | `results/stage5_test_streams_after_fix.txt` | PASS (203.9M frozen params, .grad None) |
| 11 | layer weights sum to 1 | stage 5 | 13 + 13 scalars, sum 1 +- 1.2e-7 after updates |
| 12 | a clip alone == same clip in a padded batch (a, t, sequences) | stage 5 | max relative diff 8.6e-7; **controls**: batched wav2vec2 changes a by 52%, GRU without packing changes tokens by 0.32 |
| 13 | fusion gates sum to 1 per dimension | `results/stage6_test_fusion.txt` | max error 1.2e-7 over 768 (sample, dim) pairs, also with x100 inputs |
| 14 | audio padding does not change c | stage 6 | 700 masked garbage frames: rel diff 1.6e-7; **controls**: same garbage without mask 101%, zero padding without mask 57% |
| 15 | c and score: alone == in padded batch | stage 6 | c 2e-7, score identical; without the mask c changes 40% |
| 16 | predictions strictly inside (1, 5) | stage 6 | plain sigmoid FAILED (12/19 extreme z hit exactly 1 or 5); fixed with eps squeeze -> [1.0000041, 4.9999962] for all z incl. +-inf |
| 17 | 4 groups; no decay on biases, LayerNorm (by module type), layer scalars | `results/stage7_test_optim.txt` | 20 biases, 6 LayerNorm params, 2 scalar vectors in no-decay; frozen params in no group |
| 18 | warmup + cosine stepped per optimizer step | stage 7 | 70 steps: 1.4e-5 -> 1e-4 at step 7 -> 6e-8 at step 70 |
| 19 | test.py reproduces the training-time metrics from the checkpoint | `results/smoke_test.txt` | identical Pearson / RMSE |

### Failures found along the way (and what they taught)

- **Split put both 1.0 and 1.5 in val** (stage 3 output) -> train had nothing below 2.0 -> rare-label rules.
- **Padding invariance failed (6.8e-3 abs)** (`results/stage5_test_streams.txt`). Diagnosed before changing code:
  every component matched on fresh weights; the test ran after 3 large SGD steps that had made a and t almost
  constant, which would let *any* invariance test pass. Fix: run on fresh weights, relative tolerance, and
  negative controls that prove the test can fail.
- **Strict (1, 5) bound failed in float32** (`results/stage6_test_fusion_FAILED_strict.txt`) -> eps squeeze.
- **LayerNorm no-decay check failed** (`results/stage7_test_optim_FAILED_testbug.txt`): a test bug (it also
  listed the frozen encoders' LayerNorms, which are in no group). Fixed the test, not the code.
- **Printed lr was the next step's lr** (smoke run, last step showed 0) -> now printed before `opt.step()`.

### Challenges checked with numbers

- "lr_head = 1e-3 moves the layer scalars out of uniform quickly" -> **false** for Adam over 70 steps: the
  favoured layer reaches 0.0822 vs uniform 0.0769 (3e-3: 0.094, 1e-2: 0.151). The smoke run (`results/smoke_train.txt`)
  confirms the learned weights stay within 0.0767 to 0.0771. The uniform mix is reported as such.
- "The spec supplies transcripts" -> false; the zip has none, `data/transcripts.csv` is Whisper output.
- Weight decay 0.01 with AdamW shrinks weights by lr * 0.01 per step: < 0.07% over the run. Required by the
  spec, but not a meaningful regulariser at this run length.

## Results

Run stopped early because of the 90-minute limit (`results/train_log.txt`, real output):

| | val Pearson | val RMSE |
|---|---|---|
| predict the train mean (2.796) | undefined | 0.9816 |
| model, epoch 1 | 0.1726 | 0.9510 |
| model, epoch 2 | 0.2279 | 1.0654 |

`best.pt` = epoch 1 (lowest val RMSE). `test.py` reloads it and reproduces the stored metrics exactly
(`results/test_val_output.txt`: Pearson 0.1726, RMSE 0.9510). The model beats the mean baseline on RMSE
after one epoch, by a small margin that 14 clips cannot establish as real; Pearson rose in epoch 2 while
RMSE got worse, consistent with predictions spreading out before they are calibrated.

`results/preds.csv`: `test.py --ckpt checkpoints/best.pt --split val` (filename, true score, predicted score,
original `train.csv` order).

## Limitations

- **14 validation clips**: one clip can move Pearson by about 0.1, so these numbers are noisy. `best.pt` is
  selected on the same val set, so its score is optimistic. K-fold CV would be the next step.
- By construction val holds one clip of each rare high score, so its mean (3.07) is above train's (2.80),
  which inflates RMSE for a model that regresses to the mean.
- Few epochs: predictions are still compressed around the mean (range 2.55 to 3.16 after epoch 1).
- Whisper transcripts may normalise grammar errors; truncation of transcripts by word share is approximate.
- Per-clip wav2vec2 encoding: 157 to 199 s per epoch on a MacBook Air CPU at 30 s clips.

## Literature and repos checked

- Baevski et al. 2020, wav2vec 2.0; Devlin et al. 2019, BERT; Yang et al. 2021, SUPERB (softmax-weighted layer sum)
- Cross-attention speaking assessment, Interspeech 2025: https://arxiv.org/pdf/2506.16285
- wav2vec2 vs text-based graders for spoken assessment: https://www.arxiv.org/pdf/2211.08849
- SHL grammar-scoring community entries (Whisper + text features + regression; none use this architecture):
  https://github.com/sm6746/SHL, https://huggingface.co/Satyam0077/spoken-grammar-scoring-engine
- Denoising in front of modern speech models often hurts: https://arxiv.org/pdf/2512.17562;
  noisereduce: https://arxiv.org/html/2412.17851v1

## AI tool usage

Built with Claude (Claude Code), working stage by stage: Claude proposed options, I chose, Claude implemented
and wrote a test for each claim, and every result above comes from running those tests and pasting the real
output back. Session: https://claude.ai/code/project/chan_01Lw9NEpz8NeN8bfkHXbbVNp?thread=cmsg_01Lw9NEpz8NeN8bfkHXbbVNp9dUi7LNQb1GrH4Q2SnWsFm
