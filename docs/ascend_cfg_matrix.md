# FlashVLA (N, C) configuration matrix on Ascend NPU

Six (buffer slots N, chunk size C) settings of FlashVLA, each fine-tuned from the same
π0.5 LIBERO checkpoint and evaluated on the 2000-episode LIBERO suite. Trained
2026-11-25 to 11-27 and evaluated 11-26 to 11-28 on 8x Ascend 910B3.

**Result:** N=3, C=10 matches the success rate of the current default (N=4, C=10) while
finishing tasks in fewer steps. N=5 and chunks shorter than 10 are worse. See
[Reading](#reading).

## Why the cells were trained

Earlier (N, C) comparisons on this port changed N and C only at inference time, on a
checkpoint that had been trained with N=4 and C=10, so the model was running outside
its training configuration. To measure the effect of (N, C) itself, every cell here is
trained from the same initial weights, with the same data, step budget and global batch.

## Setup

- Initial weights: `pi05_libero_finetuned_v044`, the official pi0.5 to LIBERO
  fine-tune (action chunk 50, 50 denoising steps). It carries no prior for a particular
  (N, C).
- Data: `HuggingfaceVLA/libero` (1693 episodes), bf16, seed 1000.
- Budget: 10k steps. Learning rate 5e-5 after 200 warm-up steps, cosine decay to 2.5e-6.
- Global batch 224 in every cell: A0, A1 and A3 ran on 7 chips with batch 8 per chip;
  A2, A4 and A5 ran on 8 chips with batch 7 per chip (the `_8c` configs). Gradient
  accumulation is 4 in all cells. Training took 7.8 to 8.3 hours per cell.
- Evaluation decoding: `n_action_steps` is 10 for C >= 10 and 5 for C < 10, because it
  cannot exceed the chunk size. No async overlap. Episodes are paired with the
  full-set run of prod50k: the same initial states (index 1+2i), a per-episode RNG reset
  and seed 1000.
- Step budget check: A0 at 10k steps scored 98.75% on a 400-episode panel against
  98.25% for prod50k, the N=4/C=10 model trained for 50k steps (McNemar p = 0.77). The
  5k checkpoint of A0 scored 96.75%. All cells therefore use 10k steps.

## Cells

| cell | N | C | horizon N*C | suffix tokens N^2*C | eval `n_action_steps` |
|---|---|---|---|---|---|
| A0 | 4 | 10 | 40 | 160 | 10 |
| A1 | 3 | 10 | 30 | 90 | 10 |
| A2 | 5 | 10 | 50 | 250 | 10 |
| A3 | 2 | 20 | 40 | 80 | 10 |
| A4 | 5 | 8 | 40 | 200 | 5 |
| A5 | 8 | 5 | 40 | 320 | 5 |

The plan document calls A0 `A0'` and names the cells `n<N>c<C>`.

## Results: 2000 episodes (50 per task, 40 tasks)

| cell | success | vs prod50k [95% CI] | p | mean steps | vs prod50k [95% CI] | policy calls per episode |
|---|---|---|---|---|---|---|
| prod50k | 97.85% | | | 174.9 | | 17.5 |
| A0 (4,10) | 98.10% | +0.25 pp [-0.80, +1.25] | 0.64 | 177.1 | +2.2 [-0.5, +4.8] | 17.7 |
| A1 (3,10) | 97.95% | +0.10 pp [-1.00, +1.15] | 0.91 | 167.1 | -7.8 [-10.0, -5.4] | 16.7 |
| A2 (5,10) | 96.80% | -1.05 pp [-2.60, +0.30] | 0.042 | 188.2 | +13.3 [+10.9, +15.8] | 18.8 |
| A3 (2,20) | 97.10% | -0.75 pp [-2.05, +0.50] | 0.15 | 158.6 | -16.3 [-18.9, -13.6] | 15.9 |
| A4 (5,8) | 96.40% | -1.45 pp [-3.00, -0.05] | 0.008 | 166.6 | -8.3 [-11.3, -5.1] | 33.3 |
| A5 (8,5) | 97.50% | -0.35 pp [-1.80, +0.95] | 0.53 | 183.6 | +8.7 [+6.1, +11.3] | 36.7 |

- Differences are paired by episode. Confidence intervals come from a bootstrap over
  the 40 tasks (10,000 resamples). p is the exact two-sided McNemar test.
- Mean steps includes failed episodes, which run to the step limit. Compare steps only
  between cells with similar success rates.
- Policy calls per episode is the mean steps divided by `n_action_steps`. A4 and A5
  execute 5 actions per call instead of 10, so they need about twice as many calls for
  a similar number of steps.

A1 against each other cell:

| comparison | success difference [95% CI] | p | steps difference [95% CI] |
|---|---|---|---|
| A1 vs A0 | -0.15 pp [-0.80, +0.45] | 0.78 | -10.0 [-11.2, -8.7] |
| A1 vs A2 | +1.15 pp [+0.10, +2.35] | 0.0067 | -21.1 [-22.3, -19.9] |
| A1 vs A3 | +0.85 pp [+0.00, +1.75] | 0.043 | +8.5 [+6.3, +10.6] |
| A1 vs A4 | +1.55 pp [+0.30, +3.05] | 0.0012 | +0.4 [-2.3, +3.0] |
| A1 vs A5 | +0.45 pp [-0.50, +1.50] | 0.35 | -16.5 [-18.2, -14.9] |

## Reading

- **A1 (N=3, C=10) is the recommended default.** Its success rate is statistically
  indistinguishable from A0 and from prod50k, and it uses fewer steps: 10.0 fewer than
  A0 and 7.8 fewer than prod50k, which is about 5% fewer policy calls per episode.
- **A0 (N=4, C=10) is the accuracy reference.** It has the highest success rate, 98.10%,
  but the difference from A1 is not significant.
- **A3 (N=2, C=20) is the low-latency option.** It needs the fewest steps (158.6) and
  policy calls (15.9) per episode, at a success rate 0.85 pp below A1 (p = 0.043).
- **N=5 and chunks shorter than 10 are not recommended.**
  - A2 has a lower success rate than A1 and needs 21 more steps per episode.
  - A4 has the lowest success rate, 1.45 pp below prod50k (p = 0.008), and twice as many
    policy calls.
  - A5 is not distinguishable from prod50k in success rate (p = 0.53), but needs 8.7 more
    steps and twice as many policy calls.

## The 400-episode screen does not rank the cells reliably

| cell | 400 episodes (10 per task) | 2000 episodes (50 per task) |
|---|---|---|
| A0 | 98.75% | 98.10% |
| A1 | 99.25% | 97.95% |
| A2 | 98.00% | 96.80% |
| A3 | 97.00% | 97.10% |
| A4 | 97.00% | 96.40% |
| A5 | 98.00% | 97.50% |

On 400 episodes A2 and A5 were within 0.25 pp of prod50k (98.25%); on 2000 episodes A2
is 1.05 pp lower. Differences of about 1 pp need the full set.

## Limits

- One training seed per cell.
- 10k training steps only. The step budget check covers A0; A1 was not trained longer.
- LIBERO only. The matrix was not evaluated on LIBERO-Pro.
- No per-cell latency measurement. Policy calls per episode is a proxy for inference
  cost, not a timing.

## Reproduce

- Configs: `train/configs/pi05/libero/cfg_matrix/cfg_<cell>_ft10k.yaml`. The `_8c`
  variants use 8 chips with batch 7. The `smoke_*` and `probe_*` files are short runs
  used before training.
- Scripts: `scripts/cfg_matrix/`. They were run from `/home/data/flashvla/` on the
  server and use absolute paths, so copy them there. The evaluation scripts call
  `panel_cell.py` from `/home/data/flashvla/rsi-remote/fast/`; that scheduler belongs
  to the RSI harness integration and is not part of this repository.
- Train one cell: set `REPO` to the path of the flashvla repository, then run
  `bash /home/data/flashvla/start_cfg_run.sh <config> <chips>`. Weights
  are written to `/home/data/flashvla/train_cfg_<cell>/checkpoints/010000/pretrained_model`.
- 400-episode screen: `bash /home/data/flashvla/eval_cfg_cell.sh <policy_dir> <cell> <n_action_steps>`.
- Full set: `bash /home/data/flashvla/eval_cfg_full.sh <policy_dir> <cell> <n_action_steps>`.
  Run it through `run_full2000_lanes.sh` and then `run_full2000_recovery.sh`, which
  writes a `DONE` marker per cell when all 2000 episodes are present.
- Statistics: `python analyze_cfg_eval.py <shards_a> <shards_b>` for a paired comparison
  and `python analyze_full2000.py` for the tables above. Both run on the server, where
  the evaluation shards are under `/home/data/flashvla/rsi-remote/eval_cfg/` and
  `/home/data/flashvla/rsi-remote/eval_cfg_full/`.

## Known issues in the scripts

The scripts are archived as they were run. Every cell has its completion marker and all
2000 episodes, so the recorded numbers stand, but the following matters when the
scripts are rerun:

- **Stale completion markers.** `run_cfg_supervised.sh`, `run_stage1.sh` and
  `run_stage2.sh` append to their logs and then search the whole log file. Rerunning a
  cell whose log already contains `End of FlashVLA training`, or `FAILED after 5
  attempts`, makes the new run take the wrong branch. Move the old log aside first.
- **Unrecognised aborts hang the queues.** The stage scripts only recognise the
  `FAILED after 5 attempts` message. When the supervisor exits for another reason (disk
  below 120 GB, chips busy) or when `start_cfg_run.sh` refuses to start a second
  instance, the stage script waits forever.
- **A 7-chip run needs exactly one busy chip.** `run_cfg_supervised.sh` starts when
  exactly `<chips>` of the 8 chips are free. With `<chips>` set to 7 on an idle machine
  all 8 are free, and the run aborts after five minutes. The recorded 7-chip runs
  worked because one chip was in use by another user.
- **The evaluation step is not checked.** The stage scripts ignore the exit code of the
  400-episode evaluation. If training is still shutting down, the evaluation aborts and
  the stage still reports the cell as done.
- **Outdated comments.** The headers of `run_cfg_supervised.sh`, `eval_cfg_cell.sh` and
  `eval_cfg_full.sh` mention 7 chips or `21-way on chips 0-6`. The defaults use all 8
  chips with 3 concurrent tasks each.
- **`run_full2000_all.sh` runs out of host memory.** It evaluates two cells at the same
  time, 48 tasks in total, which exceeded the host RAM. Use `run_full2000_lanes.sh`
  with the watchdogs, then `run_full2000_recovery.sh`.
- **`analyze_full2000.py` stops on an empty comparison.** If two cells share no paired
  episodes, the script raises a division error instead of skipping the cell.
