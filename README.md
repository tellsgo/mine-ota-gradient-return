# Analog versus digital gradient return under channel aging

Code, frozen protocol and reference results for the letter "Analog Versus Digital Gradient Return Under Channel Aging: Over-the-Air Split Learning in Underground Mine Roadways".

A terminal learns its own transmit codewords for 8 messages over 4 channel uses, and a single-antenna access point classifies the received block. The gradient comes back either as an analog waveform through the reciprocal channel or as quantized bits after a pilot-based channel estimate. Every scheme is charged on one ledger of channel uses (forward, return payload, pilots and control bits at the ergodic rate) and trains until it has spent the same budget.

## Layout

| Path | Content |
|---|---|
| `protocol/SPEC.md`, `SPEC.json` | protocol and predictions frozen before the first run |
| `protocol/SPEC_AMENDMENT_1.md`, `SPEC_A1.json`, `SPEC_A1_HASHES.txt` | amendment frozen before the reported 32-seed run, with file hashes (the files are byte-identical to the frozen ones; in the amendment, `src_v1_frozen/` is this repository's `src_v1/`, and the verification report it cites is not shipped) |
| `src/` | simulator (`sim.py`), runner (`run_main.py`: tuning, selection, primary), analysis (`analyze.py`) used for the letter |
| `src_v1/` | the code of the earlier 8-seed run, kept unchanged for comparison |
| `figures/make_figures.py` | Figs. 1 and 2 of the letter |
| `figures/make_tables.py` | Tables I (speeds, displacements, correlations) and III (mine operating points) and the derived constants of Sections III and IV, each value checked against the letter (PASS/FAIL) |
| `results/` | reference results of the reported run: `claims.json` (per grid point), `selection.json`, `analysis.txt`, `rates.json`, `primary.json.gz`, `tune.json.gz` |
| `posthoc_shared/` | post hoc sensitivity, not preregistered: digital return with one scale per update; `summarize.py` recomputes `SUMMARY.txt` (paired Delta and CI against the main analog runs) |

## Reproduce

Requirements: Python 3.9 or later with numpy, scipy and matplotlib. CPU only.

```bash
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd src
python3 run_main.py ../protocol/SPEC_A1.json ../out     # 8832 tuning and 6912 primary runs
python3 analyze.py ../out                                # writes ../out/claims.json and prints every grid point
cd ../figures && python3 make_figures.py ../out && python3 make_tables.py ../out
```

The full run takes about 40 minutes with 9 worker processes on a laptop CPU (set `workers` in the JSON to change it). The results are deterministic for a given seed list and match `results/` exactly.

To check the reported numbers without rerunning, run `cd figures && python3 make_tables.py` (a few seconds; uses `results/`) and compare the text against `results/claims.json` and `results/analysis.txt`.

Post hoc sensitivity:

```bash
cd posthoc_shared && python3 run_shared.py && python3 summarize.py
```

## Implementation conventions (not all in the letter for space)

- AP features: the 4 real diagonal entries and the real and imaginary parts of the 6 upper off-diagonal entries of the 4x4 temporal Gram matrix of the received block, without normalization (`src/sim.py`, `features`). Softmax layer with bias; AP weights and bias start at zero, weight decay 2e-4 on the weights, both clipped to [-5, 5] after each step.
- Terminal codewords: i.i.d. CN(0,1) entries at start; Adam acts on the stacked real and imaginary parts; the columns are projected to unit norm after each step.
- Scale fields (analog per update, digital per block): 16-bit code on a log2 grid of 65535 codes over [2^-20, 2^20], clipped at the range ends; the digital quantizer uses the decoded scale rounded up, so its grid covers the block and stochastic rounding stays unbiased (`qscale`, `quantize`).
- Scale-field range: the upper end 2^20 is never active. The loss derivative is linear in the received block with AP weights and bias clipped to [-5, 5], so its magnitude is at most a few hundred times the largest received sample; reaching 2^20 would need a received sample of over 10^3 standard deviations of the (unit-variance plus noise) channel output. The lower end 2^-20 only rounds tiny scales up, which keeps the grid covering the block.
- Adam: beta1 0.9, beta2 0.999, eps 1e-8 (the defaults of Kingma and Ba), bias-corrected (`Adam` in `src/sim.py`).
- Phase correction: `estimate_phase` in `src/sim.py` simulates the 64 pilot pairs (AP-side forward estimates at the forward SNR, terminal-side backward estimates at the backward SNR) and forms the phase of the cross-covariance; the exchange of the estimates is not charged. The selected configuration of every grid point (`ota_cfg.npp` = 64 means phase correction) is in `results/claims.json`: on the grid of Fig. 2 it is selected at 17 points, 14 digital wins and 3 non-wins, so the uncharged exchange cannot overturn an analog win.
- Ergodic rate: Monte Carlo over 400000 channel draws with a fixed seed (`ergodic_rate` in `src/sim.py`). Savings at 5 dB in the single-cluster model (from `results/claims.json`, `uses_ota_to_dig_T`): pedestrian 39.6%, rail train 40.1%, personnel vehicle 40.7%, materials vehicle 40.7% (39.63, 40.06, 40.72, 40.67).
- Paired evaluation: for a given seed, every scheme draws the same channels, noise and messages (independent RNG streams per seed); the bootstrap resamples seeds jointly across schemes (`src/analyze.py`, 20000 resamples).

## License

MIT.
