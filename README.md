# Analog versus digital gradient return under channel aging

Code, frozen protocol and reference results for the letter "Analog Versus Digital Gradient Return Under Channel Aging: Over-the-Air Split Learning in Underground Mine Roadways".

A terminal learns its own transmit codewords for 8 messages over 4 channel uses, and a single-antenna access point classifies the received block. The gradient comes back either as an analog waveform through the reciprocal channel or as quantized bits after a pilot-based channel estimate. Every scheme is charged on one ledger of channel uses (forward, return payload, pilots and control bits at the ergodic rate) and trains until it has spent the same budget.

## Layout

| Path | Content |
|---|---|
| `protocol/SPEC.md`, `SPEC.json` | protocol and predictions frozen before the first run |
| `protocol/SPEC_AMENDMENT_1.md`, `SPEC_A1.json`, `SPEC_A1_HASHES.txt` | amendment frozen before the reported 32-seed run, with file hashes |
| `src/` | simulator (`sim.py`), runner (`run_main.py`: tuning, selection, primary), analysis (`analyze.py`) used for the letter |
| `src_v1/` | the code of the earlier 8-seed run, kept unchanged for comparison |
| `figures/make_figures.py` | Figs. 1 and 2 of the letter |
| `results/` | reference results of the reported run: `claims.json` (per grid point), `selection.json`, `analysis.txt`, `rates.json`, `primary.json.gz`, `tune.json.gz` |
| `posthoc_shared/` | post hoc sensitivity, not preregistered: digital return with one scale per update |

## Reproduce

Requirements: Python 3.9 or later with numpy, scipy and matplotlib. CPU only.

```bash
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd src
python3 run_main.py ../protocol/SPEC_A1.json ../out     # 8832 tuning and 6912 primary runs
python3 analyze.py ../out                                # writes ../out/claims.json and prints every grid point
cd ../figures && python3 make_figures.py ../out
```

The full run takes about 40 minutes with 9 worker processes on a laptop CPU (set `workers` in the JSON to change it). The results are deterministic for a given seed list and match `results/` exactly.

To check the reported numbers without rerunning, compare against `results/claims.json` and `results/analysis.txt`.

Post hoc sensitivity:

```bash
cd posthoc_shared && python3 run_shared.py
```

## License

MIT.
