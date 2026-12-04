"""Post hoc comparison of the analog backward link (main run) with the shared-scale digital variant.

Recomputes, for the mine points at 5 and 10 dB (single cluster, kappa = 10) and the two E1 points of the post hoc run,
Delta = CE(analog) - CE(shared-scale digital) at the budget T, paired over the 32 evaluation seeds, with a paired
bootstrap 95% CI (20000 resamples, as in src/analyze.py) and the a priori classification, and checks the result
against SUMMARY.txt (means to 1e-4, CI endpoints to 1e-3 because the original bootstrap stream was not kept).
usage: python3 summarize.py
"""
import gzip, json, os, re
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
T, MARGIN, NBOOT = 32768, 0.02, 20000
sh = json.load(open(os.path.join(H, 'shared_results.json')))['primary']
prim = json.load(gzip.open(os.path.join(H, '..', 'results', 'primary.json.gz')))


def ce_at_T(r):
    cps = r['checkpoints'] if isinstance(r['checkpoints'], list) else eval(r['checkpoints'])
    return [c['ce'] for c in cps if c['budget'] == T][0]


def ota(cell):
    rs = sorted([r for r in prim if r['cell'].get('name') == cell and r['arm'] == 'ota'], key=lambda r: r['seed'])
    return np.array([ce_at_T(r) for r in rs]), [r['seed'] for r in rs]


def shared(name):
    rs = sorted([x for x in sh if x[0] == name], key=lambda x: x[2])
    return np.array([x[3][-1] for x in rs]), [x[2] for x in rs]


pairs = [('E1_s-10_d0.0', 'E1_s-10_d0'), ('E1_s-5_d0.0', 'E1_s-5_d0')]
for t in ('pedestrian', 'rail_train', 'vehicle_people', 'vehicle_materials'):
    for s in (5, 10):
        pairs.append((f'E2_tunnel_{t}_s{s}', f'sym_s{s}'))
ref = {}
for line in open(os.path.join(H, 'SUMMARY.txt')):
    m = re.match(r'(\S+)\s.*Delta_vs_shared (\S+) \[(\S+),(\S+)\] (\w+)', line)
    if m:
        ref[m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), m.group(5))
rng = np.random.default_rng(20261103)
fail = []
for cell, sname in pairs:
    a, sa = ota(cell); d, sd = shared(sname)
    assert sa == sd, (cell, sa[:3], sd[:3])
    diff = a - d; mean = diff.mean()
    m = diff[rng.integers(0, len(diff), size=(NBOOT, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(m, 2.5), np.percentile(m, 97.5)
    cls = 'ota' if mean <= -MARGIN and hi < 0 else 'dig' if mean >= MARGIN and lo > 0 else 'tie'
    r = ref.get(cell)
    ok = r is not None and abs(mean - r[0]) < 1e-4 and abs(lo - r[1]) < 1e-3 and abs(hi - r[2]) < 1e-3 and cls == r[3]
    fail += [] if ok else [cell]
    print(f"[{'PASS' if ok else 'FAIL'}] {cell:32s} Delta_vs_shared {mean:+.4f} [{lo:+.4f},{hi:+.4f}] {cls}   SUMMARY {r}")
print('ALL CHECKS PASS' if not fail else 'FAILED: ' + ', '.join(fail))
