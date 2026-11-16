"""Post hoc sensitivity (not preregistered): digital return with one 16-bit scale per update
shared by all returned blocks. Same grid, tuning seeds 100-103 and primary seeds 0-31 as SPEC_A1."""
import itertools, json, sys, warnings
from multiprocessing import Pool
import numpy as np
from sim import Channel, ergodic_rate, run
warnings.filterwarnings('ignore')
T = 32768; CPS = [4096 * k for k in range(1, 9)]
CELLS = [dict(name='E1_s-10_d0', snr_ul=10, snr_dl=-10), dict(name='E1_s-5_d0', snr_ul=10, snr_dl=-5),
         dict(name='sym_s5', snr_ul=5, snr_dl=5), dict(name='sym_s10', snr_ul=10, snr_dl=10)]
GRID = [dict(B=B, Np=Np, f=f, lr=lr) for B, Np, f, lr in itertools.product([1, 2, 4, 8], [1, 4], [1.0, 0.25, 0.0625, 0.03125], [0.01, 0.03])]
def job(a):
    c, cfg, seed = a
    r = run('dig_shared', {k: v for k, v in cfg.items() if k != 'lr'}, seed, c['snr_ul'], c['snr_dl'], Channel(0.0), T, CPS, ergodic_rate(c['snr_dl']), lr_z=cfg['lr'])
    return c['name'], json.dumps(cfg, sort_keys=True), seed, [x['ce'] for x in r['checkpoints']], r['per_update_uses']
if __name__ == '__main__':
    with Pool(8) as p:
        tune = p.map(job, [(c, g, s) for c in CELLS for g in GRID for s in range(100, 104)], chunksize=4)
    best = {}
    for name, cfg, seed, ce, _ in tune:
        best.setdefault((name, cfg), []).append(ce[-1])
    sel = {}
    for (name, cfg), v in best.items():
        if name not in sel or np.mean(v) < sel[name][1]:
            sel[name] = (json.loads(cfg), float(np.mean(v)))
    with Pool(8) as p:
        prim = p.map(job, [(c, sel[c['name']][0], s) for c in CELLS for s in range(32)], chunksize=2)
    json.dump({'selection': sel, 'primary': prim}, open('shared_results.json', 'w'))
    for c in CELLS:
        rs = [x for x in prim if x[0] == c['name']]
        print(c['name'], sel[c['name']], 'CE at T mean %.4f' % np.mean([x[3][-1] for x in rs]), 'per-update %.1f' % rs[0][4])
