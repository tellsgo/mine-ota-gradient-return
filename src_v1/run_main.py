"""Frozen protocol runner. Usage: python3 run_main.py SPEC_JSON OUT_DIR

Stage 1 (tune): every configuration of every family on the tuning seeds.
Stage 2 (select): per cell and family, the configuration with the lowest mean
test CE at the primary budget T over the tuning seeds.
Stage 3 (primary): the selected configurations, NONE and the reference family
on the primary seeds. Nothing in stage 3 feeds back into stage 2.
"""
import hashlib
import itertools
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

from sim import Channel, ergodic_rate, run

warnings.filterwarnings('ignore')


def families(spec):
    F = {}
    o = spec['families']['ota']
    F['ota'] = [dict(npp=npp, f=f, lr=lr) for npp, f, lr in itertools.product(o['npp'], o['f'], o['lr'])]
    d = spec['families']['dig_seed']
    F['dig_seed'] = [dict(B=B, Np=Np, f=f, lr=lr) for B, Np, f, lr in
                     itertools.product(d['B'], d['Np'], d['f'], d['lr'])]
    g = spec['families']['dig_grad']
    F['dig_grad'] = [dict(B=B, Np=Np, f=f, lr=lr) for B, Np, f, lr in
                     itertools.product(g['B'], g['Np'], g['f'], g['lr'])]
    F['none'] = [dict(lr=0.01)]
    return F


def cell_key(c):
    return json.dumps(c, sort_keys=True)


def job(a):
    arm, cfg, seed, cell, T, cps, rate = a
    ch = Channel(cell['d'], cell.get('spectrum', 'iso'), cell.get('kappa'), cell.get('K', 0.0),
                 np.radians(cell.get('beta_deg', 0.0)))
    c = {k: v for k, v in cfg.items() if k != 'lr'}
    r = run(arm, c, seed, cell['snr_ul'], cell['snr_dl'], ch, max(cps), cps, rate, lr_z=cfg['lr'])
    r['cell'] = cell
    r['cfg_full'] = cfg
    return r


def digital_cell(cell):
    """Digital arms do not see the return channel: their runs depend on the cell
    only through (snr_ul, snr_dl, K, spectrum of the forward channel)."""
    return {k: cell[k] for k in ('snr_ul', 'snr_dl', 'K') if k in cell} | {'d': 0.0, 'spectrum': 'iso'}


def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    h = hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest()
    open(os.path.join(out, 'SPEC_SHA256.txt'), 'w').write(h + '\n')
    json.dump(spec, open(os.path.join(out, 'spec_used.json'), 'w'), indent=1)
    T = spec['T']
    cps = [int(x) for x in spec['checkpoints']]
    F = families(spec)
    cells = spec['cells']
    ks = sorted({c.get('K', 0.0) for c in cells})
    rates = {(s, K): ergodic_rate(s, K) for s in sorted({c['snr_dl'] for c in cells}) for K in ks}
    json.dump({f'{s}|{K}': v for (s, K), v in rates.items()}, open(os.path.join(out, 'rates.json'), 'w'), indent=1)

    def rate(c):
        return rates[(c['snr_dl'], c.get('K', 0.0))]

    # forward channel with LoS: digital arms must see the same forward channel model
    def dcell(c):
        dc = digital_cell(c)
        dc['spectrum'] = 'iso'
        return dc

    t0 = time.time()
    # ---- stage 1: tuning
    jobs, seen = [], set()
    for c in cells:
        for cfg in F['ota']:
            for s in spec['tune_seeds']:
                jobs.append(('ota', cfg, s, c, T, cps, rate(c)))
        dc = dcell(c)
        if cell_key(dc) not in seen:
            seen.add(cell_key(dc))
            for cfg in F['dig_seed']:
                for s in spec['tune_seeds']:
                    jobs.append(('dig_seed', cfg, s, dc, T, cps, rate(c)))
    with Pool(spec.get('workers', 9)) as p:
        tune = p.map(job, jobs, chunksize=4)
    json.dump(tune, open(os.path.join(out, 'tune.json'), 'w'))
    print('tuning runs', len(tune), 'time %.0fs' % (time.time() - t0), flush=True)

    # ---- stage 2: selection at budget T
    ti = cps.index(T)
    score = {}
    for r in tune:
        key = (cell_key(r['cell']), r['arm'], json.dumps(r['cfg_full'], sort_keys=True))
        score.setdefault(key, []).append(r['checkpoints'][ti]['ce'])
    sel = {}
    for (ck, arm, cfgs), v in score.items():
        m = float(np.mean(v))
        if (ck, arm) not in sel or m < sel[(ck, arm)][1]:
            sel[(ck, arm)] = (json.loads(cfgs), m)
    json.dump([{'cell': json.loads(ck), 'arm': a, 'cfg': c, 'tune_ce_T': m} for (ck, a), (c, m) in sel.items()],
              open(os.path.join(out, 'selection.json'), 'w'), indent=1)

    # ---- stage 3: primary
    jobs, seen = [], set()
    for c in cells:
        cfg = sel[(cell_key(c), 'ota')][0]
        for s in spec['primary_seeds']:
            jobs.append(('ota', cfg, s, c, T, cps, rate(c)))
            jobs.append(('none', F['none'][0], s, c, T, cps, rate(c)))
        dc = dcell(c)
        if cell_key(dc) not in seen:
            seen.add(cell_key(dc))
            cfg = sel[(cell_key(dc), 'dig_seed')][0]
            for s in spec['primary_seeds']:
                jobs.append(('dig_seed', cfg, s, dc, T, cps, rate(c)))
                for g in F['dig_grad']:
                    jobs.append(('dig_grad', g, s, dc, T, cps, rate(c)))
    with Pool(spec.get('workers', 9)) as p:
        prim = p.map(job, jobs, chunksize=2)
    json.dump(prim, open(os.path.join(out, 'primary.json'), 'w'))
    print('primary runs', len(prim), 'total time %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
