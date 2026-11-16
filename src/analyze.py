"""Primary analysis. Usage: python3 analyze.py OUT_DIR

Per cell: Delta = CE(OTA*) - CE(DIG*) at budget T, paired over primary seeds,
paired bootstrap 95% CI (20000 resamples, fixed RNG). Class: 'ota' if
Delta <= -margin and CI upper < 0; 'dig' if Delta >= margin and CI lower > 0;
else 'tie'. NONE is non-inferior if CE(NONE) - min(CE(OTA*), CE(DIG*)) <= margin.
Secondary: the same at 4T, and the channel uses OTA* needs to reach the mean
CE that DIG* has at T (linear interpolation on the checkpoint grid).
"""
import json
import os
import sys

import numpy as np

MARGIN = 0.02
NBOOT = 20000


def boot(diff, rng):
    n = len(diff)
    idx = rng.integers(0, n, size=(NBOOT, n))
    m = diff[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ck(c):
    return json.dumps(c, sort_keys=True)


def dkey(c):
    return ck({k: c[k] for k in ('snr_ul', 'snr_dl', 'K') if k in c} | {'d': 0.0, 'spectrum': 'iso'})


def curve(runs):
    cps = [x['budget'] for x in runs[0]['checkpoints']]
    ce = np.array([[x['ce'] for x in r['checkpoints']] for r in runs])
    return np.array(cps), ce


def uses_to_reach(cps, ce_mean, target):
    for i in range(len(cps)):
        if ce_mean[i] <= target:
            if i == 0:
                return float(cps[0])
            a, b = ce_mean[i - 1], ce_mean[i]
            return float(cps[i - 1] + (a - target) / (a - b) * (cps[i] - cps[i - 1]))
    return float('inf')


def main():
    out = sys.argv[1]
    spec = json.load(open(os.path.join(out, 'spec_used.json')))
    T = spec['T']
    prim = json.load(open(os.path.join(out, 'primary.json')))
    by = {}
    for r in prim:
        key = ck(r['cell'])
        by.setdefault((key, r['arm'], json.dumps(r['cfg_full'], sort_keys=True)), []).append(r)
    rng = np.random.default_rng(20261103)
    rows = []
    for c in spec['cells']:
        o = [v for (k, a, _), v in by.items() if k == ck(c) and a == 'ota'][0]
        n = [v for (k, a, _), v in by.items() if k == ck(c) and a == 'none'][0]
        dg = [v for (k, a, _), v in by.items() if k == dkey(c) and a == 'dig_seed'][0]
        refs = {cfg: v for (k, a, cfg), v in by.items() if k == dkey(c) and a == 'dig_grad'}
        o, n, dg = (sorted(x, key=lambda r: r['seed']) for x in (o, n, dg))
        cps, ceo = curve(o)
        _, cen = curve(n)
        _, ced = curve(dg)
        assert [r['seed'] for r in o] == [r['seed'] for r in dg] == [r['seed'] for r in n]
        row = {'cell': c, 'ota_cfg': o[0]['cfg_full'], 'dig_cfg': dg[0]['cfg_full'],
               'rho_eff': o[0]['rho_eff']}
        for tag, b in (('T', T), ('4T', 4 * T)):
            i = list(cps).index(b)
            diff = ceo[:, i] - ced[:, i]
            lo, hi = boot(diff, rng)
            dlt = float(diff.mean())
            cls = 'ota' if (dlt <= -MARGIN and hi < 0) else 'dig' if (dlt >= MARGIN and lo > 0) else 'tie'
            best = np.minimum(ceo[:, i].mean(), ced[:, i].mean())
            row[tag] = {'ce_ota': float(ceo[:, i].mean()), 'ce_dig': float(ced[:, i].mean()),
                        'ce_none': float(cen[:, i].mean()), 'delta': dlt, 'ci': [lo, hi], 'class': cls,
                        'none_noninferior': bool(cen[:, i].mean() - best <= MARGIN),
                        'acc_ota': float(np.mean([r['checkpoints'][i]['acc'] for r in o])),
                        'acc_dig': float(np.mean([r['checkpoints'][i]['acc'] for r in dg])),
                        'acc_none': float(np.mean([r['checkpoints'][i]['acc'] for r in n])),
                        'ref_dig_grad_best_ce': float(min(np.mean([r['checkpoints'][i]['ce'] for r in v])
                                                          for v in refs.values())) if refs else None}
        i = list(cps).index(T)
        tgt = ced[:, i].mean()
        u = uses_to_reach(cps, ceo.mean(axis=0), tgt)
        row['uses_ota_to_dig_T'] = u
        row['uses_ratio_dig_over_ota'] = T / u if u > 0 else None
        row['ledger'] = {a: {'per_update_uses': r[0]['per_update_uses'], 'per_update_bits': r[0]['per_update_bits'],
                             'once_uses': r[0]['once_uses'], 'updates_at_T': r[0]['checkpoints'][i]['updates']}
                         for a, r in (('ota', o), ('dig_seed', dg), ('none', n))}
        rows.append(row)
    json.dump(rows, open(os.path.join(out, 'claims.json'), 'w'), indent=1)
    for r in rows:
        c = r['cell']
        t = r['T']
        print('%-10s snr_ul %5.1f snr_dl %5.1f d %.3f |rho| %.3f | OTA %.3f DIG %.3f NONE %.3f | delta %+.3f [%+.3f,%+.3f] %s%s | ratio %.2f'
              % (c.get('name', ''), c['snr_ul'], c['snr_dl'], c['d'], np.hypot(*r['rho_eff']), t['ce_ota'], t['ce_dig'],
                 t['ce_none'], t['delta'], t['ci'][0], t['ci'][1], t['class'],
                 ' none-NI' if t['none_noninferior'] else '', r['uses_ratio_dig_over_ota'] or float('nan')))


if __name__ == '__main__':
    main()
