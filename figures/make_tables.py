"""Tables I and III of the letter, recomputed and checked against the printed values.

Table I : speed, displacement and temporal correlation of the four mine terminals (3.5 GHz, 5 ms), from src/sim.py.
Table III: Delta = CE_analog - CE_digital at the budget T for the mine operating points, from results/claims.json
           (or from <out>/claims.json after a full run), with the win flag of the a priori protocol.
usage: python3 make_tables.py [results_dir=../results]
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from sim import rho_nlos

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
FAIL = []


def check(label, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: recomputed {got:.4f}, paper {want}")
    if not ok:
        FAIL.append(label)


print('Table I: 3.5 GHz, tau = 5 ms')
lam = 3e8 / 3.5e9  # the letter uses c = 3e8 m/s
movers = [('Pedestrian', 0.83, 0.048, 0.977, 1.000, 17, 0.999), ('Rail train', 4.0, 0.233, 0.531, 0.994, 80, 0.977),
          ('Personnel vehicle', 25 / 3.6, 0.405, -0.071, 0.984, 139, 0.937),
          ('Materials vehicle', 40 / 3.6, 0.648, -0.391, 0.960, -138, 0.869)]
for name, v, d_p, j0_p, a10_p, ph10_p, a5_p in movers:
    d = v * 5e-3 / lam
    r_iso = rho_nlos(d, 'iso').real; r10 = rho_nlos(d, 'vm', 10.0); r5 = rho_nlos(d, 'vm', 5.0)
    print(f"{name:18s} v={v:5.2f} d={d:.3f} J0={r_iso:+.3f} |rho|10={abs(r10):.3f} arg10={np.degrees(np.angle(r10)):+.0f} |rho|5={abs(r5):.3f}")
    check(f'{name} d', d, d_p, 5e-4); check(f'{name} J0', r_iso, j0_p, 5e-4); check(f'{name} |rho| k=10', abs(r10), a10_p, 5e-4)
    check(f'{name} arg k=10', np.degrees(np.angle(r10)), ph10_p, 0.5); check(f'{name} |rho| k=5', abs(r5), a5_p, 5e-4)

print('\nTable III: Delta at T, 32 evaluation runs (bold = win: |Delta| >= 0.02 and CI excludes 0)')
claims = {c['cell']['name']: c for c in json.load(open(os.path.join(RES, 'claims.json')))}
printed = {  # (spectrum, terminal): [5, 10, 20 dB]
    ('tunnel', 'pedestrian'): [-0.0370, -0.0208, -0.0063], ('tunnel', 'rail_train'): [-0.0370, -0.0198, -0.0074],
    ('tunnel', 'vehicle_people'): [-0.0369, -0.0199, -0.0053], ('tunnel', 'vehicle_materials'): [-0.0378, -0.0188, -0.0051],
    ('iso', 'pedestrian'): [-0.0359, -0.0202, -0.0073], ('iso', 'rail_train'): [0.0006, 0.0090, 0.0058],
    ('iso', 'vehicle_people'): [0.2982, 0.1852, 0.1171], ('iso', 'vehicle_materials'): [0.0326, 0.0383, 0.0191]}
for (sp, term), vals in printed.items():
    for snr, want in zip([5, 10, 20], vals):
        name = f'E2_{sp}_{term}_s{snr}'
        if name not in claims:
            print(f'  [MISSING] {name}'); FAIL.append(name); continue
        t = claims[name]['T']; win = abs(t['delta']) >= 0.02 and (t['ci'][0] > 0 or t['ci'][1] < 0)
        check(f'{name} Delta{" (win)" if win else ""}', t['delta'], want, 5e-5)

print('\nDerived constants quoted in Sections III and IV')
from scipy.special import i0, i1, jn_zeros
check('antenna gain allowed by 6 W over four 300 mW ports (dBi)', 10 * np.log10(6 / (4 * 0.3)), 7, 0.5)
check('first zero of J0(2 pi d) (wavelengths)', jn_zeros(0, 1)[0] / (2 * np.pi), 0.383, 5e-4)
for k, want in ((10, 19), (5, 27)):
    check(f'circular standard deviation at kappa={k} (deg)', np.degrees(np.sqrt(-2 * np.log(i1(k) / i0(k)))), want, 0.5)
check('distance for a further 5 dB at 12 dB/100 m (m, about 40)', 5 / 12 * 100, 40, 2.5)
check('distance for a further 5 dB at 5 dB/100 m (m)', 5 / 5 * 100, 100, 0.5)
check('displacement shrink factor 3.5 GHz -> 700 MHz', 3.5e9 / 700e6, 5, 1e-9)

print('\nALL CHECKS PASS' if not FAIL else 'FAILED: ' + '; '.join(FAIL))
sys.exit(1 if FAIL else 0)
