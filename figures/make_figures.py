"""Figures 1 and 2 of the letter. Data: claims.json and primary.json of a run directory.
Usage: python3 make_figures.py ../out   (or a directory holding results/claims.json and an unzipped primary.json)"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

src = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(src, 'claims.json')))
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.linewidth': 0.6,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})

# ---- Fig. 1: E1 phase diagram of Delta at T
e1 = [r for r in rows if r['cell'].get('block') == 'E1']
snrs = sorted({r['cell']['snr_dl'] for r in e1})
ds = sorted({r['cell']['d'] for r in e1})
D = np.full((len(ds), len(snrs)), np.nan)
C = np.empty((len(ds), len(snrs)), dtype=object)
for r in e1:
    i, j = ds.index(r['cell']['d']), snrs.index(r['cell']['snr_dl'])
    D[i, j] = r['T']['delta']
    C[i, j] = r['T']['class'] + ('*' if r['T']['none_noninferior'] else '')
cmap = LinearSegmentedColormap.from_list('div', ['#1c5cab', '#86b6ef', '#f0efec', '#f0a3a2', '#c03535'])
norm = TwoSlopeNorm(vmin=-0.1, vcenter=0.0, vmax=0.1)
fig, ax = plt.subplots(figsize=(3.45, 2.55))
fig.subplots_adjust(left=0.16, right=0.84, top=0.83, bottom=0.23)
im = ax.imshow(np.clip(D, -0.1, 0.1), cmap=cmap, norm=norm, origin='lower', aspect='auto')
for i in range(len(ds)):
    for j in range(len(snrs)):
        v = D[i, j]
        cls = C[i, j]
        txt = '%+.3f' % v
        weight = 'bold' if cls.startswith(('ota', 'dig')) else 'normal'
        col = 'white' if abs(v) > 0.07 else '#222222'
        ax.text(j, i, txt, ha='center', va='center', fontsize=5.2, color=col, fontweight=weight)
        if cls.endswith('*'):
            ax.text(j - 0.46, i + 0.46, r'$\circ$', ha='left', va='top', fontsize=5, color=col)
ax.set_xticks(range(len(snrs)))
ax.set_xticklabels(['%d' % s for s in snrs])
ax.set_yticks(range(len(ds)))
rho = {r['cell']['d']: np.hypot(*r['rho_eff']) * np.sign(r['rho_eff'][0]) for r in e1}
ax.set_yticklabels(['%.2g' % d for d in ds])
ax.set_xlabel('Backward SNR (dB)')
ax.set_ylabel(r'Displacement $d$ (wavelengths)')
ax2 = ax.twinx()
ax2.set_ylim(ax.get_ylim())
ax2.set_yticks(range(len(ds)))
ax2.set_yticklabels(['%+.2f' % rho[d] for d in ds], fontsize=7)
ax2.set_ylabel(r'Isotropic: $\rho=J_0(2\pi d)$', fontsize=8)
for a in (ax, ax2):
    a.tick_params(length=2, width=0.5, labelsize=7)
cb = fig.colorbar(im, ax=[ax, ax2], orientation='horizontal', location='top', fraction=0.06, pad=0.03, aspect=40, extend='both', ticks=[-0.1, -0.05, 0, 0.05, 0.1])
cb.ax.tick_params(length=2, width=0.5, labelsize=6.5)
cb.set_label(r'$\Delta$ = CE(analog) $-$ CE(digital), both tuned, at budget $T$', fontsize=7)
cb.outline.set_linewidth(0.5)
fig.text(0.5, 0.01, r'$\circ$: sending nothing back within 0.02 of the better link',
         ha='center', va='bottom', fontsize=6.5)
fig.savefig(os.path.join(here, 'fig1_phase.pdf'))
plt.close(fig)

# ---- Fig. 2: learning curves at the personnel-vehicle point, SNR 10 dB
prim = json.load(open(os.path.join(src, 'primary.json')))
def ck(c): return json.dumps(c, sort_keys=True)
def curves(name, arm):
    rs = [r for r in prim if r['cell'].get('name') == name and r['arm'] == arm]
    x = np.array([c['budget'] for c in rs[0]['checkpoints']])
    y = np.array([[c['ce'] for c in r['checkpoints']] for r in rs])
    return x, y.mean(0), y.std(0, ddof=1) / np.sqrt(len(rs))
def dig_curve(snr):
    rs = [r for r in prim if r['arm'] == 'dig_seed' and r['cell']['snr_ul'] == snr and r['cell']['snr_dl'] == snr
          and 'K' not in r['cell']]
    x = np.array([c['budget'] for c in rs[0]['checkpoints']])
    y = np.array([[c['ce'] for c in r['checkpoints']] for r in rs])
    return x, y.mean(0), y.std(0, ddof=1) / np.sqrt(len(rs))
fig, ax = plt.subplots(figsize=(3.45, 1.8))
series = [(curves('E2_tunnel_vehicle_people_s10', 'ota'), '#2a78d6', '-', 'Analog, single cluster ($\\kappa=10$)'),
          (curves('E2_iso_vehicle_people_s10', 'ota'), '#2a78d6', '--', 'Analog, isotropic'),
          (dig_curve(10), '#eb6834', '-', 'Digital (tuned), either spectrum'),
          (curves('E2_tunnel_vehicle_people_s10', 'none'), '#6b6a66', ':', 'Nothing sent back, either spectrum')]
for (x, m, se), col, ls, lab in series:
    ax.plot(x / 1e3, m, color=col, ls=ls, lw=1.4, label=lab)
    ax.fill_between(x / 1e3, m - se, m + se, color=col, alpha=0.15, lw=0)
ax.vlines(32.768, 0.2, 0.62, color='#9a9994', lw=0.6)
ax.text(33.3, 0.22, '$T$', fontsize=7, color='#6b6a66')
ax.set_xlabel('Channel uses ($\\times 10^3$)')
ax.set_ylabel('Test cross-entropy')
ax.set_xlim(0, 65.6)
upper = max(np.max(m + se) for (_, m, se), _, _, _ in series)
ax.set_ylim(0.2, upper + 0.04 * (upper - 0.2))
ax.tick_params(length=2, width=0.5, labelsize=7)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.grid(axis='y', color='#e6e5e1', lw=0.5)
ax.legend(fontsize=6, frameon=False, loc='upper right',
          handlelength=1.6, labelspacing=0.16, borderaxespad=0.25,
          title='Personnel vehicle, 25 km/h, 10 dB both ways\n' + r'bands: $\pm$1 s.e. (32 runs)', title_fontsize=6)
fig.subplots_adjust(left=0.14, right=0.985, top=0.98, bottom=0.24)
fig.savefig(os.path.join(here, 'fig2_curves.pdf'))
plt.close(fig)
print('ok')
