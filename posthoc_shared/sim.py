"""Same-ledger simulator: analog (over-the-air) vs digital gradient return in
end-to-end transmitter training.

Task (inherited from the single-antenna testbed): an encoder at the terminal maps
one of M=8 messages to an NT x NU complex block (NT=2 ports, NU=4 channel uses,
unit-norm columns). A single-antenna receiver forms the 16 real features of the
temporal Gram matrix and classifies with softmax. The receiver trains on its own
loss. The terminal needs, for every forward channel use t, the antenna-domain
gradient u_t = h_f^H delta_t, where delta_t = 2 dl/dy_t^*.

Return arms (all charged on one ledger: channel uses, control bits):
  ota        receiver sends delta_t as an analog symbol; the return channel h_r
             applies h_r^H; one batch-level amplitude scale (16 bits) per update.
             Optional phase correction from N_pp pilot pairs (one-time cost).
  dig_seed   terminal estimates h_f from Np downlink pilot uses per block
             (generous: pilot at forward time, no aging), receiver quantizes
             delta_t with B bits per real dimension (stochastic rounding,
             16-bit block scale) and sends bits at the ergodic downlink rate.
  dig_grad   receiver estimates h_f from NT*Np uplink pilot uses per block,
             computes u_t, quantizes it with B bits per real dimension and sends
             bits at the ergodic downlink rate (reference only).
  none       no gradient return; the receiver trains alone, the encoder stays at
             its random initialization (n channel uses per block).

Every arm trains until a channel-use budget is exhausted; test cross-entropy is
recorded at prespecified checkpoints of the cumulative ledger.
"""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
          'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
import numpy as np
from scipy.special import logsumexp, i0

NT, NU, M, MB = 2, 4, 8, 32
IU = np.triu_indices(NU, 1)
SCALE_BITS = 16
N_TEST = 8192


def rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def cn(r, shape):
    return (r.standard_normal(shape) + 1j * r.standard_normal(shape)) / np.sqrt(2)


def db(x):
    return 10 ** (x / 10)


# ---------------------------------------------------------------- channel model
def rho_nlos(d, spectrum, kappa=None, n_grid=4096):
    """Temporal correlation of the diffuse part after displacement d (wavelengths).

    spectrum: 'iso' (Clarke, J0) or 'vm' (von Mises of concentration kappa around
    the motion direction; narrow angular spread along a tunnel axis)."""
    th = np.linspace(-np.pi, np.pi, n_grid, endpoint=False)
    if spectrum == 'iso':
        p = np.ones_like(th)
    elif spectrum == 'vm':
        p = np.exp(kappa * (np.cos(th) - 1.0))  # scaled for numerical safety
    else:
        raise ValueError(spectrum)
    p = p / p.sum()
    return complex(np.sum(p * np.exp(1j * 2 * np.pi * d * np.cos(th))))


class Channel:
    """Block-fading channel pair (forward h_f, return h_r), shape (b, 1, NT).

    Diffuse part: i.i.d. CN(0,1) entries, h_r = rho h_f + sqrt(1-|rho|^2) e.
    Optional line of sight of Rician factor K at angle beta to the motion,
    common to all ports, uniformly random phase per block, rotating by
    2 pi d cos(beta) over the displacement d."""

    def __init__(self, d, spectrum='iso', kappa=None, K=0.0, beta=0.0):
        self.d, self.K, self.beta = d, K, beta
        self.rho_n = rho_nlos(d, spectrum, kappa)
        self.los_rot = np.exp(1j * 2 * np.pi * d * np.cos(beta))
        self.rho_eff = (K * self.los_rot + self.rho_n) / (K + 1)

    def draw(self, r, b):
        hn = cn(r, (b, 1, NT))
        e = cn(r, (b, 1, NT))
        hr_n = self.rho_n * hn + np.sqrt(max(0.0, 1 - abs(self.rho_n) ** 2)) * e
        if self.K > 0:
            ph = np.exp(1j * r.uniform(0, 2 * np.pi, size=(b, 1, 1)))
            hl = ph * np.ones((b, 1, NT))
            a, c = np.sqrt(self.K / (self.K + 1)), np.sqrt(1 / (self.K + 1))
            return a * hl + c * hn, a * hl * self.los_rot + c * hr_n
        return hn, hr_n


def ergodic_rate(snr_db, K=0.0, n=400000, seed=12345):
    """E log2(1 + SNR ||h||^2) for an NT-antenna terminal with MRC (bits/use)."""
    r = np.random.default_rng(seed)
    hn = cn(r, (n, NT))
    if K > 0:
        ph = np.exp(1j * r.uniform(0, 2 * np.pi, size=(n, 1)))
        h = np.sqrt(K / (K + 1)) * ph * np.ones((n, NT)) + np.sqrt(1 / (K + 1)) * hn
    else:
        h = hn
    g = np.sum(abs(h) ** 2, axis=1)
    return float(np.mean(np.log2(1 + db(snr_db) * g)))


# ---------------------------------------------------------------- learning core
def norm_cols(z):
    a = np.sqrt(np.sum(abs(z) ** 2, axis=-2, keepdims=True))
    return z / np.maximum(a, 1e-12)


def pull(z, g):
    """Gradient through the column normalization x = z/||z||."""
    a = np.sqrt(np.sum(abs(z) ** 2, axis=-2, keepdims=True))
    x = z / np.maximum(a, 1e-12)
    return (g - x * np.sum((x.conj() * g).real, axis=-2, keepdims=True)) / np.maximum(a, 1e-12)


def features(y):
    gram = np.einsum('bri,brj->bij', y.conj(), y)
    return np.concatenate([np.diagonal(gram, axis1=1, axis2=2).real,
                           gram[:, IU[0], IU[1]].real, gram[:, IU[0], IU[1]].imag], axis=1)


def decode(feat, W, b, lab):
    logits = feat @ W.T + b
    lp = logits - logsumexp(logits, axis=1)[:, None]
    loss = -lp[np.arange(len(lab)), lab]
    p = np.exp(lp)
    p[np.arange(len(lab)), lab] -= 1
    return loss, p, logits.argmax(axis=1)


def seed_of(y, W, p):
    """delta = 2 dl/dy^* for the Gram-feature receiver, shape (b, 1, NU)."""
    df = p @ W
    A = np.zeros((len(y), NU, NU), complex)
    A[:, np.arange(NU), np.arange(NU)] = df[:, :NU]
    up = (df[:, NU:NU + 6] + 1j * df[:, NU + 6:NU + 12]) / 2
    A[:, IU[0], IU[1]] = up
    A[:, IU[1], IU[0]] = up.conj()
    return 2 * np.einsum('bri,bij->brj', y, A)


class Adam:
    def __init__(self, shape):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0

    def step(self, x, g, lr):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        return x - lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)


def rview(z):
    return np.stack([z.real, z.imag], axis=-1)


def cview(z):
    return z[..., 0] + 1j * z[..., 1]


def qscale(a, up=False):
    """16-bit scale field: log2 grid of 65535 codes on [2^-20, 2^20]. Zero is
    sent as zero. up=True rounds the code up, so the decoded range covers a."""
    a = np.asarray(a, dtype=float)
    out = np.zeros_like(a)
    nz = a > 0
    code = (np.clip(np.log2(np.maximum(a[nz], 2.0 ** -20)), -20, 20) + 20) / 40 * 65534
    code = np.ceil(code) if up else np.rint(code)
    out[nz] = 2.0 ** (np.minimum(code, 65534) / 65534 * 40 - 20)
    return out


def quantize(x, B, r):
    """Unbiased stochastic rounding of the real array x (b, k) to 2^B uniform
    levels on [-A, A], A the per-row maximum magnitude sent through the 16-bit
    scale field (rounded up). An all-zero row is sent as zeros."""
    A = qscale(np.max(np.abs(x), axis=1, keepdims=True), up=True)
    zero = A == 0
    A = np.where(zero, 1.0, A)
    L = 2 ** B
    s = np.clip((x + A) / (2 * A) * (L - 1), 0, L - 1)
    lo = np.floor(s)
    up = r.uniform(size=x.shape) < (s - lo)
    q = np.minimum(lo + up, L - 1)
    return np.where(zero, 0.0, q / (L - 1) * 2 * A - A)


def init_codebook(seed):
    return norm_cols(cn(rng(seed, 101), (M, NT, NU)))


# ---------------------------------------------------------------- training
def n_ret(cfg):
    """Number of blocks per batch whose gradient is returned (fraction f)."""
    return max(1, int(round(cfg.get('f', 1.0) * MB)))


def costs(arm, cfg, rate):
    """Channel uses and control bits per update and one-time channel uses.

    Every update runs MB forward blocks (receiver trains on all of them); the
    gradient is returned for k = n_ret(cfg) blocks."""
    fwd = MB * NU
    if arm == 'none':
        return fwd, 0, 0
    k = n_ret(cfg)
    if arm == 'ota':
        per_upd = fwd + k * NU + SCALE_BITS / rate
        bits = SCALE_BITS
        once = 3 * cfg.get('npp', 0)
    elif arm == 'dig_seed':
        b_blk = 2 * cfg['B'] * NU + SCALE_BITS
        per_upd = fwd + k * (cfg['Np'] + b_blk / rate)
        bits = k * b_blk
        once = 0
    elif arm == 'dig_shared':
        per_upd = fwd + k * (cfg['Np'] + 2 * cfg['B'] * NU / rate) + SCALE_BITS / rate
        bits = k * 2 * cfg['B'] * NU + SCALE_BITS
        once = 0
    elif arm == 'dig_grad':
        b_blk = 2 * cfg['B'] * NT * NU + SCALE_BITS
        per_upd = fwd + k * (NT * cfg['Np'] + b_blk / rate)
        bits = k * b_blk
        once = 0
    else:
        raise ValueError(arm)
    return per_upd, bits, once


def estimate_phase(ch, npp, snr_ul, snr_dl, r):
    """Phase of the port-averaged cross-covariance from npp pilot pairs."""
    hf, hr = ch.draw(r, npp)
    ef = hf + np.sqrt(1 / db(snr_ul)) * cn(r, hf.shape)
    er = hr + np.sqrt(1 / db(snr_dl)) * cn(r, hr.shape)
    return np.exp(1j * np.angle(np.sum(er * ef.conj())))


def run(arm, cfg, seed, snr_ul, snr_dl, ch, budget, checkpoints, rate, lr_z=0.01, lr_w=0.03):
    """Train one arm until the cumulative channel uses would exceed `budget`.

    Returns test CE / accuracy at each checkpoint (cumulative channel uses,
    including one-time pilot costs) and the ledger."""
    s_ul, s_dl = 1 / db(snr_ul), 1 / db(snr_dl)
    per_upd, bits_upd, once = costs(arm, cfg, rate)
    r_ch, r_no, r_lab, r_q = rng(seed, 103), rng(seed, 104), rng(seed, 105), rng(seed, 106)
    z = init_codebook(seed)
    W = np.zeros((M, 16))
    bias = np.zeros(M)
    az, aw, ab = Adam((M, NT, NU, 2)), Adam(W.shape), Adam(bias.shape)
    c = 1.0
    if arm == 'ota' and cfg.get('npp', 0) > 0:
        c = estimate_phase(ch, cfg['npp'], snr_ul, snr_dl, rng(seed, 107))
    # fixed test set
    tf, _ = ch.draw(rng(seed, 108), N_TEST)
    tn = np.sqrt(s_ul) * cn(rng(seed, 109), (N_TEST, 1, NU))
    tl = np.tile(np.arange(M), N_TEST // M)

    def test():
        y = np.einsum('bri,bit->brt', tf, norm_cols(z)[tl]) + tn
        loss, _, pred = decode(features(y), W, bias, tl)
        return float(loss.mean()), float(np.mean(pred == tl))

    used, bits, updates = float(once), float(0), 0
    out = []
    cps = sorted(checkpoints)
    ci = 0
    papr_max = 0.0
    while ci < len(cps):
        # record every checkpoint that the next update would cross
        while ci < len(cps) and used + per_upd > cps[ci]:
            ce, acc = test()
            out.append({'budget': cps[ci], 'used': used, 'updates': updates, 'bits': bits, 'ce': ce, 'acc': acc})
            ci += 1
        if ci >= len(cps) or used + per_upd > budget:
            break
        lab = r_lab.integers(0, M, size=MB)
        hf, hr = ch.draw(r_ch, MB)
        x = norm_cols(z[lab])
        y = np.einsum('bri,bit->brt', hf, x) + np.sqrt(s_ul) * cn(r_no, (MB, 1, NU))
        feat = features(y)
        loss, p, _ = decode(feat, W, bias, lab)
        gw = p.T @ feat / MB + 2e-4 * W
        assert np.all(np.isfinite(gw)) and np.all(np.isfinite(z))
        gb = p.mean(axis=0)
        if arm != 'none':
            k = n_ret(cfg)
            dl = seed_of(y[:k], W, p[:k])                          # (k,1,NU)
            hf_k, hr_k = hf[:k], hr[:k]
            if arm == 'ota':
                pw = np.mean(abs(dl) ** 2)
                w = np.sqrt(s_dl) * cn(r_no, (k, NT, NU))
                if pw > 0:
                    papr_max = max(papr_max, float(np.max(abs(dl) ** 2) / pw))
                    sc = np.sqrt(pw)                   # AP normalizes by the exact scale
                    sq = float(qscale(sc))             # terminal restores the 16-bit field
                    gx = c * (sq / sc) * (np.einsum('bri,brt->bit', hr_k.conj(), dl) + sc * w)
                else:
                    gx = np.zeros((k, NT, NU), complex)
            elif arm == 'dig_seed':
                hh = hf_k + np.sqrt(s_dl / cfg['Np']) * cn(r_no, hf_k.shape)
                re = quantize(np.concatenate([dl.real[:, 0], dl.imag[:, 0]], axis=1), cfg['B'], r_q)
                dq = (re[:, :NU] + 1j * re[:, NU:])[:, None, :]
                gx = np.einsum('bri,brt->bit', hh.conj(), dq)
            elif arm == 'dig_shared':
                hh = hf_k + np.sqrt(s_dl / cfg['Np']) * cn(r_no, hf_k.shape)
                flat = np.concatenate([dl.real[:, 0], dl.imag[:, 0]], axis=1).reshape(1, -1)
                re = quantize(flat, cfg['B'], r_q).reshape(k, 2 * NU)
                dq = (re[:, :NU] + 1j * re[:, NU:])[:, None, :]
                gx = np.einsum('bri,brt->bit', hh.conj(), dq)
            elif arm == 'dig_grad':
                hh = hf_k + np.sqrt(s_ul / cfg['Np']) * cn(r_no, hf_k.shape)
                u = np.einsum('bri,brt->bit', hh.conj(), dl).reshape(k, NT * NU)
                re = quantize(np.concatenate([u.real, u.imag], axis=1), cfg['B'], r_q)
                gx = (re[:, :NT * NU] + 1j * re[:, NT * NU:]).reshape(k, NT, NU)
            gz = pull(z[lab[:k]], gx)
            full = np.zeros_like(z)
            np.add.at(full, lab[:k], gz / k)
            zr = cview(az.step(rview(z), rview(full), lr_z))
            z = norm_cols(zr)
        W = np.clip(aw.step(W, gw, lr_w), -5, 5)
        bias = np.clip(ab.step(bias, gb, lr_w), -5, 5)
        used += per_upd
        bits += bits_upd
        updates += 1
    return {'arm': arm, 'cfg': cfg, 'seed': seed, 'snr_ul': snr_ul, 'snr_dl': snr_dl,
            'd': ch.d, 'K': ch.K, 'rho_eff': [ch.rho_eff.real, ch.rho_eff.imag],
            'phase_corr': [complex(c).real, complex(c).imag], 'per_update_uses': per_upd,
            'per_update_bits': bits_upd, 'once_uses': once, 'rate': rate,
            'lr_z': lr_z, 'papr_max': papr_max, 'checkpoints': out}
