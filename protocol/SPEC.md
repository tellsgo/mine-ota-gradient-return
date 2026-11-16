# SPEC — same-ledger comparison of analog and digital gradient return (frozen 2026-11-03)

Machine-readable protocol: `SPEC.json` (SHA256 96722720b339456005bafbb5531cd5b9885de9942ca79ecb7a5616500f798513).
Code at freeze: `src/sim.py` 2667a482…97cf, `src/run_main.py` 1a062259…2609, `src/analyze.py` 4e1662e7…cbd66.
Exploratory pilot (seeds 1000–1002, files `pilot*.json`, `pilotf*.json`) was run before this freeze to choose grids and to write the predictions below. Pilot runs are not evidence and are not reused.

## Task and model
End-to-end transmitter training: 8 equiprobable messages, NT = 2 terminal ports, NU = 4 channel uses, unit-norm columns, single-antenna receiver with Gram-matrix softmax classifier (receiver Adam lr 0.03). Each update runs 32 forward blocks; the receiver trains on all of them. Block fading; channel pair (forward h_f, return h_r = rho h_f + innovation) per block; diffuse part CN(0,1) per port; optional line of sight common to both ports with random phase, Rician factor K, rotating by 2 pi d cos(beta). rho for the diffuse part from the angular spectrum: isotropic (J0) or von Mises of concentration kappa around the motion direction (tunnel axis).

## Arms and ledger
Every arm is charged channel uses (forward, return, pilots, control bits converted at the ergodic downlink rate E log2(1 + SNR ||h||^2), NT-port MRC) and control bits.
- OTA: receiver returns the seed as an analog symbol, one channel use per forward use, batch-level average-power normalization with a 16-bit scale per update; terminal applies an optional statistical phase correction from 64 forward/return pilot pairs (192 channel uses, once).
- DIG (digital seed): terminal estimates h_f from Np downlink pilot uses per returned block at forward time (no aging); receiver quantizes the seed with B bits per real dimension (unbiased stochastic rounding, 16-bit block scale); bits at the ergodic rate, error-free.
- REF (digital antenna-domain gradient, descriptive): receiver estimates h_f from NT x Np uplink pilot uses, quantizes u = h_f^H delta with B bits per real dimension.
- NONE: no return, encoder fixed at initialization.
Return fraction f: OTA, DIG and REF return gradients for round(32 f) blocks per update; receiver always trains on 32.

## Families (tuned per cell on seeds 100–103, selected by mean test CE at T)
OTA: npp {0, 64} x f {1, 1/4, 1/16, 1/32} x encoder lr {0.01, 0.03}. DIG: B {1,2,4,8} x Np {1,4} x f {1,1/4,1/16,1/32} x lr {0.01,0.03}. REF: B {4,8}, Np 1, f {1, 1/4}, lr {0.01, 0.03}, all reported. Primary seeds 0–7. Budget T = 32768 channel uses; checkpoints every 4096 up to 4T. Test set 8192 blocks per seed.

## Blocks
- E1 (mechanism): forward SNR 10 dB fixed; return SNR {−10, −5, 0, 5, 10, 15, 20} dB; displacement d {0, 0.1, 0.2, 0.3, 0.4, 0.61} wavelengths; isotropic Rayleigh. 42 cells.
- E2 (mine points): symmetric SNR {5, 10, 20} dB (forward = return; sourced straight-roadway edge 10–25 dB, bends and blockage near 0–5 dB); 3.5 GHz, return delay 5 ms; movers pedestrian 0.83 m/s (d 0.048), man-riding rail train 4 m/s (d 0.233), personnel vehicle 25 km/h (d 0.405), materials vehicle 40 km/h (d 0.648); scenarios: `tunnel` (von Mises kappa 10, about 19 deg circular std, K 0), `tunnel_wide` (kappa 5, about 27 deg), `tunnel_los` (kappa 10, K 2.29 = 3.6 dB, LoS along the axis), `iso` (isotropic, K 0, contrast). 48 cells.

## Endpoints
Primary, per cell: Delta = CE(OTA*) − CE(DIG*) at T, mean over the 8 primary seeds, paired bootstrap 95% CI (20 000 resamples). Class `ota` if Delta ≤ −0.02 and the CI upper bound < 0; `dig` if Delta ≥ 0.02 and the CI lower bound > 0; otherwise `tie`. NONE non-inferior if CE(NONE) − min(CE(OTA*), CE(DIG*)) ≤ 0.02.
Secondary: the same at 4T; channel uses OTA* needs to reach DIG*'s mean CE at T (ratio T / uses); accuracies; REF.

## Predictions (written after the pilot, before any tuning or primary run)
- H1: In E1 at d = 0, class `ota` in at least 4 of the 5 cells with return SNR ≤ 10 dB, and no `dig` cell at d = 0.
- H1b: In E1 at d = 0, Delta at −5 dB is more negative than Delta at 20 dB.
- H2: In E1, no `ota` cell at d ∈ {0.3, 0.4} with return SNR ≥ 0 dB.
- H3 (mine): In E2 `tunnel` at SNR 10 dB, class `ota` for pedestrian, rail train and personnel vehicle; in E2 `iso` at SNR 10 dB, the personnel vehicle cell (d 0.405, near the first zero of J0) is not `ota`.
- Falsification line for the mine claim: if E2 `tunnel` at SNR 10 dB is not `ota` for the pedestrian and rail-train movers, the letter is written as a boundary result and the claim that the mine operating point favors the analog return is withdrawn.
- Everything else (tunnel_wide, tunnel_los, materials vehicle, SNR 5 and 20 in E2, NONE, 4T, uses ratio) is descriptive.

## Rules
No grid extension to rescue a hypothesis. All tuning and primary runs and every failed hypothesis are reported. Deviations go to `DEVIATIONS.md` with time and reason.
