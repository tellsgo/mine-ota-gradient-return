# SPEC amendment 1 (frozen 2026-11-03, before any amendment run)

Trigger: the independent verification of the v1 run (`runs/20261103T155015_verify/VERDICT.md`) reproduced every v1 number exactly and confirmed H1, H1b, H2 and H3 on primary seeds 0–7, but (item 4) found two unspecified implementation conventions and (item 7) found that on fresh seeds 200–207 two of the four probed cells (`E2_tunnel_rail_train_s10`, `E2_tunnel_vehicle_people_s10`) change from class `ota` (Delta −0.025, −0.026) to `tie` (Delta −0.0065, −0.0054).

## Changes (code: `src/sim.py`, v1 kept unchanged in `src_v1_frozen/`)
1. Zero input. When every seed of a return is zero (this happens at the first update, when the receiver weights are zero), the analog return now returns zero and the digital quantizers send zeros. In v1 the analog return added noise with unit scale and the digital quantizer replaced the zero range by 1, which injects large noise into the first gradient (larger for the digital arms) and into Adam's second-moment state.
2. Scale fields. The 16-bit scale fields that were billed but carried as exact floats are now simulated: a log2 grid of 65 535 codes on [2^-20, 2^20]; the analog batch scale is rounded to the nearest code and the terminal restores with the decoded value; the digital block range is rounded up so it covers the block. Relative representation error is at most about 3e-4.
3. Primary seeds 0–31 (was 0–7), so that the class of a cell does not hinge on an 8-seed cohort. Tuning seeds stay 100–103 and the whole protocol (tuning, selection, primary) is re-run with the corrected code.
4. The descriptive digital-gradient reference is reduced to B 4, Np 1, f {1, 1/4}, lr 0.03 to save time.

Unchanged: task, budget T, checkpoints, families of the two compared arms, grids, cells, margin 0.02, bootstrap, class rule, hypotheses H1, H1b, H2, H3 and the falsification line.

## Reporting rule
The amendment run supersedes v1 for every number in the manuscript. It is reported whichever way it falls, including a failure of H3 (then the mine claim is written as a boundary result). The v1 8-seed result, the fresh-seed probe and this amendment are disclosed in the project record. No further amendment is made to rescue a hypothesis.
