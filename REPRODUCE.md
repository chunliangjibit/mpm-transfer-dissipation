# Reproduction Guide

Requirements: Python >= 3.10, `numpy`, `matplotlib`, `scipy`, `sympy`, `mpmath`, and `taichi` (double-precision GPU, required only for Study 11 in 3D).

- `data/` archives precomputed JSON summary tables for all analytical and numerical studies.
- Re-running Studies 1--11 below writes full trajectory field archives (`.npz`) and regenerated summaries under `runs/`, after which Step 12 regenerates all 16 publication vector figures (`figures/Fig1.pdf`--`Fig16.pdf`) from `runs/` (falling back to `data/` only for JSON summary datasets).

1. **Rational 1D offset constants & d-dimensional APIC anisotropy** (Section 3, Table 1, Fig. 2):
   ```bash
   python scripts/constants_offset.py --run-id r2
   ```
2. **alpha-AFLIP Bloch spectra, quotient reduction, Cr_max, 55-digit modal stationary points, and c_E** (Section 4, Table 2, Fig. 3):
   ```bash
   python scripts/aflip_spectral.py --run-id r2
   ```
   *(Reports both `analytic_law_final` from fitted `c_A` and empirical `c_E`, and `analytic_law_final_exact` from exact $c_4(0.381)$ and $n=128$ analytical $c_E$.)*
3. **Three analytical 1D standing-wave closures** (Section 4.3, Appendix C Tables C1--C2, Fig. 4):
   ```bash
   python scripts/rod_residuals_closure.py --run-id r2
   ```
4. **Practical (kh, Cr) scheme-selection map** (Section 4.4, Table 2, Fig. 5):
   ```bash
   python scripts/selection_map_data.py --run-id r1
   ```
5. **Axisymmetric Q4 benchmark references (`n=16, 32, 64, 128`)** (Section 6.3, Appendix C Table C3, Fig. 10a):
   ```bash
   python scripts/q4_ref_refined.py --run-id r1
   ```
6. **Axisymmetric baseline trajectories (`--group full`), MPM re-evaluation against refined Q4, 400-roundtrip decay, split-dt restarts, and zero-dt operator spectrum** (Section 5, Table 3, Figs. 6--7):
   ```bash
   python scripts/td_cylinder.py --run-id r2 --group full
   python scripts/q4_ref_refined.py --run-id r1 --eval-only
   python scripts/td_cylinder_roundtrip.py --run-id r1
   python scripts/td_cylinder_split.py --run-id r1 --group full
   python scripts/td_cylinder_operator_spectrum.py --run-id r1
   ```
7. **2D periodic P-wave anisotropy & non-conforming curved-boundary disk (PPC sweep, full-APIC initial null-mode & step-1 loss diagnostics)** (Sections 6.1--6.2, Figs. 8--9):
   ```bash
   python scripts/td_plane_wave_anisotropy_2d.py
   python scripts/td_curved_disk_2d.py
   ```
8. **Same-condition five-scheme cylinder comparison (`pic`, `apic`, `flip99`, `aflip99`, plus small-amplitude `aflip999`)** (Section 6.3, Table 4, Figs. 10b--c, 11, 12a--b):
   ```bash
   python scripts/td_cylinder_schemes.py --run-id r1
   ```
9. **Finite-amplitude quadratic & cubic cell-crossing tests (generating `q4_n64_amp*_fields.npz`), AFLIP-0.999 coarse-error/`ker(P_v)`/crossing diagnostics, four-grid h-convergence, and nine-point alpha trade-off sweep** (Sections 6.3--6.4, Table 5, Figs. 12c, 13, 14):
   ```bash
   python scripts/td_cylinder_cell_crossing.py --run-id r1
   python scripts/td_cell_crossing_a999_and_coarse_spec.py
   python scripts/td_conv_and_alpha_pareto_supp.py
   python scripts/td_conv_and_alpha_pareto_supp.py --advection grid
   ```
   *(Optional single-factor grid-projected advection $\mathbf{v}_p^{\mathrm{g}}$ runs write into `runs/td_conv_alpha_pareto_grid_adv/` without overwriting default `particle`-advected outputs in `runs/td_conv_alpha_pareto_supp_20261219/`.)*
   *(Note: Both `td_cylinder_schemes.py --run-id r1` and `td_cylinder_cell_crossing.py --run-id r1` must precede `td_cell_crossing_a999_and_coarse_spec.py`, which reuses `runs/td_cylinder_schemes/r1`, `runs/td_cylinder_schemes_supp_a999_20261218/`, and `runs/td_cylinder_cell_crossing/r1/q4_n64_amp*_fields.npz`; `td_conv_and_alpha_pareto_supp.py` likewise reuses those refined Q4 references.)*
10. **2D colliding neo-Hookean elastic disks (head-on restitution, grid-phase shift, & oblique rotation)** (Section 6.5, Table 6, Fig. 15):
    ```bash
    python scripts/td_colliding_disks_2d.py
    python scripts/td_colliding_disks_2d.py --advection grid
    python scripts/td_colliding_disks_2d.py --phase-sweep
    ```
    Pass `--shift-frac <float>` (default `0.0`) to evaluate a single sub-cell x-shift, `--advection grid` for grid-projected advection (`runs/td_colliding_disks_grid_adv/`), or `--phase-sweep` for the five-shift grid-phase sensitivity study across $\delta/h \in \{0, 1/8, 1/4, 3/8, 1/2\}$ (`runs/td_colliding_disks_phase_shift/`).
11. **3D dynamic double-precision GPU benchmarks (3D P-waves, 3D curved elastic sphere, 3D step timings)** (Section 6.6, Table C4, Fig. 16):
    ```bash
    python scripts/td_3d_benchmarks_supp.py
    ```
12. **Regenerate all 16 publication vector figures (`figures/Fig1.pdf`--`Fig16.pdf`)**:
    ```bash
    python scripts/make_figures.py
    ```

## Targeted analytical verification checks

1. **Near-pure endpoint bound at $\alpha = 0.999999$ (`cubic`, $n = 32$)**:
   ```bash
   PYTHONPATH=scripts python -c "
   import math, bloch, aflip_spectral as af, numpy as np
   basis, alpha, n = 'cubic', 0.999999, 32
   k = 2.0 * math.pi / n
   S, Q, Gam = af._sqg(k, basis)
   ch0 = math.sqrt(Gam * S / (1.0 - Q)) / k
   xs = (np.arange(af.PPC) + af.OFFSET) / af.PPC
   c_v = np.array([sum(w * np.exp(1j * k * nodes)) for nodes, w, _, _, _ in (bloch.stencil(x, basis) for x in xs)])
   v0 = -1j * np.exp(1j * k * xs)
   p_v = float(abs(np.vdot(c_v, v0) / af.PPC) ** 2 / (S * (np.vdot(v0, v0).real / af.PPC)))
   B_k = p_v * (Q / (1.0 - Q)) * math.sin(2.0 * math.pi * ch0) ** 2
   print(f'B(k)={B_k:+.3e}')
   print('cand:', af.aflip_one_period(n, n / 60345, alpha, basis)['final_rel'])
   print('zero:', af.aflip_one_period(n, n / 22120, alpha, basis)['final_rel'])
   "
   ```

2. **Single-mode boundary energy versus local projection share (`h = 6.25 mm`, `dt = 0.625 us`, requires Study 6 trajectory)**:
   ```bash
   PYTHONPATH=scripts python -c "
   import math, numpy as np, td_cylinder as tc, td_cylinder_operator_spectrum as op
   h, dt = 0.00625, 6.25e-7
   nx, ny = op.grid_dims(h)
   st = dict(np.load('runs/td_cylinder/r2/h0.00625_dt6.25e-07/final_state.npz'))
   ops = op.build_decoupled_operators(st, h, nx, ny)
   spec = op.decompose_T0(ops)
   shares = op.mode_layer_shares(ops, spec, st['region'])
   idx3 = np.argsort(-spec['ez'])[2]
   mu3 = spec['ez'][idx3]
   modal_bl = float(shares['z'][idx3, 1] + shares['z'][idx3, 2])
   uz = (ops['Az'].T @ spec['Vz'][:, idx3]) / math.sqrt(mu3)
   yz = ops['Az'] @ uz
   u1 = ops['Az'].T @ yz
   v0, v1 = uz[0::3] / ops['smp'], u1[0::3] / ops['smp']
   C0 = np.column_stack([uz[1::3], uz[2::3]]) / (ops['smp'][:, None] * ops['sqrtD'])
   C1 = np.column_stack([u1[1::3], u1[2::3]]) / (ops['smp'][:, None] * ops['sqrtD'])
   x, m = st['x'], st['m']
   base = np.floor(x / h - 0.5).astype(np.int64)
   fx = x / h - base; wx, wy = tc.bsp(fx[:, 0]), tc.bsp(fx[:, 1])
   w = (wx[tc._OI] * wy[tc._OJ]).T
   ri, rj = base[:, 0, None] + tc._OI[None, :], base[:, 1, None] + tc._OJ[None, :]
   dpos = np.stack((ri - x[:, 0, None] / h, rj - x[:, 1, None] / h), axis=-1) * h
   node = (ri * ny + np.abs(rj)).ravel()
   y_full = np.zeros(nx * ny)
   y_full[ops['occ_z']] = yz / np.sqrt(ops['mass'][ops['occ_z']])
   yv = y_full[node].reshape(len(m), 9)
   d_pre = v0[:, None] + C0[:, 0:1]*dpos[:, :, 0] + C0[:, 1:2]*dpos[:, :, 1] - yv
   d_post = yv - (v1[:, None] + C1[:, 0:1]*dpos[:, :, 0] + C1[:, 1:2]*dpos[:, :, 1])
   loc = 0.5 * m * np.sum(w * (d_pre**2 + d_post**2), axis=1)
   print(f'mu3={mu3:.9f}, modal_BL={modal_bl*100:.2f}%, local_BL={loc[st[\"region\"]>0].sum()/loc.sum()*100:.2f}%')
   "
   ```

3. **Axisymmetric one-step algebraic energy identity and odd-mirror parity** (Section 5.1):
   ```bash
   python scripts/td_axisym.py --run-id r1
   ```
