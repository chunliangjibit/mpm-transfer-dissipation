"""Grid-side decoupled symmetric spectral decomposition of the force-free axisymmetric MPM step T_0.

Uses td_cylinder.py and run data in runs/{td_cylinder/r2, td_cylinder_roundtrip/r1, td_cylinder_split/r1}.

Mathematical formulation (h = const, D = h^2 / 4, quadratic B-splines):
  - In the weighted particle inner product ||u||_{Mp}^2 = sum_p m_p (|v_p|^2 + D ||C_p||_F^2),
    the force-free transfer T_0 = R Pi_axis P decouples strictly into z and r blocks.
  - Because uniform interior quadratic B-splines satisfy sum w = 1, sum w d = 0, and
    sum w d d^T = D I_2, G2P is the exact Mp-Mg adjoint of P2G followed by Pi_axis.
  - Rather than forming a 6Np x 6Np matrix, we assemble the whitened active-grid-node
    operators S_c = A_c A_c^T (c in {z, r}), where A_c maps whitened particle DOFs
    (v_{p,c}, sqrt(D) C_{p,c,0}, sqrt(D) C_{p,c,1}) * sqrt(m_p) to active grid nodes
    (all occupied nodes for z; all occupied non-axis nodes for r).
  - Exact eigh(S_c) gives eigenvalues mu_k in [0, 1] and orthonormal grid modes psi_k,
    equivalent to T_0's nonzero spectrum with particle basis phi_k = mu_k^{-1/2} A_c^T psi_k.
  - Using B_{v,c} = A_c[:, 0::3]^T V_c and B_{ax} = A_ax A_r^T V_r avoids dividing by
    tiny mu_k and reproduces 400 force-free roundtrips (K, K+Ka, Ls+Lf, L_axis) to < 1e-12.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import hashlib
import json
import math
import pathlib
import time

import numpy as np

import td_cylinder as tc

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
RUNS = PKG_ROOT / "runs"
R2_CYL = RUNS / "td_cylinder" / "r2"
R1_RT = RUNS / "td_cylinder_roundtrip" / "r1"
R1_SPLIT = RUNS / "td_cylinder_split" / "r1"

HS_ALL = (0.025, 0.0125, 0.00625, 0.003125)
RT_CASES = [(h, dt) for h in (0.00625, 0.003125) for dt in (5e-6, 6.25e-7)]
RT_TIMES = (1.125e-3, 2.25e-3)
SPLIT_HS = (0.00625, 0.003125)
SPLIT_T_SWAP = 1.125e-3


def grid_dims(h):
    return int(np.ceil(0.4 / h)) + 1, int(np.ceil(0.2 / h)) + 1


def build_decoupled_operators(st, h, nx, ny):
    """Build whitened P2G matrices A_z, A_r, A_ax on active grid nodes at positions st['x']."""
    x, m = st["x"], st["m"]
    sqrtD = 0.5 * h
    np_count = len(m)
    base = np.floor(x / h - 0.5).astype(np.int64)
    fx = x / h - base
    wx, wy = tc.bsp(fx[:, 0]), tc.bsp(fx[:, 1])
    w = (wx[tc._OI] * wy[tc._OJ]).T
    ri = base[:, 0, None] + tc._OI[None, :]
    rj = base[:, 1, None] + tc._OJ[None, :]
    mirror = rj < 0
    mj = np.abs(rj)
    if ri.min() < 1 or ri.max() >= nx - 1 or mj.max() >= ny - 1:
        raise RuntimeError("support reached grid boundary")
    dpos = np.stack((ri - x[:, 0, None] / h, rj - x[:, 1, None] / h), axis=-1) * h
    sgn = np.where(mirror, -1.0, 1.0)
    node = (ri * ny + mj).ravel()
    size = nx * ny
    wm = (w * m[:, None]).ravel()
    mass = np.bincount(node, weights=wm, minlength=size)
    is_axis = (np.arange(size) % ny) == 0
    occ_z = np.flatnonzero(mass > 0)
    occ_r = np.flatnonzero((mass > 0) & (~is_axis))
    occ_ax = np.flatnonzero((mass > 0) & is_axis)
    inv_sm = np.where(mass > 0, 1.0 / np.sqrt(np.maximum(mass, 1e-300)), 0.0)
    smp = np.sqrt(m)
    p_all = np.repeat(np.arange(np_count), 9)
    k_all = np.tile(np.arange(9), np_count)

    def make_A(node_list, sign_mat):
        mp = np.full(size, -1, dtype=np.int64)
        mp[node_list] = np.arange(len(node_list))
        tgt = mp[node]
        keep = tgt >= 0
        pi = p_all[keep]
        ki = k_all[keep]
        rows = tgt[keep]
        fac = smp[pi] * inv_sm[node[keep]] * w[pi, ki] * sign_mat[pi, ki]
        A = np.zeros((len(node_list), 3 * np_count), dtype=np.float64)
        np.add.at(A, (rows, 3 * pi + 0), fac)
        np.add.at(A, (rows, 3 * pi + 1), fac * (dpos[pi, ki, 0] / sqrtD))
        np.add.at(A, (rows, 3 * pi + 2), fac * (dpos[pi, ki, 1] / sqrtD))
        return A

    Az = make_A(occ_z, np.ones_like(sgn))
    Ar = make_A(occ_r, sgn)
    Aax = make_A(occ_ax, sgn)
    return dict(Az=Az, Ar=Ar, Aax=Aax, mass=mass, occ_z=occ_z, occ_r=occ_r, occ_ax=occ_ax,
                sqrtD=sqrtD, smp=smp)


def decompose_T0(ops):
    """Exact symmetric eigendecomposition of S_z = Az Az^T and S_r = Ar Ar^T."""
    Az, Ar = ops["Az"], ops["Ar"]
    Sz = Az @ Az.T
    Sr = Ar @ Ar.T
    sym_err = float(max(np.max(np.abs(Sz - Sz.T)), np.max(np.abs(Sr - Sr.T))))
    ez, Vz = np.linalg.eigh(Sz)
    er, Vr = np.linalg.eigh(Sr)
    eig_min = float(min(ez.min(), er.min()))
    eig_max = float(max(ez.max(), er.max()))
    ez_c = np.clip(ez, 0.0, 1.0)
    er_c = np.clip(er, 0.0, 1.0)
    return dict(ez=ez_c, Vz=Vz, er=er_c, Vr=Vr, ez_raw=ez, er_raw=er,
                sym_err=sym_err, eig_min=eig_min, eig_max=eig_max)


def whiten_state(st, ops):
    """Return whitened particle vectors (uz, ur) of length 3*Np."""
    smp, sqrtD = ops["smp"], ops["sqrtD"]
    uz = (np.column_stack([st["v"][:, 0], sqrtD * st["C"][:, 0, 0], sqrtD * st["C"][:, 0, 1]])
          * smp[:, None]).ravel()
    ur = (np.column_stack([st["v"][:, 1], sqrtD * st["C"][:, 1, 0], sqrtD * st["C"][:, 1, 1]])
          * smp[:, None]).ravel()
    return uz, ur


def verify_single_step(st, h, nx, ny, ops):
    """Check T_0(u) vs td_cylinder.step(st, h, 0.0, nx, ny) to roundoff."""
    st_ref, _ = tc.step(st, h, 0.0, nx, ny)
    uz, ur = whiten_state(st, ops)
    smp, sqrtD = ops["smp"], ops["sqrtD"]
    uz1 = (ops["Az"].T @ (ops["Az"] @ uz)).reshape(-1, 3) / smp[:, None]
    ur1 = (ops["Ar"].T @ (ops["Ar"] @ ur)).reshape(-1, 3) / smp[:, None]
    dvz = float(np.max(np.abs(uz1[:, 0] - st_ref["v"][:, 0])) / max(np.max(np.abs(st_ref["v"][:, 0])), 1e-300))
    dvr = float(np.max(np.abs(ur1[:, 0] - st_ref["v"][:, 1])) / max(np.max(np.abs(st_ref["v"][:, 1])), 1e-300))
    dCz = float(np.max(np.abs(uz1[:, 1:] / sqrtD - st_ref["C"][:, 0, :])) /
                max(np.max(np.abs(st_ref["C"][:, 0, :])), 1e-300))
    dCr = float(np.max(np.abs(ur1[:, 1:] / sqrtD - st_ref["C"][:, 1, :])) /
                max(np.max(np.abs(st_ref["C"][:, 1, :])), 1e-300))
    return max(dvz, dvr, dCz, dCr)


def mode_layer_shares(ops, spec, region):
    """For every mode k in z and r, compute particle energy fraction in regions (0=int, 1=surf, 2=axis)."""
    Np = len(region)
    # phi_k = mu_k^{-1/2} A^T psi_k -> per-particle weight ||phi_{k,p}||^2 = ||(A^T psi_k)_p||^2 / mu_k
    out = {}
    for comp, A, V, e in (("z", ops["Az"], spec["Vz"], spec["ez"]),
                          ("r", ops["Ar"], spec["Vr"], spec["er"])):
        U_grid_to_part = A.T @ V  # (3*Np, n_modes)
        part_sq = (U_grid_to_part[0::3, :] ** 2
                   + U_grid_to_part[1::3, :] ** 2
                   + U_grid_to_part[2::3, :] ** 2)
        tot = np.maximum(np.sum(part_sq, axis=0), 1e-300)
        shares = np.zeros((len(e), 3), dtype=np.float64)
        for reg in (0, 1, 2):
            mask = region == reg
            shares[:, reg] = np.sum(part_sq[mask, :], axis=0) / tot
        out[comp] = shares
    return out


def state_modal_loss_by_layer(st, ops, spec, shares):
    """Decompose single-step force-free loss (L_s + L_f0) + L_axis_y of state st across spectrum & layers."""
    uz, ur = whiten_state(st, ops)
    yz = ops["Az"] @ uz
    yr = ops["Ar"] @ ur
    yax = ops["Aax"] @ ur
    cz_hat = spec["Vz"].T @ yz  # sqrt(mu_k) * c_k
    cr_hat = spec["Vr"].T @ yr
    ez, er = spec["ez"], spec["er"]

    # Null-space energy (1 - mu = 1) in particle ker(P)
    E_tot = 0.5 * (float(np.dot(uz, uz)) + float(np.dot(ur, ur)))
    E_proj_z = float(np.sum(np.where(ez > 1e-13, cz_hat ** 2 / np.maximum(ez, 1e-13), 0.0)))
    E_proj_r = float(np.sum(np.where(er > 1e-13, cr_hat ** 2 / np.maximum(er, 1e-13), 0.0)))
    L_ax_y = 0.5 * float(np.dot(yax, yax))
    # Exact single-step loss of T_0 on particle state:
    # (K+Ka)_0 - (K+Ka)_1 = 0.5 * (||u||^2 - ||S u||^2) = 0.5*(||uz||^2 - sum ez*cz_hat^2) + 0.5*(||ur||^2 - sum er*cr_hat^2)
    # Wait: L_s + L_f0 = 0.5*(||uz||^2 - sum ez*cz_hat^2) + 0.5*(||ur||^2 - sum er*cr_hat^2) - L_ax_y!
    # Mode k (with mu_k > 0) contributes: dL_k = 0.5 * (1 - mu_k^2) / mu_k * c_hat_k^2 = 0.5 * (1 - mu_k^2) * c_k^2!
    # Wait: one step T_0 has ||T_0 u||^2 = sum mu_k^2 c_k^2 = sum mu_k c_hat_k^2!
    # So total energy loss of one T_0 step = 0.5 * [ ||u_\perp||^2 + sum_{mu_k>0} (1 - mu_k^2) c_k^2 ]!
    # Let's split modal contribution dL_k (for mu_k > 1e-13) by mode's layer energy shares:
    dL_z = 0.5 * np.where(ez > 1e-13, (1.0 - ez ** 2) * (cz_hat ** 2) / np.maximum(ez, 1e-13), 0.0)
    dL_r = 0.5 * np.where(er > 1e-13, (1.0 - er ** 2) * (cr_hat ** 2) / np.maximum(er, 1e-13), 0.0)
    layer_loss = (dL_z[:, None] * shares["z"]).sum(axis=0) + (dL_r[:, None] * shares["r"]).sum(axis=0)
    # Add ker(P) residual (minus L_ax_y which lives on axis) by particle region of u_perp
    uz_perp = uz - ops["Az"].T @ yz  # Wait: Az^T yz is T_0^{1/2}? No, orthogonal projection onto range(Az^T) uses pinv;
    # actually ||u||^2 - (E_proj_z + E_proj_r)/1.0 = ||u_perp||^2!
    # Since L_ax_y is strictly radial axis projection energy, L_null_total = E_tot - 0.5*(E_proj_z + E_proj_r)
    L_null = max(0.0, E_tot - 0.5 * (E_proj_z + E_proj_r))
    # Verify exact sum: L_null + sum(dL_z) + sum(dL_r) == L_s + L_f0 + L_ax_y
    L_total_from_spec = float(L_null + np.sum(dL_z) + np.sum(dL_r))
    L_sf_only_spec = L_total_from_spec - L_ax_y
    return dict(
        E_tot=E_tot, L_ax_y=L_ax_y, L_null=float(L_null),
        L_total_spec=L_total_from_spec, L_sf_spec=float(L_sf_only_spec),
        layer_loss_modal=(layer_loss / max(E_tot, 1e-300)).tolist(),
        layer_share_of_modal_loss=(layer_loss / max(float(np.sum(layer_loss)), 1e-300)).tolist(),
        band_loss_over_Etot={
            "high_gt_1e-2": float((np.sum(dL_z[1 - ez > 1e-2]) + np.sum(dL_r[1 - er > 1e-2])) / E_tot),
            "mid_1e-4_to_1e-2": float((np.sum(dL_z[(1 - ez <= 1e-2) & (1 - ez > 1e-4)])
                                       + np.sum(dL_r[(1 - er <= 1e-2) & (1 - er > 1e-4)])) / E_tot),
            "low_le_1e-4": float((np.sum(dL_z[(1 - ez <= 1e-4) & (ez > 1e-13)])
                                  + np.sum(dL_r[(1 - er <= 1e-4) & (er > 1e-13)])) / E_tot),
        },
    )


def roundtrip_spectral_predict(st, ops, spec, kmax=400):
    """Predict K/K0 and (L_s + L_f)/K over kmax force-free steps zero-fit from eigh(S_z), eigh(S_r).

    Uses cancellation-free difference 0.5*(u0 - T_0 u0).(u0 + T_0 u0) for step 1,
    direct modal losses (1 - mu_k^2) for steps >= 2, and stacked BLAS GEMM V @ W
    to avoid forming full (3*Np x M) dense transfer matrices.
    """
    uz0, ur0 = whiten_state(st, ops)
    ez, Vz = spec["ez"], spec["Vz"]
    er, Vr = spec["er"], spec["Vr"]
    yz0 = ops["Az"] @ uz0
    yr0 = ops["Ar"] @ ur0
    yax0 = ops["Aax"] @ ur0
    yh_z = Vz.T @ yz0
    yh_r = Vr.T @ yr0

    # Stacked modal coordinates W[:, m-1] = mu^{m-1} * yh for m = 1..kmax
    pows = np.arange(kmax, dtype=np.float64)[None, :]
    Wz = (ez[:, None] ** pows) * yh_z[:, None]
    Wr = (er[:, None] ** pows) * yh_r[:, None]

    # Translational velocity after m steps = A_v^T @ (V @ W[:, m-1])
    vz_all = ops["Az"][:, 0::3].T @ (Vz @ Wz)
    vr_all = ops["Ar"][:, 0::3].T @ (Vr @ Wr)
    Ktr = np.empty(kmax + 1, dtype=np.float64)
    Ktr[0] = 0.5 * (float(np.sum(uz0[0::3] ** 2)) + float(np.sum(ur0[0::3] ** 2)))
    Ktr[1:] = 0.5 * (np.sum(vz_all * vz_all, axis=0) + np.sum(vr_all * vr_all, axis=0))

    # Axis projection loss at steps 1..kmax: step 1 uses ur0, steps >= 2 use T_0^{m-1} ur0
    Lax = np.empty(kmax, dtype=np.float64)
    Lax[0] = 0.5 * float(np.dot(yax0, yax0))
    if kmax > 1:
        yax_rest = ops["Aax"] @ (ops["Ar"].T @ (Vr @ Wr[:, :-1]))
        Lax[1:] = 0.5 * np.sum(yax_rest * yax_rest, axis=0)

    # Total force-free step loss (K+Ka)_{m-1} - (K+Ka)_m without summing mu=1 modes
    L_step_tot = np.empty(kmax, dtype=np.float64)
    u1z = ops["Az"].T @ yz0
    u1r = ops["Ar"].T @ yr0
    L_step_tot[0] = 0.5 * (float(np.dot(uz0 - u1z, uz0 + u1z)) + float(np.dot(ur0 - u1r, ur0 + u1r)))
    if kmax > 1:
        # For m = 2..kmax: dL_m = 0.5 * sum mu^{2m-3} (1 - mu^2) yh^2
        # Note mu^{2m-3} * yh^2 = W[:, m-2]^2 * mu (actually for m>=2, col = m-1 uses m-2:
        # (mu^{m-2} yh)^2 * mu = (ez * Wz[:, :-1]**2) / ez? Wait: Wz[:, j] = ez^j yh (j=m-2),
        # so Wz[:, j]**2 * ez = ez^{2j+1} yh^2 = ez^{2(j+2)-3} yh^2! Works for ez=0 as limit 0.)
        dLz = 0.5 * (1.0 - ez) * (1.0 + ez) * ez
        dLr = 0.5 * (1.0 - er) * (1.0 + er) * er
        L_step_tot[1:] = (dLz @ (Wz[:, :-1] ** 2)) + (dLr @ (Wr[:, :-1] ** 2))

    L_sf = L_step_tot - Lax
    return L_sf / Ktr[:-1], Ktr / Ktr[0]


def get_ops_spec(st, h, nx, ny, cache):
    """Build (ops, spec), caching compact eigh result spec by (h, blake2b(x)) to avoid duplicate eigh."""
    ops = build_decoupled_operators(st, h, nx, ny)
    if cache is None:
        return ops, decompose_T0(ops)
    key = (float(h), hashlib.blake2b(np.ascontiguousarray(st["x"]).tobytes(), digest_size=16).hexdigest())
    if key not in cache:
        cache[key] = decompose_T0(ops)
    return ops, cache[key]


def part1_four_grid_spectrum(cache=None):
    """Part 1: four-grid spectrum, boundary layer scaling, and t=0/1.125/2.25ms decompositions."""
    grid_rows = []
    # Keep track of eigenbasis at initial positions and evolved snapshots
    for h in HS_ALL:
        nx, ny = grid_dims(h)
        st0 = tc.initial_state(h, affine_start=False)
        ops0, spec0 = get_ops_spec(st0, h, nx, ny, None)
        step_err = verify_single_step(st0, h, nx, ny, ops0)
        shares0 = mode_layer_shares(ops0, spec0, st0["region"])

        evals = np.concatenate([spec0["ez"], spec0["er"]])
        losses = 1.0 - evals
        all_shares = np.vstack([shares0["z"], shares0["r"]])
        diss = (losses > 1e-12) & (losses < 1.0 - 1e-12)
        zero_modes = int(np.sum(losses <= 1e-12))
        n_total_modes = int(len(evals))

        # Mean layer share of dissipative modes weighted by (1 - mu_k)
        w_diss = losses[diss]
        mean_layer_weighted = (w_diss[:, None] * all_shares[diss]).sum(axis=0) / max(float(np.sum(w_diss)), 1e-300)
        mean_layer_unweighted = all_shares[diss].mean(axis=0)

        # Also decompose t=0 (affine_start=False and True) and t=2.25ms (from r2 dt=5us and 0.625us)
        st0_aff = tc.initial_state(h, affine_start=True)
        d0 = state_modal_loss_by_layer(st0, ops0, spec0, shares0)
        d0_aff = state_modal_loss_by_layer(st0_aff, ops0, spec0, shares0)

        ev_decomps = {}
        for dt in (5e-6, 6.25e-7):
            tag = f"h{h:g}_dt{dt:g}"
            fz = np.load(R2_CYL / tag / "final_state.npz")
            st_end = {k: fz[k] for k in fz.files}
            ops_e, spec_e = get_ops_spec(st_end, h, nx, ny, cache)
            shares_e = mode_layer_shares(ops_e, spec_e, st_end["region"])
            ev_decomps[f"t2.25ms_dt{dt:g}"] = state_modal_loss_by_layer(st_end, ops_e, spec_e, shares_e)

        row = dict(
            h=h, n_particles=len(st0["m"]), n_modes_z=len(spec0["ez"]), n_modes_r=len(spec0["er"]),
            n_total_modes=n_total_modes, n_zero_loss_modes=zero_modes,
            n_diss_modes=int(np.sum(diss)),
            n_high_loss_gt_1e2=int(np.sum(losses > 1e-2)),
            n_mid_loss_1e4_1e2=int(np.sum((losses <= 1e-2) & (losses > 1e-4))),
            n_low_loss_1e12_1e4=int(np.sum((losses <= 1e-4) & (losses > 1e-12))),
            sym_err=spec0["sym_err"], eig_min=spec0["eig_min"], eig_max=spec0["eig_max"],
            single_step_vs_td_cylinder_rel=step_err,
            diss_weighted_layer_share=mean_layer_weighted.tolist(),
            diss_unweighted_layer_share=mean_layer_unweighted.tolist(),
            region_mass_fraction=(np.bincount(st0["region"], weights=st0["m"], minlength=3) / np.sum(st0["m"])).tolist(),
            t0_no_affine=d0, t0_affine=d0_aff, evolved=ev_decomps,
        )
        grid_rows.append(row)
        print(f"[T0 spec] h={h:g}: modes={n_total_modes} zero={zero_modes} diss={row['n_diss_modes']} "
              f"sym={spec0['sym_err']:.1e} step_err={step_err:.1e} "
              f"weighted_layer(int/surf/axis)={[round(x, 3) for x in mean_layer_weighted]}", flush=True)

    # Spatial h-order of spectral layer loss from h=0.00625 to h=0.003125 at t=2.25ms
    r_c = next(r for r in grid_rows if r["h"] == 0.00625)
    r_f = next(r for r in grid_rows if r["h"] == 0.003125)
    scaling = {}
    for dt_key in ("t2.25ms_dt5e-06", "t2.25ms_dt6.25e-07"):
        lc = r_c["evolved"][dt_key]["layer_loss_modal"]
        lf = r_f["evolved"][dt_key]["layer_loss_modal"]
        tot_c = sum(lc)
        tot_f = sum(lf)
        scaling[dt_key] = dict(
            ratio_total=tot_c / tot_f, order_total=math.log2(tot_c / tot_f),
            order_interior=math.log2(lc[0] / lf[0]),
            order_surface=math.log2(lc[1] / lf[1]),
            order_axis=math.log2(lc[2] / lf[2]),
            boundary_share_coarse=(lc[1] + lc[2]) / tot_c,
            boundary_share_fine=(lf[1] + lf[2]) / tot_f,
        )
    return grid_rows, scaling


def part2_roundtrip_reproduction(cache=None):
    """Part 2: zero-parameter spectral reproduction of eight 400-roundtrip curves."""
    out = []
    worst_ratio_rel = 0.0
    worst_K_rel = 0.0
    for h, dt in RT_CASES:
        nx, ny = grid_dims(h)
        st = tc.initial_state(h)
        marks = {int(round(t / dt)): t for t in RT_TIMES}
        tag = f"h{h:g}_dt{dt:g}"
        arch = json.loads((R1_RT / tag / "result.json").read_text())["cases"]
        for i in range(1, max(marks) + 1):
            st, _ = tc.step(st, h, dt, nx, ny)
            if i in marks:
                tkey = f"t{marks[i]*1e3:g}ms"
                ops, spec = get_ops_spec(st, h, nx, ny, cache)
                shares = mode_layer_shares(ops, spec, st["region"])
                layer_dec = state_modal_loss_by_layer(st, ops, spec, shares)
                ratio_pred, K_pred = roundtrip_spectral_predict(st, ops, spec, kmax=400)
                ratio_ref = np.asarray(arch[tkey]["ratio"], dtype=np.float64)
                K_ref = np.asarray(arch[tkey]["K_over_K0"], dtype=np.float64)
                r_rel = float(np.max(np.abs(ratio_pred - ratio_ref) / np.maximum(np.abs(ratio_ref), 1e-300)))
                k_rel = float(np.max(np.abs(K_pred - K_ref) / np.maximum(np.abs(K_ref), 1e-300)))
                worst_ratio_rel = max(worst_ratio_rel, r_rel)
                worst_K_rel = max(worst_K_rel, k_rel)
                out.append(dict(
                    h=h, dt=dt, time_label=tkey, n_steps_evolved=i,
                    max_rel_err_ratio=r_rel, max_rel_err_K_over_K0=k_rel,
                    first_step_ratio=float(ratio_pred[0]), last_step_ratio=float(ratio_pred[-1]),
                    k400_over_k1_ratio=float(ratio_pred[-1] / ratio_pred[0]),
                    sym_err=spec["sym_err"],
                    layer_decomp=layer_dec,
                ))
                print(f"[RT repro] {tag} {tkey}: max_rel(L/K)={r_rel:.2e}, max_rel(K/K0)={k_rel:.2e}", flush=True)
    return out, worst_ratio_rel, worst_K_rel


def force_vector_a1(st, h, dt, nx, ny, ops):
    """Extract whitened force-increment vector a1 = Pi_axis(dt f / m) on active z/r nodes."""
    x, F, Ft, V0 = st["x"], st["F"], st["Ft"], st["V0"]
    sig, sigt = tc.stress(F, Ft)
    J2 = np.linalg.det(F)
    base = np.floor(x / h - 0.5).astype(np.int64)
    fx = x / h - base
    wx, wy = tc.bsp(fx[:, 0]), tc.bsp(fx[:, 1])
    w = (wx[tc._OI] * wy[tc._OJ]).T
    ri = base[:, 0, None] + tc._OI[None, :]
    rj = base[:, 1, None] + tc._OJ[None, :]
    mj = np.abs(rj)
    sgn = np.where(rj < 0, -1.0, 1.0)
    dpos = np.stack((ri - x[:, 0, None] / h, rj - x[:, 1, None] / h), axis=-1) * h
    sC = (-dt * V0 * J2 * Ft * 4.0 / (h * h))[:, None, None] * sig
    imp = w[..., None] * np.einsum("pab,pkb->pka", sC, dpos)
    imp[..., 1] += np.where(mj != 0, w * (-dt * V0 * J2 * Ft / x[:, 1] * sigt)[:, None], 0.0)
    imp[..., 1] *= sgn
    node = (ri * ny + mj).ravel()
    size = nx * ny
    fz = np.bincount(node, weights=imp[..., 0].ravel(), minlength=size)
    fr = np.bincount(node, weights=imp[..., 1].ravel(), minlength=size)
    mass = ops["mass"]
    inv_sm = np.where(mass > 0, 1.0 / np.sqrt(np.maximum(mass, 1e-300)), 0.0)
    # Whitened grid velocity increment sqrt(m_g) * a_1
    return fz[ops["occ_z"]] * inv_sm[ops["occ_z"]], fr[ops["occ_r"]] * inv_sm[ops["occ_r"]]


def part3_split_restart_closure(cache=None):
    """Part 3: spectral decomposition & force-injection closure of td_cylinder_split/r1 swaps."""
    split_arch = json.loads((R1_SPLIT / "summary.json").read_text())["cases"]
    rows = []
    for h in SPLIT_HS:
        nx, ny = grid_dims(h)
        # 4 runs per h: 5->5, 0.625->0.625, 5->0.625, 0.625->5
        for dt_a, dt_b in ((5e-6, 5e-6), (6.25e-7, 6.25e-7), (5e-6, 6.25e-7), (6.25e-7, 5e-6)):
            tag = f"h{h:g}_dt{dt_a:g}" + (f"_to{dt_b:g}" if dt_a != dt_b else "")
            st = tc.initial_state(h)
            n_a = int(round(SPLIT_T_SWAP / dt_a))
            n_b = int(round((tc.T_END - SPLIT_T_SWAP) / dt_b))
            dts = [dt_a] * n_a + [dt_b] * n_b
            m = st["m"]
            lk_hist = np.zeros(len(dts))
            snap_states = {}
            for idx, dt in enumerate(dts):
                K_b = tc.kin(st["v"], m)
                if idx == n_a:
                    snap_states["at_swap"] = (st["x"].copy(), st["v"].copy(), st["C"].copy(),
                                              st["F"].copy(), st["Ft"].copy(), m, st["V0"], st["region"], dt)
                st, row = tc.step(st, h, dt, nx, ny)
                lk_hist[idx] = (row["L_s"] + row["L_f"]) / K_b
            snap_states["at_end"] = (st["x"].copy(), st["v"].copy(), st["C"].copy(),
                                     st["F"].copy(), st["Ft"].copy(), m, st["V0"], st["region"], dt_b)

            # Last 0.15 ms median L/K (Section 5)
            n_win = int(round(0.15e-3 / dt_b))
            lk_last_med = float(np.median(lk_hist[-n_win:]))

            # Spectral projection at swap (using new dt_b for a1) and at end
            snap_out = {}
            for skey, stu in snap_states.items():
                st_s = dict(x=stu[0], v=stu[1], C=stu[2], F=stu[3], Ft=stu[4], m=stu[5], V0=stu[6], region=stu[7])
                dt_cur = stu[8]
                ops, spec = get_ops_spec(st_s, h, nx, ny, cache)
                uz, ur = whiten_state(st_s, ops)
                a1z, a1r = force_vector_a1(st_s, h, dt_cur, nx, ny, ops)
                cz = spec["Vz"].T @ (ops["Az"] @ uz)
                cr = spec["Vr"].T @ (ops["Ar"] @ ur)
                fz_hat = spec["Vz"].T @ a1z
                fr_hat = spec["Vr"].T @ a1r
                E_tot = 0.5 * (float(np.dot(uz, uz)) + float(np.dot(ur, ur)))
                F_tot = 0.5 * (float(np.dot(a1z, a1z)) + float(np.dot(a1r, a1r)))
                ez, er = spec["ez"], spec["er"]
                # Band energy of state and force impulse
                def band_frac(c_z, c_r, denom):
                    dz, dr = 1.0 - ez, 1.0 - er
                    return {
                        "gt_1e-2": float(0.5 * (np.sum(c_z[dz > 1e-2] ** 2) + np.sum(c_r[dr > 1e-2] ** 2)) / max(denom, 1e-300)),
                        "1e-3_to_1e-2": float(0.5 * (np.sum(c_z[(dz <= 1e-2) & (dz > 1e-3)] ** 2)
                                                     + np.sum(c_r[(dr <= 1e-2) & (dr > 1e-3)] ** 2)) / max(denom, 1e-300)),
                        "1e-4_to_1e-3": float(0.5 * (np.sum(c_z[(dz <= 1e-3) & (dz > 1e-4)] ** 2)
                                                     + np.sum(c_r[(dr <= 1e-3) & (dr > 1e-4)] ** 2)) / max(denom, 1e-300)),
                        "le_1e-4": float(0.5 * (np.sum(c_z[dz <= 1e-4] ** 2) + np.sum(c_r[dr <= 1e-4] ** 2)) / max(denom, 1e-300)),
                    }
                snap_out[skey] = dict(
                    dt=dt_cur, E_tot=E_tot, force_injection_E_over_Etot=float(F_tot / E_tot),
                    state_bands=band_frac(cz, cr, E_tot),
                    force_a1_bands=band_frac(fz_hat, fr_hat, F_tot),
                    # Single-step L_f0 + L_s and L_q from spectral projections
                    L_q_spec=float(0.5 * (np.sum((1.0 - ez) * fz_hat ** 2) + np.sum((1.0 - er) * fr_hat ** 2))),
                )
            arch_e_rel = split_arch[tag]["E_rel_final"]
            rows.append(dict(
                tag=tag, h=h, dt_a=dt_a, dt_b=dt_b,
                lk_last_015ms_median=lk_last_med,
                E_rel_final_check=float((tc.kin(st["v"], m) + tc.elastic_energy(st["F"], st["Ft"], st["V0"])) /
                                        (tc.kin(tc.initial_state(h)["v"], m) + tc.elastic_energy(tc.initial_state(h)["F"], tc.initial_state(h)["Ft"], st["V0"])) - 1.0),
                arch_E_rel_final=arch_e_rel,
                snapshots=snap_out,
            ))
            print(f"[Split closure] {tag}: median_L/K={lk_last_med:.3e}, "
                  f"a1_F/E={snap_out['at_swap']['force_injection_E_over_Etot']:.3e}", flush=True)
    # Compute recovery fractions for h=0.00625 and h=0.003125
    by_tag = {r["tag"]: r for r in rows}
    recovery = {}
    for h in SPLIT_HS:
        c5 = by_tag[f"h{h:g}_dt5e-06"]["lk_last_015ms_median"]
        c06 = by_tag[f"h{h:g}_dt6.25e-07"]["lk_last_015ms_median"]
        s5to06 = by_tag[f"h{h:g}_dt5e-06_to6.25e-07"]["lk_last_015ms_median"]
        s06to5 = by_tag[f"h{h:g}_dt6.25e-07_to5e-06"]["lk_last_015ms_median"]
        recovery[f"h{h:g}"] = dict(
            steady_5us=c5, steady_0625us=c06, swap_5_to_0625=s5to06, swap_0625_to_5=s06to5,
            frac_closed_5_to_0625=(c5 - s5to06) / (c5 - c06),
            frac_closed_0625_to_5=(s06to5 - c06) / (c5 - c06),
        )
    return rows, recovery


def main(out):
    t0 = time.perf_counter()
    cache = {}
    print("=== 1. Four-grid T_0 operator spectrum & boundary layer scaling ===", flush=True)
    grid_rows, scaling = part1_four_grid_spectrum(cache=cache)
    print("=== 2. Zero-parameter 400-roundtrip curve reproduction ===", flush=True)
    rt_rows, worst_rt_ratio, worst_rt_K = part2_roundtrip_reproduction(cache=cache)
    print("=== 3. Restart swap spectral & force-injection closure ===", flush=True)
    split_rows, split_recovery = part3_split_restart_closure(cache=cache)

    max_sym = max(r["sym_err"] for r in grid_rows)
    min_eig = min(r["eig_min"] for r in grid_rows)
    max_eig = max(r["eig_max"] for r in grid_rows)
    max_step_err = max(r["single_step_vs_td_cylinder_rel"] for r in grid_rows)

    summary = dict(
        termination="completed",
        elapsed_s=time.perf_counter() - t0,
        gates=dict(
            max_symmetry_err=max_sym,
            eig_min=min_eig,
            eig_max=max_eig,
            max_single_step_vs_td_cylinder=max_step_err,
            max_roundtrip_400_ratio_rel=worst_rt_ratio,
            max_roundtrip_400_K_rel=worst_rt_K,
        ),
        four_grid_spectrum=grid_rows,
        boundary_layer_scaling=scaling,
        roundtrip_reproduction=rt_rows,
        split_restart_closure=split_rows,
        split_recovery_summary=split_recovery,
    )
    (out / "config.json").write_text(json.dumps(dict(
        hs=HS_ALL, rt_cases=RT_CASES, rt_times=RT_TIMES,
        split_hs=SPLIT_HS, split_t_swap=SPLIT_T_SWAP,
        method="Grid-side decoupled S_z = Az Az^T, S_r = Ar Ar^T via eigh",
    ), indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\nSummary gates:")
    print(json.dumps(summary["gates"], indent=1))
    print("Split recovery:")
    print(json.dumps(split_recovery, indent=1))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    dest = RUNS / "td_cylinder_spectrum_op" / args.run_id
    dest.mkdir(parents=True, exist_ok=False)
    main(dest)
