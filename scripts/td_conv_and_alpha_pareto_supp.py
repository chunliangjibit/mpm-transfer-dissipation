"""Four-grid axisymmetric cylinder h-convergence and continuous alpha sweep:
1A. 4-grid axisymmetric cylinder spatial h-convergence (h in {25, 12.5, 6.25, 3.125} mm)
    with analytic C_p(0) = grad v0 across fixed-Cr (dt = {5, 2.5, 1.25, 0.625} us)
    and fixed small-dt (0.625 us) paths for PIC, FLIP-0.99, APIC, AFLIP-0.99, AFLIP-0.999
    against the refined n=128 Q4 finite-element benchmark.
1B. Finite-amplitude cell-crossing continuous alpha in [0, 1] Pareto sweep
    at h = 6.25 mm, dt = 1.25 us, A in {25, 35} m/s across 9 values:
    {0.0, 0.5, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0}, plus subgrid/resolvable
    velocity error projection on P2G-G2P grid subspace.

Strictly read-only reuse of td_cylinder, td_cylinder_cell_crossing, q4_ref_check,
and Q4 references. Outputs written only to runs/td_conv_alpha_pareto_supp_20261219/.
"""
import concurrent.futures
import json
import math
import os
import pathlib
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
RUNS = PKG_ROOT / "runs"
OUT_DIR = RUNS / "td_conv_alpha_pareto_supp_20261219"
REF_N128 = RUNS / "q4_ref_refined/r1/q4_n128_fields.npz"
CC_R1 = RUNS / "td_cylinder_cell_crossing/r1"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import q4_ref_check as qrc  # noqa: E402
import td_cylinder as tc  # noqa: E402


def step_general(st, h, dt, nx, ny, alpha, use_c, advection="particle"):
    """One quadratic B-spline UL MLS-MPM axisymmetric USL step for arbitrary alpha in [0, 1]."""
    x, v, C, F, Ft, m, V0, region = (
        st["x"], st["v"], st["C"], st["F"], st["Ft"], st["m"], st["V0"], st["region"]
    )
    n_p = len(m)
    D = h * h / 4.0

    sig, sigt = tc.stress(F, Ft)
    J2 = np.linalg.det(F)
    base = np.floor(x / h - 0.5).astype(np.int64)
    fx = x / h - base
    wx, wy = tc.bsp(fx[:, 0]), tc.bsp(fx[:, 1])
    w = (wx[tc._OI] * wy[tc._OJ]).T
    ri = base[:, 0, None] + tc._OI[None, :]
    rj = base[:, 1, None] + tc._OJ[None, :]
    mirror = rj < 0
    mj = np.abs(rj)
    if ri.min() < 1 or ri.max() >= nx - 1 or mj.max() >= ny - 1:
        raise RuntimeError(f"support reached the grid edge: ri=[{ri.min()},{ri.max()}], mj={mj.max()}")

    dpos = np.stack((ri - x[:, 0, None] / h, rj - x[:, 1, None] / h), axis=-1) * h
    if use_c:
        pred = v[:, None, :] + np.einsum("pab,pkb->pka", C, dpos)
    else:
        pred = np.broadcast_to(v[:, None, :], (n_p, 9, 2)).copy()

    sC = (-dt * V0 * J2 * Ft * 4.0 / (h * h))[:, None, None] * sig
    imp = w[..., None] * np.einsum("pab,pkb->pka", sC, dpos)
    hoop = np.where(mj != 0, w * (-dt * V0 * J2 * Ft / x[:, 1] * sigt)[:, None], 0.0)
    imp[..., 1] += hoop

    sgn = np.where(mirror, -1.0, 1.0)
    pred_node = pred.copy()
    pred_node[..., 1] *= sgn
    imp[..., 1] *= sgn

    node = (ri * ny + mj).ravel()
    size = nx * ny
    wm = (w * m[:, None]).ravel()
    mass = tc._scatter(node, wm, size)
    mom = np.stack([tc._scatter(node, wm * pred_node[..., c].ravel(), size) for c in range(2)], axis=1)
    force = np.stack([tc._scatter(node, imp[..., c].ravel(), size) for c in range(2)], axis=1)
    occ = mass > 0
    y = np.zeros_like(mom)
    y[occ] = mom[occ] / mass[occ, None]
    a_pre = y.copy()
    a_pre[occ] += force[occ] / mass[occ, None]

    W = 0.5 * float(np.sum((y + a_pre) * force))
    axis = np.arange(nx) * ny
    W_axis = 0.5 * float(np.sum((y[axis, 1] + a_pre[axis, 1]) * force[axis, 1]))
    L_axis_y = 0.5 * float(np.sum(mass[axis] * y[axis, 1] ** 2))
    L_axis = 0.5 * float(np.sum(mass[axis] * a_pre[axis, 1] ** 2))

    y_proj = y.copy()
    y_proj[axis, 1] = 0.0
    a = a_pre.copy()
    a[axis, 1] = 0.0

    yp_grid = y[node].reshape(n_p, 9, 2)
    gv_a = a[node].reshape(n_p, 9, 2)
    gv_a[..., 1] *= sgn
    gv_yp = y_proj[node].reshape(n_p, 9, 2)
    gv_yp[..., 1] *= sgn

    wsum = w.sum(1)
    a_bar = np.einsum("pk,pka->pa", w, gv_a) / wsum[:, None]
    y_bar_p = np.einsum("pk,pka->pa", w, gv_yp) / wsum[:, None]
    da_bar = a_bar - y_bar_p

    dsum = np.einsum("pk,pka->pa", w, dpos)
    mom2 = np.einsum("pk,pka,pkb->pab", w, dpos, dpos)
    cen = mom2 - np.einsum("pa,pb->pab", dsum, dsum) / wsum[:, None, None]
    inv_cen = np.linalg.inv(cen)
    grad_a = (np.einsum("pk,pka,pkb->pab", w, gv_a, dpos) - np.einsum("pa,pb->pab", a_bar, dsum)) @ inv_cen

    Ls_full = 0.5 * float(np.sum(w * m[:, None] * np.sum((pred_node - yp_grid) ** 2, axis=-1)))
    res_a = (gv_a - a_bar[:, None, :] - np.einsum("pab,pkb->pka", grad_a, dpos)) if use_c else (gv_a - a_bar[:, None, :])
    Lf_full = 0.5 * float(np.sum(w * m[:, None] * np.sum(res_a * res_a, axis=-1)))

    Ka0 = tc.kin_aff(C, m, D) if use_c else 0.0
    if alpha == 0.0:
        v_new = a_bar
        C_new = grad_a if use_c else C
        D_tr_s, D_tr_f = Ls_full, Lf_full
        D_inc, D_blend, D_aff_reset = 0.0, 0.0, 0.0
        D_axis = L_axis
    else:
        v_new = alpha * (v + da_bar) + (1.0 - alpha) * a_bar
        C_new = grad_a if use_c else C
        D_tr_s = (1.0 - alpha) * Ls_full
        D_tr_f = (1.0 - alpha) * Lf_full
        D_blend = alpha * (1.0 - alpha) * tc.kin(v - y_bar_p, m)
        D_axis = W_axis + (1.0 - alpha) * L_axis_y
        if use_c:
            grad_yp = (np.einsum("pk,pka,pkb->pab", w, gv_yp, dpos)
                       - np.einsum("pa,pb->pab", y_bar_p, dsum)) @ inv_cen
            grad_da = grad_a - grad_yp
            inc_res = (gv_a - gv_yp) - da_bar[:, None, :] - np.einsum("pab,pkb->pka", grad_da, dpos)
            D_inc = alpha * 0.5 * float(np.sum(w * m[:, None] * np.sum(inc_res * inc_res, axis=-1)))
            D_aff_reset = alpha * (
                (Ka0 - tc.kin_aff(grad_yp, m, D))
                - D * float(np.sum(m[:, None, None] * (grad_yp - C) * grad_da))
            )
        else:
            inc_res = (gv_a - gv_yp) - da_bar[:, None, :]
            D_inc = alpha * 0.5 * float(np.sum(w * m[:, None] * np.sum(inc_res * inc_res, axis=-1)))
            D_aff_reset = 0.0

    x_new = x + dt * (a_bar if advection == "grid" else v_new)
    if np.min(x_new[:, 1]) <= 1e-6 * h:
        raise RuntimeError(f"particle reached the axis: min r = {np.min(x_new[:, 1]):.3e}")
    F_new = (np.eye(2) + dt * grad_a) @ F
    sv = np.linalg.svd(F_new, compute_uv=False)
    Ft_new = Ft * x_new[:, 1] / x[:, 1]
    if sv.min() <= 0.12 or sv.max() >= 4.0 or Ft_new.min() <= 0.15 or Ft_new.max() >= 8.0:
        raise RuntimeError(f"SVD/hoop bound triggered: sv=[{sv.min():.3f},{sv.max():.3f}], Ft=[{Ft_new.min():.3f},{Ft_new.max():.3f}]")

    new = dict(x=x_new, v=v_new, C=C_new, F=F_new, Ft=Ft_new, m=m, V0=V0, region=region)
    row = dict(
        W=W, L_s=D_tr_s, L_f=D_tr_f, D_inc=D_inc, D_blend=D_blend, D_aff_reset=D_aff_reset, D_axis=D_axis,
        min_sv=float(sv.min()), max_sv=float(sv.max()),
        min_J_lb=float(sv[:, 0].min() if sv.ndim > 1 else sv.min()),
        J_min=float(np.min(np.linalg.det(F_new) * Ft_new)),
    )
    return new, row


def grid_error_split(x, dv, h, nx, ny, V0):
    """Decompose velocity error dv = v - v_ref into grid-resolvable (P2G->G2P) vs subgrid particle modes."""
    base = np.floor(x / h - 0.5).astype(np.int64)
    fx = x / h - base
    wx, wy = tc.bsp(fx[:, 0]), tc.bsp(fx[:, 1])
    w = (wx[tc._OI] * wy[tc._OJ]).T
    ri = base[:, 0, None] + tc._OI[None, :]
    rj = base[:, 1, None] + tc._OJ[None, :]
    mirror = rj < 0
    mj = np.abs(rj)
    sgn = np.where(mirror, -1.0, 1.0)
    node = (ri * ny + mj).ravel()
    size = nx * ny
    wv = (w * V0[:, None]).ravel()
    wmass = tc._scatter(node, wv, size)
    dv_n = dv[:, None, :] * w[..., None] * V0[:, None, None]
    dv_n[..., 1] *= sgn
    mom = np.stack([tc._scatter(node, dv_n[..., c].ravel(), size) for c in range(2)], axis=1)
    y = np.zeros_like(mom)
    occ = wmass > 0
    y[occ] = mom[occ] / wmass[occ, None]
    axis = np.arange(nx) * ny
    y[axis, 1] = 0.0
    gv = y[node].reshape(len(V0), 9, 2)
    gv[..., 1] *= sgn
    dv_grid = np.einsum("pk,pka->pa", w, gv)
    dv_sub = dv - dv_grid
    err_tot = tc.werr(dv, np.zeros_like(dv), V0)
    err_grid = tc.werr(dv_grid, np.zeros_like(dv), V0)
    err_sub = tc.werr(dv_sub, np.zeros_like(dv), V0)
    sub_energy_frac = float(np.sum(V0 * np.sum(dv_sub * dv_sub, axis=1)) /
                            max(np.sum(V0 * np.sum(dv * dv, axis=1)), 1e-300))
    return err_tot, err_grid, err_sub, sub_energy_frac


def ker_pv_projection(x, dv, h, nx, ny, m, V0, rcond=1e-11):
    """Orthogonal SVD projection onto velocity-scatter nullspace ker(P_v(x)) at final particle positions x."""
    n_p = len(m)
    base = np.floor(x / h - 0.5).astype(np.int64)
    fx = x / h - base
    wx, wy = tc.bsp(fx[:, 0]), tc.bsp(fx[:, 1])
    w = (wx[tc._OI] * wy[tc._OJ]).T
    ri = base[:, 0, None] + tc._OI[None, :]
    rj = base[:, 1, None] + tc._OJ[None, :]
    mirror = rj < 0
    mj = np.abs(rj)
    sgn = np.where(mirror, -1.0, 1.0)
    node = (ri * ny + mj).ravel()
    size = nx * ny
    wm = (w * m[:, None]).ravel()
    mass = tc._scatter(node, wm, size)
    is_axis = (np.arange(size) % ny) == 0
    occ_z = np.flatnonzero(mass > 0)
    occ_r = np.flatnonzero((mass > 0) & (~is_axis))
    inv_sm = np.where(mass > 0, 1.0 / np.sqrt(np.maximum(mass, 1e-300)), 0.0)
    smp = np.sqrt(m)
    p_all = np.repeat(np.arange(n_p), 9)
    k_all = np.tile(np.arange(9), n_p)

    m_tot = float(np.sum(m))
    e_wt = dv * np.sqrt(m / m_tot)[:, None]
    g_null = np.zeros_like(e_wt)
    res_comps = []
    for comp, node_list, sgn_mat in ((0, occ_z, np.ones_like(sgn)), (1, occ_r, sgn)):
        mp_idx = np.full(size, -1, dtype=np.int64)
        mp_idx[node_list] = np.arange(len(node_list))
        tgt = mp_idx[node]
        keep = tgt >= 0
        pi, ki, rows = p_all[keep], k_all[keep], tgt[keep]
        fac = smp[pi] * inv_sm[node[keep]] * w[pi, ki] * sgn_mat[pi, ki]
        Pv = np.zeros((len(node_list), n_p), dtype=np.float64)
        np.add.at(Pv, (rows, pi), fac)
        y_ls = np.linalg.lstsq(Pv.T, e_wt[:, comp], rcond=rcond)[0]
        g_null[:, comp] = e_wt[:, comp] - Pv.T @ y_ls
        res_comps.append(float(np.linalg.norm(Pv @ g_null[:, comp])))

    v_err_ker_pv = float(np.linalg.norm(g_null))
    ker_pv_res = float(math.hypot(res_comps[0], res_comps[1]))
    return v_err_ker_pv, ker_pv_res


def _run_conv_worker(args):
    h, dt, label, alpha, use_c = args
    st = tc.initial_state(h, affine_start=use_c)
    nsteps = int(round(tc.T_END / dt))
    assert np.isclose(nsteps * dt, tc.T_END)
    nx = int(np.ceil(0.4 / h)) + 1
    ny = int(np.ceil(0.2 / h)) + 1
    D = h * h / 4.0

    x0, m, V0 = st["x"].copy(), st["m"], st["V0"]
    times, uref, vref = qrc.reference_from(REF_N128, np.column_stack((x0[:, 0] - tc.X0, x0[:, 1])))
    u_ref_end = tc.interp_ref(times, uref, tc.T_END)
    v_ref_end = tc.interp_ref(times, vref, tc.T_END)

    K = tc.kin(st["v"], m)
    Ka = tc.kin_aff(st["C"], m, D) if use_c else 0.0
    U = tc.elastic_energy(st["F"], st["Ft"], V0)
    E0 = K + U
    max_id_e0 = 0.0
    cum = {k: 0.0 for k in ("L_s", "L_f", "D_inc", "D_blend", "D_aff_reset", "D_axis", "W")}
    dKa_tot = 0.0
    R_WU_tot = 0.0

    t0 = time.perf_counter()
    for _ in range(nsteps):
        v0, C0 = st["v"], st["C"]
        st, row = step_general(st, h, dt, nx, ny, alpha, use_c)
        K1 = tc.kin(st["v"], m)
        Ka1 = tc.kin_aff(st["C"], m, D) if use_c else 0.0
        U1 = tc.elastic_energy(st["F"], st["Ft"], V0)
        dK = 0.5 * float(np.sum(m[:, None] * (st["v"] - v0) * (st["v"] + v0)))
        dKa = (0.5 * D * float(np.sum(m[:, None, None] * (st["C"] - C0) * (st["C"] + C0)))) if use_c else 0.0
        rhs = (row["W"] - row["L_s"] - row["L_f"] - row["D_inc"]
               - row["D_blend"] - row["D_aff_reset"] - row["D_axis"])
        max_id_e0 = max(max_id_e0, abs((dK + dKa) - rhs) / E0)
        for k in cum:
            cum[k] += row[k]
        dKa_tot += (Ka1 - Ka)
        R_WU_tot += row["W"] + (U1 - U)
        K, Ka, U = K1, Ka1, U1
    elapsed = time.perf_counter() - t0

    v_err = tc.werr(st["v"], v_ref_end, V0)
    u_err = tc.werr(st["x"] - x0, u_ref_end, V0)
    E_rel = (K + U - E0) / E0
    tag = f"{label}_h{h:g}_dt{dt:g}"
    return tag, dict(
        tag=tag, scheme=label, alpha=alpha, use_c=use_c, h=h, dt=dt, steps=nsteps,
        n_particles=len(m), E0=E0, E_rel=E_rel, v_err=v_err, u_err=u_err,
        max_id_e0=max_id_e0, elapsed_s=elapsed,
        cum_over_E0={k: v_ / E0 for k, v_ in cum.items()},
        dKa_over_E0=dKa_tot / E0, R_WU_over_E0=R_WU_tot / E0,
        status="completed",
    )


def _run_pareto_worker(args):
    if len(args) == 2:
        amp, alpha = args
        advection = "particle"
    else:
        amp, alpha, advection = args
    h = 0.00625
    dt = 1.25e-6
    nsteps = int(round(tc.T_END / dt))
    assert np.isclose(nsteps * dt, tc.T_END)
    nx = int(np.ceil(0.4 / h)) + 1
    ny = int(np.ceil(0.2 / h)) + 1
    D = h * h / 4.0

    st = tc.initial_state(h, affine_start=True)
    scale = amp / tc.AMP
    st["v"] *= scale
    st["C"] *= scale
    x0, m, V0 = st["x"].copy(), st["m"], st["V0"]

    ref_npz = CC_R1 / f"q4_n64_amp{amp:g}_fields.npz"
    times, uref, vref = qrc.reference_from(ref_npz, np.column_stack((x0[:, 0] - tc.X0, x0[:, 1])))
    u_ref_end = tc.interp_ref(times, uref, tc.T_END)
    v_ref_end = tc.interp_ref(times, vref, tc.T_END)

    K = tc.kin(st["v"], m)
    Ka = tc.kin_aff(st["C"], m, D)
    U = tc.elastic_energy(st["F"], st["Ft"], V0)
    E0 = K + U
    max_id_e0 = 0.0
    min_J = 1.0
    cum = {k: 0.0 for k in ("L_s", "L_f", "D_inc", "D_blend", "D_aff_reset", "D_axis", "W")}
    dKa_tot = 0.0
    R_WU_tot = 0.0
    t0 = time.perf_counter()
    status = "completed"
    err_msg = None
    step_done = 0

    for i in range(1, nsteps + 1):
        v0, C0 = st["v"], st["C"]
        try:
            st, row = step_general(st, h, dt, nx, ny, alpha, use_c=True, advection=advection)
        except Exception as exc:
            status = "aborted"
            err_msg = str(exc)
            break
        step_done = i
        min_J = min(min_J, row["J_min"])
        K1 = tc.kin(st["v"], m)
        Ka1 = tc.kin_aff(st["C"], m, D)
        U1 = tc.elastic_energy(st["F"], st["Ft"], V0)
        dK = 0.5 * float(np.sum(m[:, None] * (st["v"] - v0) * (st["v"] + v0)))
        dKa = 0.5 * D * float(np.sum(m[:, None, None] * (st["C"] - C0) * (st["C"] + C0)))
        rhs = (row["W"] - row["L_s"] - row["L_f"] - row["D_inc"]
               - row["D_blend"] - row["D_aff_reset"] - row["D_axis"])
        max_id_e0 = max(max_id_e0, abs((dK + dKa) - rhs) / E0)
        for k in cum:
            cum[k] += row[k]
        dKa_tot += (Ka1 - Ka)
        R_WU_tot += row["W"] + (U1 - U)
        K, Ka, U = K1, Ka1, U1
    elapsed = time.perf_counter() - t0

    tag = f"amp{amp:g}_alpha{alpha:g}"
    if status == "completed":
        u_err = tc.werr(st["x"] - x0, u_ref_end, V0)
        dv_end = st["v"] - v_ref_end
        v_err, v_err_grid, v_err_sub, sub_frac = grid_error_split(st["x"], dv_end, h, nx, ny, V0)
        rcond_pv = 1e-11
        v_err_ker_pv, ker_pv_res = ker_pv_projection(st["x"], dv_end, h, nx, ny, m, V0, rcond=rcond_pv)
        ker_pv_frac_sub = (v_err_ker_pv / v_err_sub) ** 2
        ker_pv_frac_tot = (v_err_ker_pv / v_err) ** 2
        E_rel = (K + U - E0) / E0
        max_disp_h = float(np.max(np.linalg.norm(st["x"] - x0, axis=1)) / h)
    else:
        u_err = float("nan")
        v_err = v_err_grid = v_err_sub = sub_frac = float("nan")
        rcond_pv = 1e-11
        v_err_ker_pv = ker_pv_res = ker_pv_frac_sub = ker_pv_frac_tot = float("nan")
        E_rel = float((K + U - E0) / E0)
        max_disp_h = float("nan")

    return tag, dict(
        tag=tag, amp=amp, alpha=alpha, h=h, dt=dt, steps_target=nsteps, steps_done=step_done,
        status=status, error=err_msg, E0=E0, E_rel=E_rel, v_err=v_err, u_err=u_err,
        v_err_grid=v_err_grid, v_err_subgrid=v_err_sub, subgrid_energy_frac=sub_frac,
        v_err_ker_Pv=v_err_ker_pv, ker_Pv_frac_subgrid=ker_pv_frac_sub,
        ker_Pv_frac_total=ker_pv_frac_tot, ker_Pv_residual=ker_pv_res,
        ker_Pv_rcond=rcond_pv, coord_state="final",
        max_disp_h=max_disp_h, min_J=min_J, max_id_e0=max_id_e0, elapsed_s=elapsed,
        cum_over_E0={k: v_ / E0 for k, v_ in cum.items()},
        dKa_over_E0=dKa_tot / E0, R_WU_over_E0=R_WU_tot / E0,
    )


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--advection", choices=("particle", "grid"), default="particle")
    args = ap.parse_args()
    out_dir = OUT_DIR if args.advection == "particle" else (RUNS / "td_conv_alpha_pareto_grid_adv")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Build deduplicated 1A task list
    hs = [0.025, 0.0125, 0.00625, 0.003125]
    dts_cr = [5.0e-6, 2.5e-6, 1.25e-6, 6.25e-7]
    schemes_all = [
        ("pic", 0.0, False),
        ("flip99", 0.99, False),
        ("apic", 0.0, True),
        ("aflip99", 0.99, True),
        ("aflip999", 0.999, True),
    ]
    conv_tasks_dict = {}
    for h, dt in zip(hs, dts_cr):
        for label, alp, uc in schemes_all:
            conv_tasks_dict[(h, dt, label)] = (h, dt, label, alp, uc)
    for h in hs:
        for label, alp, uc in schemes_all[1:]:  # FLIP-0.99, APIC, AFLIP-0.99, AFLIP-0.999
            conv_tasks_dict[(h, 6.25e-7, label)] = (h, 6.25e-7, label, alp, uc)
    conv_tasks = sorted(conv_tasks_dict.values(), key=lambda c: (-c[0], c[1], c[2]))

    alphas_pareto = [0.0, 0.5, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0]
    pareto_tasks = [(amp, alp, args.advection) for amp in (25.0, 35.0) for alp in alphas_pareto]

    (out_dir / "config.json").write_text(json.dumps(dict(
        conv_hs=hs, conv_dts_fixed_cr=dts_cr, conv_dt_fixed=6.25e-7,
        pareto_amps=[25.0, 35.0], pareto_alphas=alphas_pareto,
        h_pareto=0.00625, dt_pareto=1.25e-6, t_end=tc.T_END,
        advection_pareto=args.advection,
        affine_start_conv=True, affine_start_pareto=True,
    ), indent=1))

    if args.advection == "particle":
        print(f"=== Step 1A: Running {len(conv_tasks)} h-convergence cases (16-worker pool) ===", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
            conv_results = dict(ex.map(_run_conv_worker, conv_tasks))

        # Compute convergence orders p_v and p_u
        orders = dict(fixed_cr={}, fixed_dt={})
        for path_key, pairs in (
            ("fixed_cr", list(zip(hs, dts_cr))),
            ("fixed_dt", [(h, 6.25e-7) for h in hs]),
        ):
            sc_list = [s[0] for s in (schemes_all if path_key == "fixed_cr" else schemes_all[1:])]
            for label in sc_list:
                rows = [conv_results[f"{label}_h{h:g}_dt{dt:g}"] for h, dt in pairs]
                p_v = [math.log2(rows[i]["v_err"] / rows[i + 1]["v_err"]) for i in range(len(rows) - 1)]
                p_u = [math.log2(rows[i]["u_err"] / rows[i + 1]["u_err"]) for i in range(len(rows) - 1)]
                orders[path_key][label] = dict(
                    v_err=[r["v_err"] for r in rows],
                    u_err=[r["u_err"] for r in rows],
                    E_rel=[r["E_rel"] for r in rows],
                    p_v=p_v,
                    p_u=p_u,
                )
                print(f"  [{path_key}] {label:8s}: v_err={[f'{x:.3e}' for x in orders[path_key][label]['v_err']]} "
                      f"| p_v={[round(x, 2) for x in p_v]} | E_rel(3.13)={rows[-1]['E_rel']:+.4f}", flush=True)
    else:
        conv_results = {}
        orders = {}

    print(f"\n=== Step 1B: Running {len(pareto_tasks)} finite-amplitude alpha-Pareto cases (advection={args.advection}) ===", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        pareto_results = dict(ex.map(_run_pareto_worker, pareto_tasks))

    for amp in (25.0, 35.0):
        print(f"  Pareto summary A={amp:g} m/s:", flush=True)
        for alp in alphas_pareto:
            r = pareto_results[f"amp{amp:g}_alpha{alp:g}"]
            print(f"    alpha={alp:5.3f} [{r['status']:9s}] E_rel={r['E_rel']:+.5f} v_err={r['v_err']:.4f} "
                  f"u_err={r['u_err']:.3e} v_grid={r['v_err_grid']:.4f} v_sub={r['v_err_subgrid']:.4f} "
                  f"kerPv={r['v_err_ker_Pv']:.4f} idE0={r['max_id_e0']:.2e}", flush=True)

    summary = dict(
        termination="completed",
        elapsed_s=time.perf_counter() - t0,
        advection_pareto=args.advection,
        conv_max_id_e0=(max(r["max_id_e0"] for r in conv_results.values()) if conv_results else None),
        pareto_max_id_e0=max(r["max_id_e0"] for r in pareto_results.values() if r["status"] == "completed"),
        conv_results=conv_results,
        conv_orders=orders,
        pareto_results=pareto_results,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nDone in {summary['elapsed_s']:.1f}s -> {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
