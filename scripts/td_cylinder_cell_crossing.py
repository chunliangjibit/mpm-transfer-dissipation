"""Finite-amplitude hyperelastic cell-crossing comparison: quadratic vs cubic B-splines.

Standalone comparison reusing td_cylinder.py, q4_ref_check.py, and q4_axisymmetric_reference.py.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

os.environ["Q4_REFERENCE_END_S"] = "2.25e-3"
os.environ["Q4_REFERENCE_SAMPLE_S"] = "5.0e-5"

import hashlib
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
RUNS = PKG_ROOT / "runs"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import q4_ref_check as qrc
import td_cylinder as tc
import q4_axisymmetric_reference as q4ref

Q4_SOURCE_FILE = HERE / "q4_axisymmetric_reference.py"

H_CROSS = 0.00625
AMPS = (15.0, 25.0, 35.0)
DTS = (2.5e-6, 1.25e-6)
BASES = ("quad", "cubic")
SCHEMES_MAIN = ("apic", "aflip99")

_OI3, _OJ3 = (a.ravel() for a in np.meshgrid(np.arange(3), np.arange(3), indexing="ij"))
_OI4, _OJ4 = (a.ravel() for a in np.meshgrid(np.arange(4), np.arange(4), indexing="ij"))


def bsp_cubic(t):
    """1D cubic B-spline values and derivatives dN/dr (r = x_p/h - x_node) for t in [1, 2)."""
    w = np.empty((4, len(t)), dtype=np.float64)
    dw = np.empty((4, len(t)), dtype=np.float64)
    for k in range(4):
        r = t - k
        a = np.abs(r)
        s = np.sign(r)
        m1 = a < 1.0
        m2 = (~m1) & (a < 2.0)
        w[k] = np.where(m1, (2.0 / 3.0) - a * a + 0.5 * (a ** 3),
                        np.where(m2, ((2.0 - a) ** 3) / 6.0, 0.0))
        dw[k] = np.where(m1, s * (-2.0 * a + 1.5 * a * a),
                         np.where(m2, s * (-0.5 * ((2.0 - a) ** 2)), 0.0))
    return w, dw


def _stencil_weights(x, h, basis):
    if basis == "quad":
        base = np.floor(x / h - 0.5).astype(np.int64)
        fx = x / h - base
        wx, wy = tc.bsp(fx[:, 0]), tc.bsp(fx[:, 1])
        w = (wx[_OI3] * wy[_OJ3]).T
        ri = base[:, 0, None] + _OI3[None, :]
        rj = base[:, 1, None] + _OJ3[None, :]
        dw = None
        D = h * h / 4.0
    elif basis == "cubic":
        base = np.floor(x / h).astype(np.int64) - 1
        fx = x / h - base
        wx, dwx = bsp_cubic(fx[:, 0])
        wy, dwy = bsp_cubic(fx[:, 1])
        w = (wx[_OI4] * wy[_OJ4]).T
        dw = np.stack(((dwx[_OI4] * wy[_OJ4]).T / h, (wx[_OI4] * dwy[_OJ4]).T / h), axis=-1)
        ri = base[:, 0, None] + _OI4[None, :]
        rj = base[:, 1, None] + _OJ4[None, :]
        D = h * h / 3.0
    else:
        raise ValueError(basis)
    return w, dw, ri, rj, D


def step_cc(st, h, dt, nx, ny, basis, scheme):
    """One USL step supporting quad (MLS grad) & cubic (exact analytical dw for force & F)."""
    x, v, C, F, Ft, m, V0, region = (st[k] for k in ("x", "v", "C", "F", "Ft", "m", "V0", "region"))
    n_p = len(m)
    use_c = scheme in ("apic", "aflip99")
    alpha = 0.99 if scheme in ("flip99", "aflip99") else 0.0

    sig, sigt = tc.stress(F, Ft)
    J2 = np.linalg.det(F)
    w, dw, ri, rj, D = _stencil_weights(x, h, basis)
    n_sten = w.shape[1]
    mirror = rj < 0
    mj = np.abs(rj)
    if ri.min() < 1 or ri.max() >= nx - 1 or mj.max() >= ny - 1:
        raise RuntimeError(f"support reached the grid edge: ri=[{ri.min()},{ri.max()}], mj={mj.max()}")
    dpos = np.stack((ri - x[:, 0, None] / h, rj - x[:, 1, None] / h), axis=-1) * h
    if use_c:
        pred = v[:, None, :] + np.einsum("pab,pkb->pka", C, dpos)
    else:
        pred = np.broadcast_to(v[:, None, :], (n_p, n_sten, 2)).copy()

    if basis == "quad":
        sC = (-dt * V0 * J2 * Ft * 4.0 / (h * h))[:, None, None] * sig
        imp = w[..., None] * np.einsum("pab,pkb->pka", sC, dpos)
    else:
        # Exact cubic B-spline gradient \nabla_p w_{pk}
        imp = (-dt * V0 * J2 * Ft)[:, None, None] * np.einsum("pab,pkb->pka", sig, dw)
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

    yp_grid = y[node].reshape(n_p, n_sten, 2)
    gv_a = a[node].reshape(n_p, n_sten, 2)
    gv_a[..., 1] *= sgn
    gv_yp = y_proj[node].reshape(n_p, n_sten, 2)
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
    moment_dev = float(np.max(np.abs(cen - D * np.eye(2)))) / D

    Ls_p = 0.5 * np.sum(w * m[:, None] * np.sum((pred_node - yp_grid) ** 2, axis=-1), axis=1)
    L_s_full = float(np.sum(Ls_p))
    if use_c:
        res_a = gv_a - a_bar[:, None, :] - np.einsum("pab,pkb->pka", grad_a, dpos)
    else:
        res_a = gv_a - a_bar[:, None, :]
    Lf_p = 0.5 * np.sum(w * m[:, None] * np.sum(res_a * res_a, axis=-1), axis=1)
    L_f_full = float(np.sum(Lf_p))

    Ka0 = tc.kin_aff(C, m, D) if use_c else 0.0
    if scheme in ("pic", "apic"):
        v_new = a_bar
        C_new = grad_a if use_c else C
        D_tr_s, D_tr_f = L_s_full, L_f_full
        D_inc, D_blend, D_aff_reset = 0.0, 0.0, 0.0
        D_axis = L_axis
    else:
        v_new = alpha * (v + da_bar) + (1.0 - alpha) * a_bar
        C_new = grad_a if use_c else C
        D_tr_s, D_tr_f = (1.0 - alpha) * L_s_full, (1.0 - alpha) * L_f_full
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

    x_new = x + dt * v_new
    if np.min(x_new[:, 1]) <= 1e-6 * h:
        raise RuntimeError(f"particle reached the axis: min r = {np.min(x_new[:, 1]):.3e}")

    if basis == "quad":
        grad_v = grad_a
    else:
        grad_v = np.einsum("pka,pkb->pab", gv_a, dw)
    F_new = (np.eye(2) + dt * grad_v) @ F
    sv = np.linalg.svd(F_new, compute_uv=False)
    Ft_new = Ft * x_new[:, 1] / x[:, 1]
    if sv.min() <= 0.12 or sv.max() >= 4.0 or Ft_new.min() <= 0.15 or Ft_new.max() >= 8.0:
        raise RuntimeError(f"SVD or hoop clamp would trigger: sv=[{sv.min()},{sv.max()}], Ft=[{Ft_new.min()},{Ft_new.max()}]")

    new = dict(x=x_new, v=v_new, C=C_new, F=F_new, Ft=Ft_new, m=m, V0=V0, region=region)
    row = dict(
        W=W, L_s=D_tr_s, L_f=D_tr_f, D_inc=D_inc, D_blend=D_blend, D_aff_reset=D_aff_reset,
        D_axis=D_axis, moment_dev=moment_dev,
        min_sv=float(sv.min()), max_sv=float(sv.max()),
        min_Ft=float(Ft_new.min()), max_Ft=float(Ft_new.max()),
    )
    return new, row


def verify_cubic_kinematics():
    """Verify cubic moment identities (exact sum w=1, sum d*dw=I, D=h^2/3) & rigid translation < 1e-13."""
    h = H_CROSS
    nx = int(np.ceil(0.4 / h)) + 1
    ny = int(np.ceil(0.2 / h)) + 1
    st = tc.initial_state(h, affine_start=True)
    w, dw, ri, rj, D = _stencil_weights(st["x"], h, "cubic")
    dpos = np.stack((ri - st["x"][:, 0, None] / h, rj - st["x"][:, 1, None] / h), axis=-1) * h
    wsum_err = float(np.max(np.abs(w.sum(1) - 1.0)))
    dw_sum_err = float(np.max(np.abs(dw.sum(1))) * h)
    dw_lin_err = float(np.max(np.abs(np.einsum("pka,pkb->pab", dpos, dw) - np.eye(2))))

    # Zero-force rigid z-translation at v_z = 25 m/s over 10 steps (including cell crossing)
    st_r = tc.initial_state(h, affine_start=False)
    st_r["v"][:, 0] = 25.0
    st_r["v"][:, 1] = 0.0
    st_r["C"][:] = 0.0
    worst_v = 0.0
    worst_mom = 0.0
    worst_F = 0.0
    for _ in range(10):
        st_r, r = step_cc(st_r, h, 2.5e-6, nx, ny, "cubic", "apic")
        worst_v = max(worst_v, float(np.max(np.abs(st_r["v"][:, 0] - 25.0))) / 25.0, float(np.max(np.abs(st_r["v"][:, 1]))) / 25.0)
        worst_mom = max(worst_mom, r["moment_dev"])
        worst_F = max(worst_F, float(np.max(np.abs(st_r["F"] - np.eye(2)))))
    return dict(
        wsum_err=wsum_err, dw_sum_err_times_h=dw_sum_err, dw_linear_err=dw_lin_err,
        rigid_z_trans_vel_rel_err=worst_v, rigid_z_F_err=worst_F, moment_dev_max=worst_mom,
    )


def run_q4_amp(args):
    amp, root_str = args
    root = pathlib.Path(root_str)
    fname = f"q4_n64_amp{amp:g}_fields.npz"
    model = q4ref._AxisymmetricQ4(64, 64)
    model.velocity0 *= amp / q4ref.V0_M_S
    res = model.integrate(6.25e-7, 5.0e-5)
    np.savez(
        root / fname,
        times_s=np.asarray([r["time_s"] for r in res["rows"]], dtype=np.float64),
        nodes_m=np.asarray(model.nodes, dtype=np.float64),
        element_ids=np.asarray(model.ids, dtype=np.int64),
        displacement_m=np.asarray([f[0] for f in res["fields"]], dtype=np.float64),
        velocity_m_s=np.asarray([f[1] for f in res["fields"]], dtype=np.float64),
    )
    info = dict(
        amp=amp, n=64, dt=6.25e-7, file=fname,
        runtime_s=res["runtime_s"],
        initial_energy_J=res["initial_energy_J"],
        max_relative_energy_drift=res["max_relative_energy_drift"],
        min_J=min(r["minimum_J"] for r in res["rows"]),
        max_axial_internal_force_N=res["max_axial_internal_force_N"],
    )
    return amp, info


def run_mpm_case(args):
    basis, scheme, amp, dt, root_str = args
    root = pathlib.Path(root_str)
    tag = f"{basis}_{scheme}_amp{amp:g}_dt{dt:g}"
    out_dir = root / tag
    out_dir.mkdir(parents=True, exist_ok=False)

    h = H_CROSS
    st = tc.initial_state(h, affine_start=True)
    scale = amp / tc.AMP
    st["v"] *= scale
    st["C"] *= scale
    nsteps = int(round(tc.T_END / dt))
    assert np.isclose(nsteps * dt, tc.T_END)
    nx = int(np.ceil(0.4 / h)) + 1
    ny = int(np.ceil(0.2 / h)) + 1
    D = (h * h / 4.0) if basis == "quad" else (h * h / 3.0)
    use_c = scheme in ("apic", "aflip99")

    x0, m, V0 = st["x"].copy(), st["m"], st["V0"]
    ref_path = root / f"q4_n64_amp{amp:g}_fields.npz"
    times, uref, vref = qrc.reference_from(ref_path, np.column_stack((x0[:, 0] - tc.X0, x0[:, 1])))

    prev_cell = np.floor(x0 / h).astype(np.int64)
    crossings_z = np.zeros(len(m), dtype=np.int64)
    crossings_r = np.zeros(len(m), dtype=np.int64)
    max_disp = 0.0
    max_disp_z = 0.0
    max_disp_r = 0.0
    min_r = float(np.min(x0[:, 1]))

    K = tc.kin(st["v"], m)
    Ka = tc.kin_aff(st["C"], m, D) if use_c else 0.0
    U = tc.elastic_energy(st["F"], st["Ft"], V0)
    E0 = K + U

    hist_time = np.zeros(nsteps + 1)
    hist_E_rel = np.zeros(nsteps + 1)
    hist_u_err = np.zeros(nsteps + 1)
    hist_v_err = np.zeros(nsteps + 1)
    hist_id_rel = np.zeros(nsteps + 1)
    hist_id_E0 = np.zeros(nsteps + 1)
    cum_acc = {k: [] for k in ("W", "L_s", "L_f", "D_inc", "D_blend", "D_aff_reset", "D_axis", "dK_a", "R_WU")}

    hist_u_err[0] = tc.werr(st["x"] - x0, tc.interp_ref(times, uref, 0.0), V0)
    hist_v_err[0] = tc.werr(st["v"], tc.interp_ref(times, vref, 0.0), V0)

    worst_moment = 0.0
    min_sv, max_sv = 1.0, 1.0
    min_ft, max_ft = 1.0, 1.0
    t0 = time.perf_counter()

    for i in range(1, nsteps + 1):
        v0, C0 = st["v"], st["C"]
        st, row = step_cc(st, h, dt, nx, ny, basis, scheme)
        K1 = tc.kin(st["v"], m)
        Ka1 = tc.kin_aff(st["C"], m, D) if use_c else 0.0
        U1 = tc.elastic_energy(st["F"], st["Ft"], V0)
        dK = 0.5 * float(np.sum(m[:, None] * (st["v"] - v0) * (st["v"] + v0)))
        dKa = (0.5 * D * float(np.sum(m[:, None, None] * (st["C"] - C0) * (st["C"] + C0)))) if use_c else 0.0
        lhs = dK + dKa
        rhs = (row["W"] - row["L_s"] - row["L_f"] - row["D_inc"]
               - row["D_blend"] - row["D_aff_reset"] - row["D_axis"])
        scale_i = max(abs(lhs), abs(row["W"]), abs(row["L_s"]), abs(row["L_f"]),
                      abs(row["D_inc"]), abs(row["D_blend"]), abs(row["D_axis"]), 1e-300)
        hist_id_rel[i] = abs(lhs - rhs) / scale_i
        hist_id_E0[i] = abs(lhs - rhs) / E0
        for k in ("W", "L_s", "L_f", "D_inc", "D_blend", "D_aff_reset", "D_axis"):
            cum_acc[k].append(row[k])
        cum_acc["dK_a"].append(Ka1 - Ka)
        cum_acc["R_WU"].append(row["W"] + (U1 - U))
        worst_moment = max(worst_moment, row["moment_dev"])
        min_sv = min(min_sv, row["min_sv"])
        max_sv = max(max_sv, row["max_sv"])
        min_ft = min(min_ft, row["min_Ft"])
        max_ft = max(max_ft, row["max_Ft"])
        K, Ka, U = K1, Ka1, U1

        dx = st["x"] - x0
        max_disp = max(max_disp, float(np.max(np.linalg.norm(dx, axis=1))))
        max_disp_z = max(max_disp_z, float(np.max(np.abs(dx[:, 0]))))
        max_disp_r = max(max_disp_r, float(np.max(np.abs(dx[:, 1]))))
        min_r = min(min_r, float(np.min(st["x"][:, 1])))
        cell = np.floor(st["x"] / h).astype(np.int64)
        crossings_z += np.abs(cell[:, 0] - prev_cell[:, 0])
        crossings_r += np.abs(cell[:, 1] - prev_cell[:, 1])
        prev_cell = cell

        hist_time[i] = i * dt
        hist_E_rel[i] = (K + U - E0) / E0
        hist_u_err[i] = tc.werr(dx, tc.interp_ref(times, uref, i * dt), V0)
        hist_v_err[i] = tc.werr(st["v"], tc.interp_ref(times, vref, i * dt), V0)

    elapsed = time.perf_counter() - t0
    np.savez(
        out_dir / "history.npz",
        time_s=hist_time, E_rel=hist_E_rel, u_error=hist_u_err, v_error=hist_v_err,
        identity_rel=hist_id_rel, identity_rel_over_E0=hist_id_E0,
        crossings_z=crossings_z, crossings_r=crossings_r,
    )
    cum = {k: float(math.fsum(v) / E0) for k, v in cum_acc.items()}
    total_diss = cum["L_s"] + cum["L_f"] + cum["D_inc"] + cum["D_blend"] + cum["D_aff_reset"] + cum["D_axis"]
    crossings_tot = crossings_z + crossings_r

    summary = dict(
        tag=tag, basis=basis, scheme=scheme, amp=amp, h=h, dt=dt, steps=nsteps, E0=E0,
        E_rel_final=float(hist_E_rel[-1]),
        u_error_final=float(hist_u_err[-1]),
        v_error_final=float(hist_v_err[-1]),
        v_error_max=float(np.max(hist_v_err)),
        identity_rel_max=float(np.max(hist_id_rel[1:])),
        identity_rel_over_E0_max=float(np.max(hist_id_E0[1:])),
        decomposition_residual=float(hist_E_rel[-1] - (-total_diss - cum["dK_a"] + cum["R_WU"])),
        moment_dev_max=worst_moment,
        max_disp_over_h=max_disp / h,
        max_disp_z_over_h=max_disp_z / h,
        max_disp_r_over_h=max_disp_r / h,
        cell_crossings_mean=float(np.mean(crossings_tot)),
        cell_crossings_max=int(np.max(crossings_tot)),
        fraction_particles_crossed=float(np.mean(crossings_tot > 0)),
        min_sv=min_sv, max_sv=max_sv, min_Ft=min_ft, max_Ft=max_ft,
        min_r_over_h=min_r / h,
        svd_or_hoop_clamped=False,
        cum_over_E0=cum,
        total_dissipation_over_E0=total_diss,
        elapsed_s=elapsed,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return tag, summary


def main(out, procs=4):
    t0 = time.perf_counter()
    q4_sha = hashlib.sha256(Q4_SOURCE_FILE.read_bytes()).hexdigest()
    cubic_kin = verify_cubic_kinematics()
    print("Cubic kinematics check:", json.dumps(cubic_kin, indent=1), flush=True)

    print("Running finite-amplitude Q4(64,64) references in parallel...", flush=True)
    with mp.get_context("spawn").Pool(min(procs, 3)) as pool:
        q4_res = dict(pool.map(run_q4_amp, [(a, str(out)) for a in AMPS]))
    for a, info in sorted(q4_res.items()):
        print(f"[Q4 amp={a:g}] drift={info['max_relative_energy_drift']:.2e} min_J={info['min_J']:.6f}", flush=True)

    todo = [(b, sc, a, dt) for b in BASES for sc in SCHEMES_MAIN for a in AMPS for dt in DTS]
    todo += [(b, "flip99", 25.0, 2.5e-6) for b in BASES]
    print(f"Running {len(todo)} cell-crossing MPM cases in parallel...", flush=True)
    with mp.get_context("spawn").Pool(min(procs, 4)) as pool:
        mpm_res = dict(pool.map(run_mpm_case, [(b, sc, a, dt, str(out)) for b, sc, a, dt in todo], chunksize=1))

    max_id = max(r["identity_rel_max"] for r in mpm_res.values())
    max_mom = max(r["moment_dev_max"] for r in mpm_res.values())
    summary = dict(
        termination="completed",
        elapsed_s=time.perf_counter() - t0,
        q4_source="scripts/q4_axisymmetric_reference.py",
        q4_test_sha256=q4_sha,
        cubic_kinematics_check=cubic_kin,
        q4_references={f"amp{a:g}": v for a, v in sorted(q4_res.items())},
        gates=dict(
            n_q4=len(q4_res), n_mpm=len(mpm_res),
            max_identity_rel=max_id,
            max_identity_rel_over_E0=max(r["identity_rel_over_E0_max"] for r in mpm_res.values()),
            max_moment_dev=max_mom,
            any_clamped=any(r["svd_or_hoop_clamped"] for r in mpm_res.values()),
            q4_max_drift=max(v["max_relative_energy_drift"] for v in q4_res.values()),
            q4_min_J=min(v["min_J"] for v in q4_res.values()),
        ),
        cases=mpm_res,
    )
    (out / "config.json").write_text(json.dumps(dict(
        h=H_CROSS, t_end=tc.T_END, affine_start=True, amps=AMPS, dts=DTS, bases=BASES,
        schemes_main=SCHEMES_MAIN, flip_control="flip99 @ AMP=25, dt=2.5e-6",
        q4_ref="n=64, dt=6.25e-7, sample=50us",
    ), indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\nGates:", json.dumps(summary["gates"], indent=1), flush=True)
    for tag, r in sorted(mpm_res.items()):
        print(f"{tag:30s}: disp={r['max_disp_over_h']:.2f}h cross={r['cell_crossings_mean']:.2f}(max {r['cell_crossings_max']}) "
              f"E_rel={r['E_rel_final']:+.3e} v_err={r['v_error_final']:.3e} id={r['identity_rel_max']:.1e}", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    dest = RUNS / "td_cylinder_cell_crossing" / args.run_id
    dest.mkdir(parents=True, exist_ok=False)
    main(dest, procs=args.procs)
