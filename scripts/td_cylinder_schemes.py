"""Same-condition comparison of PIC, APIC, FLIP-0.99 and AFLIP-0.99 on the free elastic cylinder.

Reuses td_cylinder.py, q4_ref_check.py, runs/q4_ref_refined/r1/q4_n128_fields.npz, and runs/td_cylinder/r2/.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import itertools
import json
import multiprocessing as mp
import pathlib
import time

import numpy as np

import q4_ref_check as qrc
import td_cylinder as tc

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
RUNS = PKG_ROOT / "runs"
REF_N128 = RUNS / "q4_ref_refined" / "r1" / "q4_n128_fields.npz"
R2_CYL = RUNS / "td_cylinder" / "r2"

SCHEMES = ("pic", "apic", "flip99", "aflip99")


def step_scheme(st, h, dt, nx, ny, scheme):
    """One USL step for scheme in {'pic', 'apic', 'flip99', 'aflip99'} with exact identity breakdown."""
    x, v, C, F, Ft, m, V0, region = (st[k] for k in ("x", "v", "C", "F", "Ft", "m", "V0", "region"))
    D = h * h / 4.0
    n_p = len(m)
    use_c = scheme in ("apic", "aflip99", "aflip999")
    if scheme == "pic":
        alpha = 0.0
    elif scheme == "apic":
        alpha = 0.0
    elif scheme == "flip99":
        alpha = 0.99
    elif scheme == "aflip99":
        alpha = 0.99
    elif scheme == "aflip999":
        alpha = 0.999
    else:
        raise ValueError(scheme)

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
        raise RuntimeError("support reached the grid edge")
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

    # Grid-frame y for L_s (must match pred_node); particle-frame a and y_proj for G2P & L_f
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
        C_new = grad_a if use_c else C  # C is identically zero for pic
        D_tr_s = L_s_full
        D_tr_f = L_f_full
        D_inc = 0.0
        D_blend = 0.0
        D_aff_reset = 0.0
        D_axis = L_axis
        Ls_p_eff = Ls_p
        Lf_p_eff = Lf_p
    else:
        v_new = alpha * (v + da_bar) + (1.0 - alpha) * a_bar
        C_new = grad_a if use_c else C
        D_tr_s = (1.0 - alpha) * L_s_full
        D_tr_f = (1.0 - alpha) * L_f_full
        Ls_p_eff = (1.0 - alpha) * Ls_p
        Lf_p_eff = (1.0 - alpha) * Lf_p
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
        raise RuntimeError("particle reached the axis")
    F_new = (np.eye(2) + dt * grad_a) @ F
    sv = np.linalg.svd(F_new, compute_uv=False)
    Ft_new = Ft * x_new[:, 1] / x[:, 1]
    clamped = bool(sv.min() <= 0.12 or sv.max() >= 4.0 or Ft_new.min() <= 0.15 or Ft_new.max() >= 8.0)
    if clamped:
        raise RuntimeError("SVD or hoop clamp would trigger")

    new = dict(x=x_new, v=v_new, C=C_new, F=F_new, Ft=Ft_new, m=m, V0=V0, region=region)
    row = dict(
        W=W, L_s=D_tr_s, L_f=D_tr_f, L_s_raw=L_s_full, L_f_raw=L_f_full,
        D_inc=D_inc, D_blend=D_blend, D_aff_reset=D_aff_reset,
        D_axis=D_axis, L_axis=L_axis, W_axis=W_axis, L_axis_y=L_axis_y,
        moment_dev=moment_dev,
        min_sv=float(sv.min()), max_sv=float(sv.max()),
        min_Ft=float(Ft_new.min()), max_Ft=float(Ft_new.max()),
        L_s_region=np.bincount(region, weights=Ls_p_eff, minlength=3),
        L_f_region=np.bincount(region, weights=Lf_p_eff, minlength=3),
    )
    return new, row


def run_single(args):
    h, dt, scheme, root_str = args
    root = pathlib.Path(root_str)
    tag = f"{scheme}_h{h:g}_dt{dt:g}"
    out_dir = root / tag
    out_dir.mkdir(parents=True, exist_ok=False)

    st = tc.initial_state(h, affine_start=False)
    nsteps = int(round(tc.T_END / dt))
    assert np.isclose(nsteps * dt, tc.T_END)
    nx = int(np.ceil(0.4 / h)) + 1
    ny = int(np.ceil(0.2 / h)) + 1
    D = h * h / 4.0
    use_c = scheme in ("apic", "aflip99", "aflip999")

    x0, m, V0 = st["x"].copy(), st["m"], st["V0"]
    times, uref, vref = qrc.reference_from(REF_N128, np.column_stack((x0[:, 0] - tc.X0, x0[:, 1])))

    hist = {k: np.zeros(nsteps + 1) for k in (
        "time_s", "K", "K_a", "U", "E_rel", "W", "L_s", "L_f", "D_inc", "D_blend", "D_aff_reset",
        "D_axis", "dK_a", "R_WU", "identity_rel", "identity_rel_over_E0", "u_error", "v_error", "radial_momentum"
    )}
    hist["L_s_region"] = np.zeros((nsteps + 1, 3))
    hist["L_f_region"] = np.zeros((nsteps + 1, 3))

    K = tc.kin(st["v"], m)
    Ka = tc.kin_aff(st["C"], m, D) if use_c else 0.0
    U = tc.elastic_energy(st["F"], st["Ft"], V0)
    E0 = K + U
    worst_moment = 0.0
    min_sv, max_sv = 1.0, 1.0
    min_ft, max_ft = 1.0, 1.0

    def rec(i, K, Ka, U, st):
        hist["time_s"][i] = i * dt
        hist["K"][i], hist["K_a"][i], hist["U"][i] = K, Ka, U
        hist["E_rel"][i] = (K + U - E0) / E0
        hist["u_error"][i] = tc.werr(st["x"] - x0, tc.interp_ref(times, uref, i * dt), V0)
        hist["v_error"][i] = tc.werr(st["v"], tc.interp_ref(times, vref, i * dt), V0)
        hist["radial_momentum"][i] = float(np.sum(m * st["v"][:, 1]))

    rec(0, K, Ka, U, st)
    t0 = time.perf_counter()
    for i in range(1, nsteps + 1):
        v0, C0 = st["v"], st["C"]
        st, row = step_scheme(st, h, dt, nx, ny, scheme)
        K1 = tc.kin(st["v"], m)
        Ka1 = tc.kin_aff(st["C"], m, D) if use_c else 0.0
        U1 = tc.elastic_energy(st["F"], st["Ft"], V0)
        dK = 0.5 * float(np.sum(m[:, None] * (st["v"] - v0) * (st["v"] + v0)))
        dKa = (0.5 * D * float(np.sum(m[:, None, None] * (st["C"] - C0) * (st["C"] + C0)))) if use_c else 0.0
        lhs = dK + dKa
        rhs = (row["W"] - row["L_s"] - row["L_f"] - row["D_inc"]
               - row["D_blend"] - row["D_aff_reset"] - row["D_axis"])
        scale = max(abs(lhs), abs(row["W"]), abs(row["L_s"]), abs(row["L_f"]),
                    abs(row["D_inc"]), abs(row["D_blend"]), abs(row["D_axis"]), 1e-300)
        hist["identity_rel"][i] = abs(lhs - rhs) / scale
        hist["identity_rel_over_E0"][i] = abs(lhs - rhs) / E0
        for k in ("W", "L_s", "L_f", "D_inc", "D_blend", "D_aff_reset", "D_axis", "L_s_region", "L_f_region"):
            hist[k][i] = row[k]
        hist["dK_a"][i] = Ka1 - Ka
        hist["R_WU"][i] = row["W"] + (U1 - U)
        worst_moment = max(worst_moment, row["moment_dev"])
        min_sv = min(min_sv, row["min_sv"])
        max_sv = max(max_sv, row["max_sv"])
        min_ft = min(min_ft, row["min_Ft"])
        max_ft = max(max_ft, row["max_Ft"])
        K, Ka, U = K1, Ka1, U1
        rec(i, K, Ka, U, st)
    elapsed = time.perf_counter() - t0

    np.savez(out_dir / "history.npz", **hist)
    np.savez(out_dir / "final_state.npz", **st)

    cum = {k: float(np.sum(hist[k][1:]) / E0) for k in (
        "L_s", "L_f", "D_inc", "D_blend", "D_aff_reset", "D_axis", "dK_a", "R_WU", "W"
    )}
    alpha_val = 0.999 if scheme == "aflip999" else (0.99 if scheme in ("flip99", "aflip99") else 0.0)
    cum["L_s_raw"] = float(cum["L_s"] / (1.0 - alpha_val)) if alpha_val < 1.0 else cum["L_s"]
    cum["L_f_raw"] = float(cum["L_f"] / (1.0 - alpha_val)) if alpha_val < 1.0 else cum["L_f"]
    cum["L_s_region"] = (hist["L_s_region"][1:].sum(0) / E0).tolist()
    cum["L_f_region"] = (hist["L_f_region"][1:].sum(0) / E0).tolist()
    total_diss = cum["L_s"] + cum["L_f"] + cum["D_inc"] + cum["D_blend"] + cum["D_aff_reset"] + cum["D_axis"]
    decomp_res = float(hist["E_rel"][-1] - (-total_diss - cum["dK_a"] + cum["R_WU"]))

    apic_check = None
    if scheme == "apic" and (R2_CYL / f"h{h:g}_dt{dt:g}" / "summary.json").is_file():
        r2_sum = json.loads((R2_CYL / f"h{h:g}_dt{dt:g}" / "summary.json").read_text())
        apic_check = dict(
            E_rel_final_diff=abs(float(hist["E_rel"][-1]) - r2_sum["E_rel_final"]),
            L_s_cum_diff=abs(cum["L_s"] - r2_sum["cum_over_E0"]["L_s"]),
            L_f_cum_diff=abs(cum["L_f"] - r2_sum["cum_over_E0"]["L_f"]),
            L_axis_cum_diff=abs(cum["D_axis"] - r2_sum["cum_over_E0"]["L_axis"]),
        )

    summary = dict(
        tag=tag, scheme=scheme, h=h, dt=dt, steps=nsteps, n_particles=len(m), E0=E0,
        courant=float(dt * np.sqrt((tc.LAME + 2.0 * tc.MU) / tc.RHO) / h),
        E_rel_final=float(hist["E_rel"][-1]),
        u_error_final=float(hist["u_error"][-1]),
        v_error_final=float(hist["v_error"][-1]),
        v_error_max=float(np.max(hist["v_error"])),
        identity_rel_max=float(np.max(hist["identity_rel"][1:])),
        identity_rel_over_E0_max=float(np.max(hist["identity_rel_over_E0"][1:])),
        decomposition_residual=decomp_res,
        moment_dev_max=worst_moment,
        min_sv=min_sv, max_sv=max_sv, min_Ft=min_ft, max_Ft=max_ft,
        svd_or_hoop_clamped=False,
        cum_over_E0=cum,
        total_dissipation_over_E0=total_diss,
        apic_vs_r2_check=apic_check,
        elapsed_s=elapsed,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return tag, summary


def build_cases():
    todo = [(0.00625, dt, sc) for dt in (5e-6, 2.5e-6, 1.25e-6, 6.25e-7) for sc in SCHEMES]
    todo += [(0.0125, 2.5e-6, sc) for sc in SCHEMES]
    return sorted(todo, key=lambda c: (c[0], c[1], c[2]))


def main(out, procs=4):
    t0 = time.perf_counter()
    todo = build_cases()
    (out / "config.json").write_text(json.dumps(dict(
        schemes=SCHEMES, cases=todo, t_end=tc.T_END, amp=tc.AMP, reference=str(REF_N128),
    ), indent=1))
    with mp.get_context("spawn").Pool(min(procs, 4)) as pool:
        results = dict(pool.map(run_single, [(h, dt, sc, str(out)) for h, dt, sc in todo], chunksize=1))

    max_id_res = max(r["identity_rel_max"] for r in results.values())
    apic_diffs = [
        max(r["apic_vs_r2_check"].values()) for r in results.values() if r["apic_vs_r2_check"] is not None
    ]
    max_apic_diff = max(apic_diffs) if apic_diffs else None

    summary = dict(
        termination="completed",
        elapsed_s=time.perf_counter() - t0,
        reference=str(REF_N128),
        gates=dict(
            n_cases=len(results),
            max_identity_rel=max_id_res,
            max_identity_rel_over_E0=max(r["identity_rel_over_E0_max"] for r in results.values()),
            max_apic_vs_r2_diff=max_apic_diff,
            any_clamped=any(r["svd_or_hoop_clamped"] for r in results.values()),
        ),
        cases=results,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # Reproduce fifth small-amplitude scheme (aflip999) into td_cylinder_schemes_supp_a999_20261218
    supp_dir = RUNS / "td_cylinder_schemes_supp_a999_20261218"
    supp_dir.mkdir(parents=True, exist_ok=True)
    todo_a999 = [(0.00625, dt, "aflip999") for dt in (5e-6, 2.5e-6, 1.25e-6, 6.25e-7)] + [(0.0125, 2.5e-6, "aflip999")]
    with mp.get_context("spawn").Pool(min(procs, 4)) as pool:
        res_a999 = dict(pool.map(run_single, [(h, dt, sc, str(supp_dir)) for h, dt, sc in todo_a999], chunksize=1))
    supp_summary = dict(
        termination="completed",
        note="Small-amplitude alpha=0.999 cylinder verification run",
        cases=res_a999,
    )
    (supp_dir / "summary.json").write_text(json.dumps(supp_summary, indent=2))
    print("Gates:", json.dumps(summary["gates"], indent=1), flush=True)
    for tag, r in sorted(results.items()):
        print(f"{tag:26s}: E_rel={r['E_rel_final']:+.3e} v_err={r['v_error_final']:.3e} "
              f"u_err={r['u_error_final']:.3e} id_max={r['identity_rel_max']:.2e}", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    dest = RUNS / "td_cylinder_schemes" / args.run_id
    dest.mkdir(parents=True, exist_ok=False)
    main(dest, procs=args.procs)
