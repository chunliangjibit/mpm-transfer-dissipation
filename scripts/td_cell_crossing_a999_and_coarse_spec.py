"""Finite-amplitude AFLIP-0.999 cell-crossing and coarse-mesh modal diagnostics:
1. Finite-amplitude cell-crossing AFLIP-0.999 across quad & cubic B-splines, A in {15, 25, 35} m/s, dt in {2.5, 1.25} us
   (reusing generated q4_n64_amp*_fields.npz and td_cylinder_cell_crossing.py).
2. Coarse-mesh (h=12.5 mm, dt=2.5 us) velocity-error modal projection onto T_0 eigenmodes for APIC vs AFLIP-0.99 vs AFLIP-0.999
   to quantitatively explain coarse-mesh velocity RMS trade-off.
"""
import json
import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
RUNS = PKG_ROOT / "runs"
sys.path.insert(0, str(HERE))

import td_cylinder as tc
import td_cylinder_cell_crossing as tcc
import q4_ref_check as qrc


def run_cc_aflip999():
    out_dir = RUNS / "td_cylinder_cell_crossing_supp_a999_20261218"
    out_dir.mkdir(parents=True, exist_ok=True)
    cc_r1 = RUNS / "td_cylinder_cell_crossing/r1"
    h = tcc.H_CROSS
    nx = int(np.ceil(0.4 / h)) + 1
    ny = int(np.ceil(0.2 / h)) + 1

    # Monkey-patch alpha cleanly in a local copy of step_cc for alpha=0.999
    def step_cc_a999(st, h_, dt_, nx_, ny_, basis_):
        x, v, C, F, Ft, m, V0, region = (st[k] for k in ("x", "v", "C", "F", "Ft", "m", "V0", "region"))
        n_p = len(m)
        alpha = 0.999
        sig, sigt = tc.stress(F, Ft)
        J2 = np.linalg.det(F)
        w, dw, ri, rj, D = tcc._stencil_weights(x, h_, basis_)
        n_sten = w.shape[1]
        mirror = rj < 0
        mj = np.abs(rj)
        dpos = np.stack((ri - x[:, 0, None] / h_, rj - x[:, 1, None] / h_), axis=-1) * h_
        pred = v[:, None, :] + np.einsum("pab,pkb->pka", C, dpos)
        if basis_ == "quad":
            sC = (-dt_ * V0 * J2 * Ft * 4.0 / (h_ * h_))[:, None, None] * sig
            imp = w[..., None] * np.einsum("pab,pkb->pka", sC, dpos)
        else:
            imp = (-dt_ * V0 * J2 * Ft)[:, None, None] * np.einsum("pab,pkb->pka", sig, dw)
        hoop = np.where(mj != 0, w * (-dt_ * V0 * J2 * Ft / x[:, 1] * sigt)[:, None], 0.0)
        imp[..., 1] += hoop
        sgn = np.where(mirror, -1.0, 1.0)
        pred_node = pred.copy(); pred_node[..., 1] *= sgn
        imp[..., 1] *= sgn

        node = (ri * ny_ + mj).ravel()
        size = nx_ * ny_
        wm = (w * m[:, None]).ravel()
        mass = tc._scatter(node, wm, size)
        mom = np.stack([tc._scatter(node, wm * pred_node[..., c].ravel(), size) for c in range(2)], axis=1)
        force = np.stack([tc._scatter(node, imp[..., c].ravel(), size) for c in range(2)], axis=1)
        occ = mass > 0
        y = np.zeros_like(mom); y[occ] = mom[occ] / mass[occ, None]
        a_pre = y.copy(); a_pre[occ] += force[occ] / mass[occ, None]
        W = 0.5 * float(np.sum((y + a_pre) * force))
        axis = np.arange(nx_) * ny_
        W_axis = 0.5 * float(np.sum((y[axis, 1] + a_pre[axis, 1]) * force[axis, 1]))
        L_axis_y = 0.5 * float(np.sum(mass[axis] * y[axis, 1] ** 2))
        y_proj = y.copy(); y_proj[axis, 1] = 0.0
        a = a_pre.copy(); a[axis, 1] = 0.0
        yp_grid = y[node].reshape(n_p, n_sten, 2)
        gv_a = a[node].reshape(n_p, n_sten, 2); gv_a[..., 1] *= sgn
        gv_yp = y_proj[node].reshape(n_p, n_sten, 2); gv_yp[..., 1] *= sgn
        wsum = w.sum(1)
        a_bar = np.einsum("pk,pka->pa", w, gv_a) / wsum[:, None]
        y_bar_p = np.einsum("pk,pka->pa", w, gv_yp) / wsum[:, None]
        da_bar = a_bar - y_bar_p
        dsum = np.einsum("pk,pka->pa", w, dpos)
        mom2 = np.einsum("pk,pka,pkb->pab", w, dpos, dpos)
        cen = mom2 - np.einsum("pa,pb->pab", dsum, dsum) / wsum[:, None, None]
        inv_cen = np.linalg.inv(cen)
        grad_a = (np.einsum("pk,pka,pkb->pab", w, gv_a, dpos) - np.einsum("pa,pb->pab", a_bar, dsum)) @ inv_cen
        grad_yp = (np.einsum("pk,pka,pkb->pab", w, gv_yp, dpos) - np.einsum("pa,pb->pab", y_bar_p, dsum)) @ inv_cen
        grad_da = grad_a - grad_yp

        Ls_full = 0.5 * float(np.sum(w * m[:, None] * np.sum((pred_node - yp_grid) ** 2, axis=-1)))
        res_a = gv_a - a_bar[:, None, :] - np.einsum("pab,pkb->pka", grad_a, dpos)
        Lf_full = 0.5 * float(np.sum(w * m[:, None] * np.sum(res_a * res_a, axis=-1)))
        inc_res = (gv_a - gv_yp) - da_bar[:, None, :] - np.einsum("pab,pkb->pka", grad_da, dpos)
        D_inc = alpha * 0.5 * float(np.sum(w * m[:, None] * np.sum(inc_res * inc_res, axis=-1)))
        D_blend = alpha * (1.0 - alpha) * tc.kin(v - y_bar_p, m)
        D_axis = W_axis + (1.0 - alpha) * L_axis_y
        Ka0 = tc.kin_aff(C, m, D)
        D_aff_reset = alpha * ((Ka0 - tc.kin_aff(grad_yp, m, D))
                               - D * float(np.sum(m[:, None, None] * (grad_yp - C) * grad_da)))

        v_new = alpha * (v + da_bar) + (1.0 - alpha) * a_bar
        C_new = grad_a
        x_new = x + dt_ * v_new
        grad_v = grad_a if basis_ == "quad" else np.einsum("pka,pkb->pab", gv_a, dw)
        F_new = (np.eye(2) + dt_ * grad_v) @ F
        sv = np.linalg.svd(F_new, compute_uv=False)
        Ft_new = Ft * x_new[:, 1] / x[:, 1]
        if sv.min() <= 0.12 or sv.max() >= 4.0 or Ft_new.min() <= 0.15 or Ft_new.max() >= 8.0:
            raise RuntimeError("clamp triggered")
        new = dict(x=x_new, v=v_new, C=C_new, F=F_new, Ft=Ft_new, m=m, V0=V0, region=region)
        row = dict(W=W, L_s=(1.0 - alpha) * Ls_full, L_f=(1.0 - alpha) * Lf_full,
                   D_inc=D_inc, D_blend=D_blend, D_aff_reset=D_aff_reset, D_axis=D_axis,
                   min_sv=float(sv.min()), max_sv=float(sv.max()), min_Ft=float(Ft_new.min()))
        return new, row

    cases = {}
    t0 = time.perf_counter()
    for basis in ("quad", "cubic"):
        for amp in (15.0, 25.0, 35.0):
            ref_npz = cc_r1 / f"q4_n64_amp{amp:g}_fields.npz"
            for dt in (2.5e-6, 1.25e-6):
                tag = f"{basis}_aflip999_amp{amp:g}_dt{dt:g}"
                st = tc.initial_state(h, affine_start=True)
                scale = amp / tc.AMP
                st["v"] *= scale; st["C"] *= scale
                x0, m, V0 = st["x"].copy(), st["m"], st["V0"]
                times, uref, vref = qrc.reference_from(ref_npz, np.column_stack((x0[:, 0] - tc.X0, x0[:, 1])))
                D = (h * h / 4.0) if basis == "quad" else (h * h / 3.0)
                nsteps = int(round(tc.T_END / dt))
                K0 = tc.kin(st["v"], m)
                U0 = tc.elastic_energy(st["F"], st["Ft"], V0)
                E0 = K0 + U0
                max_id_e0 = 0.0
                min_sv, max_sv, min_ft = 1.0, 1.0, 1.0
                max_disp_h = 0.0
                cell_prev = np.floor(x0 / h).astype(np.int64)
                crossings = np.zeros(len(m), dtype=np.int64)
                for _ in range(nsteps):
                    v0, C0 = st["v"], st["C"]
                    st, row = step_cc_a999(st, h, dt, nx, ny, basis)
                    dK = 0.5 * float(np.sum(m[:, None] * (st["v"] - v0) * (st["v"] + v0)))
                    dKa = 0.5 * D * float(np.sum(m[:, None, None] * (st["C"] - C0) * (st["C"] + C0)))
                    rhs = row["W"] - row["L_s"] - row["L_f"] - row["D_inc"] - row["D_blend"] - row["D_aff_reset"] - row["D_axis"]
                    max_id_e0 = max(max_id_e0, abs((dK + dKa) - rhs) / E0)
                    min_sv = min(min_sv, row["min_sv"]); max_sv = max(max_sv, row["max_sv"]); min_ft = min(min_ft, row["min_Ft"])
                    disp_h = np.max(np.linalg.norm(st["x"] - x0, axis=1)) / h
                    max_disp_h = max(max_disp_h, float(disp_h))
                    cell_cur = np.floor(st["x"] / h).astype(np.int64)
                    crossings += np.sum(np.abs(cell_cur - cell_prev), axis=1)
                    cell_prev = cell_cur
                K1 = tc.kin(st["v"], m); U1 = tc.elastic_energy(st["F"], st["Ft"], V0)
                E_rel = (K1 + U1 - E0) / E0
                u_err = tc.werr(st["x"] - x0, tc.interp_ref(times, uref, tc.T_END), V0)
                v_err = tc.werr(st["v"], tc.interp_ref(times, vref, tc.T_END), V0)
                cases[tag] = dict(
                    tag=tag, basis=basis, scheme="aflip999", amp=amp, h=h, dt=dt, steps=nsteps,
                    E_rel_final=E_rel, v_error_final=v_err, u_error_final=u_err,
                    max_disp_over_h=max_disp_h, cell_crossings_mean=float(np.mean(crossings)),
                    cell_crossings_max=int(np.max(crossings)), min_sv=min_sv, max_sv=max_sv,
                    min_Ft=min_ft, J_lower_bound=min_sv * min_sv * min_ft,
                    identity_rel_over_E0_max=max_id_e0,
                )
                print(f"  [cc-999] {tag:30s}: disp={max_disp_h:.2f}h cross={np.mean(crossings):.2f}({np.max(crossings)}) "
                      f"E_rel={E_rel:+.4f} v_err={v_err:.3f} u_err={u_err:.3e} J>={min_sv**2*min_ft:.3f} idE0={max_id_e0:.2e}")
    (out_dir / "summary.json").write_text(json.dumps(dict(termination="completed", elapsed_s=time.perf_counter()-t0, cases=cases), indent=2))
    print(f"Saved finite-amplitude AFLIP-0.999 to {out_dir / 'summary.json'}")


def run_coarse_error_spectrum():
    """Project final velocity error at h=12.5mm, dt=2.5us onto P_G2P P_P2G, ker(P_v), and amplitude-shape modes."""
    import td_cylinder_operator_spectrum as tcos
    h, dt = 0.0125, 2.5e-6
    rcond_pv = 1e-11
    ref_n128 = RUNS / "q4_ref_refined/r1/q4_n128_fields.npz"
    st0 = tc.initial_state(h, affine_start=False)
    x0, m, V0 = st0["x"].copy(), st0["m"], st0["V0"]
    times, _, vref = qrc.reference_from(ref_n128, np.column_stack((x0[:, 0] - tc.X0, x0[:, 1])))
    v_ref_end = tc.interp_ref(times, vref, tc.T_END)

    sc_dir = RUNS / "td_cylinder_schemes/r1"
    fz_ap = np.load(sc_dir / "apic_h0.0125_dt2.5e-06/final_state.npz")
    fz_af99 = np.load(sc_dir / "aflip99_h0.0125_dt2.5e-06/final_state.npz")
    v_apic, x_apic = fz_ap["v"], fz_ap["x"]
    v_af99, x_af99 = fz_af99["v"], fz_af99["x"]

    nx, ny = tcos.grid_dims(h)
    vnorm_ref = tc.werr(v_ref_end, np.zeros_like(v_ref_end), V0)
    m_tot = float(np.sum(m))
    v_tot = float(np.sum(V0))

    def split_err(v_num, x_num, label):
        err = v_num - v_ref_end
        # Build P2G-G2P filter & velocity-subspace scatter matrix P_v(x) on final coordinates x_num
        base = np.floor(x_num / h - 0.5).astype(np.int64)
        fx = x_num / h - base
        wx, wy = tc.bsp(fx[:, 0]), tc.bsp(fx[:, 1])
        w = (wx[tc._OI] * wy[tc._OJ]).T
        ri = base[:, 0, None] + tc._OI[None, :]
        rj = base[:, 1, None] + tc._OJ[None, :]
        mj = np.abs(rj)
        sgn = np.where(rj < 0, -1.0, 1.0)
        node = (ri * ny + mj).ravel()
        size = nx * ny
        wm = (w * m[:, None]).ravel()
        mass = tc._scatter(node, wm, size)
        occ = mass > 0
        axis = np.arange(nx) * ny

        en = err[:, None, :].repeat(9, axis=1)
        en[..., 1] *= sgn
        mom = np.stack([tc._scatter(node, wm * en[..., c].ravel(), size) for c in range(2)], axis=1)
        yg = np.zeros_like(mom)
        yg[occ] = mom[occ] / mass[occ, None]
        yg[axis, 1] = 0.0
        gp = yg[node].reshape(len(m), 9, 2)
        gp[..., 1] *= sgn
        err_smooth = np.einsum("pk,pka->pa", w, gp)
        err_subgrid = err - err_smooth

        # Direct orthogonal SVD projection onto velocity-scatter nullspace ker(P_v(x))
        ops = tcos.build_decoupled_operators({"x": x_num, "m": m}, h, nx, ny)
        e_wt = err * np.sqrt(m / m_tot)[:, None]
        g_null = np.zeros_like(e_wt)
        pv_res = []
        for j, key in enumerate(("Az", "Ar")):
            Pv = ops[key][:, 0::3]
            y_ls = np.linalg.lstsq(Pv.T, e_wt[:, j], rcond=rcond_pv)[0]
            g_null[:, j] = e_wt[:, j] - Pv.T @ y_ls
            pv_res.append(float(np.linalg.norm(Pv @ g_null[:, j])))
        err_ker_pv = float(np.linalg.norm(g_null))
        ker_pv_res = float(math.hypot(pv_res[0], pv_res[1]))

        e_tot = tc.werr(err, np.zeros_like(err), V0)
        e_sm = tc.werr(err_smooth, np.zeros_like(err), V0)
        e_sg = tc.werr(err_subgrid, np.zeros_like(err), V0)
        vnorm_num = tc.werr(v_num, np.zeros_like(err), V0)
        rho = float(np.sum(V0 * np.sum(v_num * v_ref_end, axis=1)) / (v_tot * vnorm_num * vnorm_ref))
        amp_err_sq = (vnorm_num - vnorm_ref) ** 2
        shape_err_sq = 2.0 * vnorm_num * vnorm_ref * (1.0 - rho)
        print(f"  [coarse-diag] {label:10s}: v_err={e_tot:.4e} | grid-smooth={e_sm:.4e} | sub-grid={e_sg:.4e} "
              f"({(e_sg/e_tot)**2*100:.1f}%) | ker(P_v)={err_ker_pv:.4e} (||P_v g||={ker_pv_res:.2e}) "
              f"| rho={rho:.5f} amp2={amp_err_sq:.3e} shp2={shape_err_sq:.3e}")
        return dict(
            v_err=e_tot, err_smooth=e_sm, err_subgrid=e_sg, subgrid_frac=(e_sg / e_tot) ** 2,
            err_ker_Pv=err_ker_pv, ker_Pv_frac_subgrid=(err_ker_pv / e_sg) ** 2,
            ker_Pv_frac_total=(err_ker_pv / e_tot) ** 2, ker_Pv_residual=ker_pv_res,
            ker_Pv_rcond=rcond_pv, coord_state="final",
            amp_ratio=vnorm_num / vnorm_ref, rho=rho, amp_err_sq=amp_err_sq, shape_err_sq=shape_err_sq,
        )

    print("\n=== Coarse-mesh h=12.5mm dt=2.5us error spectral decomposition ===")
    diag = dict(
        apic=split_err(v_apic, x_apic, "APIC"),
        aflip99=split_err(v_af99, x_af99, "AFLIP-0.99"),
    )
    (RUNS / "td_cylinder_schemes_supp_a999_20261218/coarse_error_diag.json").write_text(json.dumps(diag, indent=2))


if __name__ == "__main__":
    run_cc_aflip999()
    run_coarse_error_spectrum()
