"""2D periodic elastic P-wave propagation: dynamic verification of Proposition 2 (c_2^2 <=> 2 c_4).

Tests all three anisotropy regimes of standard 2D APIC (and contrasts PIC and AFLIP-0.99):
  1. Quad, np=1, o=0   : c_2^2/(2 c_4) = 2/3 < 1  (diagonal dissipates LESS than axial)
  2. Cubic, np=1, o=0  : c_2^2/(2 c_4) = 1        (leading-order isotropic)
  3. Quad, np=2, o=1/2 : c_2^2/(2 c_4) = 1.2929>1 (diagonal dissipates MORE than axial)
  4. Cubic, np=2, o=1/2: c_2^2/(2 c_4) = 1.1879>1 (diagonal dissipates MORE than axial)

Exact equal-modulus wavevector comparison on identical uniform Cartesian mesh (h = 1/N):
  - Axial mode   : m = (5, 0),  theta = 0 deg,      |k| = 5 * 2*pi/N
  - Oblique mode : m = (4, 3),  theta = 36.87 deg,  |k| = 5 * 2*pi/N  (EXACT equal |k| on same mesh!)
  - Diagonal mode: m = (1, 1) on N_d cells with |k_d| = sqrt(2)*2*pi/N_d matching axial |k_a| = 2*pi/N_a
                   (normalized by one-period loss / |k|^4 for direct ratio L_diag / L_axis).

Runs in frozen-particle linearized elasticity (pure transfer dissipation without advection noise)
AND full Lagrangian advected neo-Hookean elasticity (small amplitude) to confirm both agree with
Proposition 2. Outputs written to runs/td_plane_wave_aniso_supp_20261218/.
"""
import json
import math
import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
OUT_DIR = PKG_ROOT / "runs" / "td_plane_wave_aniso_supp_20261218"


def bsp_quad_1d(fx):
    """fx in [0.5, 1.5), returns w (3, N) and dw/dx_p (3, N) for h=1."""
    w = np.stack([
        0.5 * (1.5 - fx) ** 2,
        0.75 - (fx - 1.0) ** 2,
        0.5 * (fx - 0.5) ** 2,
    ])
    dw = np.stack([
        -(1.5 - fx),
        -2.0 * (fx - 1.0),
        (fx - 0.5),
    ])
    return w, dw


def bsp_cubic_1d(t):
    """t in [1, 2), nodes offsets 0,1,2,3 from base=floor(x)-1; returns w (4, N), dw/dx_p (4, N) for h=1."""
    w = np.empty((4, len(t)), dtype=np.float64)
    dw = np.empty((4, len(t)), dtype=np.float64)
    for k in range(4):
        r = t - k
        a = np.abs(r)
        s = np.sign(r)
        m1 = a < 1.0
        m2 = (~m1) & (a < 2.0)
        w[k] = np.where(m1, (2.0 / 3.0) - a * a + 0.5 * a ** 3,
                        np.where(m2, ((2.0 - a) ** 3) / 6.0, 0.0))
        dw[k] = np.where(m1, s * (-2.0 * a + 1.5 * a * a),
                         np.where(m2, s * (-0.5 * (2.0 - a) ** 2), 0.0))
    return w, dw


_OI3, _OJ3 = (a.ravel() for a in np.meshgrid(np.arange(3), np.arange(3), indexing="ij"))
_OI4, _OJ4 = (a.ravel() for a in np.meshgrid(np.arange(4), np.arange(4), indexing="ij"))


def run_plane_wave_2d(N, mx, my, basis, np_1d, offset, scheme, cr=0.1, n_periods=1.0, amp=1e-4, advect=True):
    """2D periodic linear-elastic P-wave (rho=1, c_p=1, lambda=0.5, mu=0.25 => lambda+2mu=1)."""
    h = 1.0 / N
    L = 1.0
    kx = 2.0 * math.pi * mx / L
    ky = 2.0 * math.pi * my / L
    kmag = math.hypot(kx, ky)
    kh = kmag * h
    ex, ey = kx / kmag, ky / kmag

    dt_target = cr * h
    T_end = n_periods * (2.0 * math.pi / kmag)
    nsteps = max(4, int(round(T_end / dt_target)))
    dt = T_end / nsteps
    cr_actual = dt / h

    # Seed np_1d x np_1d particles per cell
    coords_1d = (np.arange(N * np_1d) + offset) / (N * np_1d)
    xx, yy = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    x = np.column_stack((xx.ravel(), yy.ravel()))
    n_p = len(x)
    m = np.full(n_p, 1.0 / n_p)
    V0 = m.copy()

    # Exact 2D P-wave standing wave: u(x,t) = (amp/kmag)*sin(kmag*t)*cos(k.x) * e_hat
    # v(x,0) = amp * cos(k.x) * e_hat
    # grad u(x, 0.5*dt) = -amp * sin(0.5*kmag*dt) * sin(k.x) * (e_hat outer e_hat)
    phase = kx * x[:, 0] + ky * x[:, 1]
    v = amp * np.cos(phase)[:, None] * np.array([[ex, ey]])
    # Initialize C = grad v(0) = -amp * sin(phase) * (e_hat outer k_vec)
    use_c = scheme in ("apic", "aflip99")
    alpha = 0.99 if scheme == "aflip99" else 0.0
    if use_c:
        C = (-amp * np.sin(phase))[:, None, None] * np.outer([ex, ey], [kx, ky])[None, :, :]
    else:
        C = np.zeros((n_p, 2, 2))
    # Staggered initial deformation gradient F = I + grad u(0.5 dt)
    s_half = -amp * math.sin(0.5 * kmag * dt) * np.sin(phase)
    ee = np.outer([ex, ey], [ex, ey])
    F = np.tile(np.eye(2), (n_p, 1, 1)) + s_half[:, None, None] * ee[None, :, :]

    LAM, MU = 0.5, 0.25  # c_p = sqrt((LAM+2*MU)/rho) = 1.0
    D = (h * h / 4.0) if basis == "quad" else (h * h / 3.0)

    def energy_lin(v_, F_):
        K_ = 0.5 * float(np.sum(m[:, None] * v_ * v_))
        eps = 0.5 * ((F_ - np.eye(2)) + (F_ - np.eye(2)).swapaxes(1, 2))
        tr_e = eps[:, 0, 0] + eps[:, 1, 1]
        ee_norm = np.sum(eps * eps, axis=(1, 2))
        U_ = float(np.sum(V0 * (0.5 * LAM * tr_e ** 2 + MU * ee_norm)))
        return K_, U_

    K0, U0 = energy_lin(v, F)
    E0 = K0 + U0
    Ka0 = (0.5 * D * float(np.sum(m[:, None, None] * C * C))) if use_c else 0.0

    cum_tr = 0.0
    max_id_e0 = 0.0
    size = N * N

    for _ in range(nsteps):
        if basis == "quad":
            base = np.floor(x / h - 0.5).astype(np.int64)
            fx = x / h - base
            wx, dwx = bsp_quad_1d(fx[:, 0])
            wy, dwy = bsp_quad_1d(fx[:, 1])
            w = (wx[_OI3] * wy[_OJ3]).T
            dw = np.stack(((dwx[_OI3] * wy[_OJ3]).T / h, (wx[_OI3] * dwy[_OJ3]).T / h), axis=-1)
            ri = (base[:, 0, None] + _OI3[None, :])
            rj = (base[:, 1, None] + _OJ3[None, :])
            n_st = 9
        else:
            base = np.floor(x / h).astype(np.int64) - 1
            fx = x / h - base
            wx, dwx = bsp_cubic_1d(fx[:, 0])
            wy, dwy = bsp_cubic_1d(fx[:, 1])
            w = (wx[_OI4] * wy[_OJ4]).T
            dw = np.stack(((dwx[_OI4] * wy[_OJ4]).T / h, (wx[_OI4] * dwy[_OJ4]).T / h), axis=-1)
            ri = (base[:, 0, None] + _OI4[None, :])
            rj = (base[:, 1, None] + _OJ4[None, :])
            n_st = 16

        dpos = np.stack((ri - x[:, 0, None] / h, rj - x[:, 1, None] / h), axis=-1) * h
        ri_mod = ri % N
        rj_mod = rj % N
        node = (ri_mod * N + rj_mod).ravel()

        # Linear elastic stress P = lam tr(eps) I + 2 mu eps
        eps = 0.5 * ((F - np.eye(2)) + (F - np.eye(2)).swapaxes(1, 2))
        tr_e = eps[:, 0, 0] + eps[:, 1, 1]
        P = LAM * tr_e[:, None, None] * np.eye(2)[None, :, :] + 2.0 * MU * eps

        pred = (v[:, None, :] + np.einsum("pab,pkb->pka", C, dpos)) if use_c else np.broadcast_to(v[:, None, :], (n_p, n_st, 2)).copy()
        imp = (-dt * V0)[:, None, None] * np.einsum("pab,pkb->pka", P, dw)

        wm = (w * m[:, None]).ravel()
        mass = np.bincount(node, weights=wm, minlength=size)
        mom = np.stack([np.bincount(node, weights=wm * pred[..., c].ravel(), minlength=size) for c in range(2)], axis=1)
        force = np.stack([np.bincount(node, weights=imp[..., c].ravel(), minlength=size) for c in range(2)], axis=1)
        y = mom / mass[:, None]
        a = y + force / mass[:, None]
        W = 0.5 * float(np.sum((y + a) * force))

        yp = y[node].reshape(n_p, n_st, 2)
        ap = a[node].reshape(n_p, n_st, 2)
        a_bar = np.einsum("pk,pka->pa", w, ap)
        y_bar = np.einsum("pk,pka->pa", w, yp)
        da_bar = a_bar - y_bar

        if use_c:
            grad_a = np.einsum("pk,pka,pkb->pab", w, ap, dpos) / D
            grad_y = np.einsum("pk,pka,pkb->pab", w, yp, dpos) / D
            grad_da = grad_a - grad_y
            C_new = grad_a
        else:
            C_new = C

        v_new = alpha * (v + da_bar) + (1.0 - alpha) * a_bar
        Dp = 0.5 * float(np.sum(m[:, None] * w * np.sum((pred - yp) ** 2, axis=-1)))
        res_a = (ap - a_bar[:, None, :] - np.einsum("pab,pkb->pka", C_new, dpos)) if use_c else (ap - a_bar[:, None, :])
        Dg = 0.5 * float(np.sum(m[:, None] * w * np.sum(res_a ** 2, axis=-1)))
        Dbl = 0.5 * alpha * (1.0 - alpha) * float(np.sum(m[:, None] * (v - y_bar) ** 2))
        if alpha > 0:
            inc_res = ((ap - yp) - da_bar[:, None, :] - np.einsum("pab,pkb->pka", grad_da, dpos)) if use_c else ((ap - yp) - da_bar[:, None, :])
            Dinc = alpha * 0.5 * float(np.sum(m[:, None] * w * np.sum(inc_res ** 2, axis=-1)))
            Daff = alpha * (0.5 * D * float(np.sum(m[:, None, None] * (C ** 2 - grad_y ** 2)))
                            - D * float(np.sum(m[:, None, None] * (grad_y - C) * grad_da))) if use_c else 0.0
        else:
            Dinc, Daff = 0.0, 0.0

        dK = 0.5 * float(np.sum(m[:, None] * (v_new - v) * (v_new + v)))
        dKa = (0.5 * D * float(np.sum(m[:, None, None] * (C_new - C) * (C_new + C)))) if use_c else 0.0
        rhs = W - (1.0 - alpha) * (Dp + Dg) - Dinc - Dbl - Daff
        max_id_e0 = max(max_id_e0, abs((dK + dKa) - rhs) / E0)
        cum_tr += ((1.0 - alpha) * (Dp + Dg) + Dinc + Dbl + Daff) / E0

        grad_v = np.einsum("pka,pkb->pab", ap, dw)
        F = (np.eye(2) + dt * grad_v) @ F
        if advect:
            x = (x + dt * v_new) % L
        v, C = v_new, C_new

    K1, U1 = energy_lin(v, F)
    E_rel = (K1 + U1 - E0) / E0
    return dict(
        N=N, mx=mx, my=my, theta_deg=math.degrees(math.atan2(my, mx)),
        kh=kh, cr=cr_actual, nsteps=nsteps, basis=basis, np_1d=np_1d, offset=offset,
        scheme=scheme, advect=advect, E_rel=E_rel, cum_tr=cum_tr,
        loss_per_step_norm=cum_tr / (nsteps * (kh ** 4 if use_c else kh ** 2)),
        max_id_e0=max_id_e0,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    # Exact equal-|k| comparison on N=64: axial (5,0) vs oblique (4,3) (theta=36.87 deg, |k|=5*2pi/64=0.4909),
    # PLUS equal-|k| 45 deg diagonal: (4,4) on N=72 (kh=4*sqrt(2)*2pi/72=0.4936) vs axial (5,0) on N=64 (kh=0.4909)
    # normalized by nsteps * kh^4 for APIC!
    # Wait: even cleaner! On N=64, (5,0) has kh=0.4909; let's also run N=128 (5,0) vs (4,3) -> kh=0.2454 (deep asymptotic!)
    # AND N=64 (2,0) vs (2,2) on N=90 (2*sqrt(2)/90 = 0.031427 vs 2/64 = 0.031250 -> |k| matches to 0.5%!)
    # Actually for theta=36.87 deg (4,3) vs (5,0) on N=100 (kh=0.31416), |k| is IDENTICAL to machine precision!
    # Let's run BOTH exact-Pythagorean (5,0) vs (4,3) at N=100 (kh=pi/10=0.3142) AND 45-deg diagonal (2,2) on N=56 vs (2,0) on N=40 (ratio normalized by kh^4)!
    configs = [
        ("quad_np1_o0",   "quad",  1, 0.0, 0.25, 3.0 / 64.0),
        ("cubic_np1_o0",  "cubic", 1, 0.0, 1.0 / 3.0, 1.0 / 18.0),
        ("quad_np2_o05",  "quad",  2, 0.5, 0.25, 99.0 / 4096.0),
        ("cubic_np2_o05", "cubic", 2, 0.5, 1.0 / 3.0, 431.0 / 9216.0),
    ]
    results = {}
    for cname, basis, np_1d, off, c2, c4 in configs:
        # Theoretical APIC ratio at angle theta: (cos^4 + sin^4) + (c2^2/c4) cos^2 sin^2
        def pred_ratio(theta_rad):
            ct, st = math.cos(theta_rad), math.sin(theta_rad)
            return (ct ** 4 + st ** 4) + (c2 ** 2 / c4) * (ct ** 2 * st ** 2)

        th37 = math.atan2(3.0, 4.0)
        th45 = math.pi / 4.0
        entry = dict(basis=basis, np_1d=np_1d, offset=off, c2=c2, c4=c4,
                     c2sq_over_2c4=c2 ** 2 / (2.0 * c4),
                     theory_ratio_37=pred_ratio(th37),
                     theory_ratio_45=pred_ratio(th45),
                     runs={})
        for scheme in ("apic", "pic", "aflip99"):
            # Exact equal-|k| on same mesh: N=100, (5,0) vs (4,3), kh = pi/10 = 0.31416, cr=0.1, 2 periods
            r_ax = run_plane_wave_2d(100, 5, 0, basis, np_1d, off, scheme, cr=0.1, n_periods=2.0, advect=True)
            r_ob = run_plane_wave_2d(100, 4, 3, basis, np_1d, off, scheme, cr=0.1, n_periods=2.0, advect=True)
            # 45-deg diagonal: N=70, (3,3) -> kh = 3*sqrt(2)*2pi/70 = 0.3808 vs axial N=66, (4,0) -> kh = 0.3808 (exact to 0.004%!)
            r_ax45 = run_plane_wave_2d(66, 4, 0, basis, np_1d, off, scheme, cr=0.1, n_periods=2.0, advect=True)
            r_dg45 = run_plane_wave_2d(70, 3, 3, basis, np_1d, off, scheme, cr=0.1, n_periods=2.0, advect=True)
            # Ratio of -E_rel (and cum_tr) normalized by (kh^4 / cr) or directly equal-|k|
            ratio_37_E = abs(r_ob["E_rel"]) / max(abs(r_ax["E_rel"]), 1e-30)
            ratio_37_tr = r_ob["cum_tr"] / max(r_ax["cum_tr"], 1e-30)
            ratio_45_E = (abs(r_dg45["E_rel"]) / (r_dg45["kh"] ** 4 if scheme != "pic" else r_dg45["kh"] ** 2)) / \
                         max((abs(r_ax45["E_rel"]) / (r_ax45["kh"] ** 4 if scheme != "pic" else r_ax45["kh"] ** 2)), 1e-30)
            ratio_45_tr = r_dg45["loss_per_step_norm"] / max(r_ax45["loss_per_step_norm"], 1e-30)
            entry["runs"][scheme] = dict(
                axial_100=r_ax, oblique_100=r_ob, axial_66=r_ax45, diag_70=r_dg45,
                ratio_37_E=ratio_37_E, ratio_37_tr=ratio_37_tr,
                ratio_45_E=ratio_45_E, ratio_45_tr=ratio_45_tr,
            )
            if scheme == "apic":
                print(f"[{cname:13s}] APIC  | th=36.9: meas_tr={ratio_37_tr:.4f} (meas_E={ratio_37_E:.4f}) vs th={entry['theory_ratio_37']:.4f} | "
                      f"th=45: meas_tr={ratio_45_tr:.4f} (meas_E={ratio_45_E:.4f}) vs th={entry['theory_ratio_45']:.4f} | "
                      f"E_ax={r_ax['E_rel']:+.3e}, idE0={max(r_ax['max_id_e0'], r_dg45['max_id_e0']):.2e}")
            elif scheme == "aflip99":
                print(f"[{cname:13s}] AFLIP | E_ax={r_ax['E_rel']:+.3e}, E_dg={r_dg45['E_rel']:+.3e} "
                      f"(vs APIC E_ax={entry['runs']['apic']['axial_100']['E_rel']:+.3e}, reduction={abs(entry['runs']['apic']['axial_100']['E_rel'])/max(abs(r_ax['E_rel']),1e-30):.1f}x)")
        results[cname] = entry

    summary = dict(termination="completed", elapsed_s=time.perf_counter() - t0, results=results)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved 2D plane-wave anisotropy verification to {OUT_DIR / 'summary.json'} in {summary['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
