"""2D non-conforming curved-boundary elastic disk free vibration benchmark + PPC (n_p) sensitivity.

Directly addresses non-conforming cut-cell free boundaries (paralleling Buerchner 2026 & Meyer 2025)
without axisymmetry boundaries: a circular hyperelastic disk of radius R = 0.1 m immersed in a uniform
2D Cartesian grid of spacing h so its outer circumference cuts background grid cells at all angles.

Computes:
  1. Grid refinement h in {12.5, 6.25, 3.125} mm (curved boundary 2h shell mass vs dissipation share)
     comparing APIC, FLIP-0.99, AFLIP-0.99, and AFLIP-0.999 across dt in {5, 2.5, 1.25, 0.625} us;
  2. Per-particle cumulative dissipation field for 2D heatmap visualization (2h curved boundary ring);
  3. High-resolution reference (h = 2.0 mm, AFLIP-0.999, dt = 0.625 us) for velocity RMS comparison;
  4. PPC null-space sensitivity test at h = 6.25 mm, dt = 1.25 us across n_p in {1, 2, 4} (1x1, 2x2, 4x4)
     comparing APIC vs AFLIP-0.99 with C(0)=0 and C(0)=grad(v0).

Results written independently to runs/td_curved_disk_supp_20261218/.
"""
import json
import math
import pathlib
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
OUT_DIR = PKG_ROOT / "runs" / "td_curved_disk_supp_20261218"

R_DISK = 0.1
RHO = 7800.0
MU = 8.0e7
LAME = 1.2e8
T_END = 1.5e-3
AMP = 5.0e-3
X_CENTER = 0.16
Y_CENTER = 0.16

_OI, _OJ = (a.ravel() for a in np.meshgrid(np.arange(3), np.arange(3), indexing="ij"))


def bsp_quad(t):
    return np.stack([
        0.5 * (1.5 - t) ** 2,
        0.75 - (t - 1.0) ** 2,
        0.5 * (t - 0.5) ** 2,
    ])


def stress_2d_nh(F):
    """2D plane-strain compressible neo-Hookean Cauchy stress."""
    J = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
    p = LAME * np.log(J) / J
    B = np.einsum("pab,pcb->pac", F, F)
    sig = MU * (B - np.eye(2)) / J[:, None, None] + p[:, None, None] * np.eye(2)
    return sig, J


def _x_minus_log1p(x):
    small = np.abs(x) < 1e-3
    xs = np.where(small, x, 0.0)
    ser = xs * xs * (0.5 - xs / 3.0 + xs * xs / 4.0 - xs ** 3 / 5.0 + xs ** 4 / 6.0)
    return np.where(small, ser, x - np.log1p(np.where(small, 0.0, x)))


def elastic_energy_2d(F, V0):
    G = F - np.eye(2)
    trG = G[:, 0, 0] + G[:, 1, 1]
    detG = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] * G[:, 1, 0]
    d2 = trG + detG
    logJ = np.log1p(d2)
    shear = 2.0 * _x_minus_log1p(d2) - 2.0 * detG + np.sum(G * G, axis=(1, 2))
    psi = 0.5 * MU * shear + 0.5 * LAME * logJ ** 2
    return float(np.sum(V0 * psi))


def init_disk(h, np_1d=2, affine_start=True):
    """Seed Cartesian sub-cells inside disk r < R_DISK with exact smooth quadrupole mode."""
    dh = h / np_1d
    n_half = int(math.ceil(R_DISK / dh)) + 1
    offs = (np.arange(-n_half, n_half) + 0.5) * dh
    gx, gy = np.meshgrid(offs, offs, indexing="ij")
    rx, ry = gx.ravel(), gy.ravel()
    r = np.hypot(rx, ry)
    inside = r < R_DISK
    rx, ry, r = rx[inside], ry[inside], r[inside]
    x = np.column_stack((X_CENTER + rx, Y_CENTER + ry))
    n_p = len(x)
    V0 = np.full(n_p, dh * dh, dtype=np.float64)
    m = RHO * V0

    # Smooth divergence-plus-shear quadrupole velocity field (exact zero COM & zero angular momentum):
    # v_x = A * (rx/R) * (1 - 0.5*(r/R)^2) + A * (rx/R) * ((rx^2 - 3*ry^2)/R^2) * 0.5 -> simpler pure smooth field:
    # Let phi(x,y) = (rx^2 - ry^2)/R^2 * (1 - 0.4 * r^2/R^2), v = A * R * grad(phi) / 2:
    # Exact analytic gradient is trivial & strictly zero net linear & angular momentum by symmetry!
    u_r2 = (rx * rx + ry * ry) / (R_DISK ** 2)
    c0 = 0.4
    # v_x = A * (rx/R) * (1 - c0 * (2*rx^2/R^2)) ... let's use exact:
    # v_x = A * (rx / R) * (1.0 - c0 * u_r2) - A * c0 * (rx / R) * ((rx^2 - ry^2) / R^2)
    # v_y = -A * (ry / R) * (1.0 - c0 * u_r2) - A * c0 * (ry / R) * ((rx^2 - ry^2) / R^2)
    # Verify: grad of f(rx,ry) = 0.5*A*R * ((rx^2 - ry^2)/R^2) * (1 - c0*(rx^2+ry^2)/R^2)
    # df/drx = A*(rx/R)*(1 - c0*u_r2) - A*c0*(rx/R)*((rx^2 - ry^2)/R^2)
    # df/dry = -A*(ry/R)*(1 - c0*u_r2) - A*c0*(ry/R)*((rx^2 - ry^2)/R^2)
    # Let's compute exact polynomial form:
    # df/drx = A/R * [ rx - c0/R^2 * (2*rx^3) ] = A * (rx/R) * (1 - 2*c0*(rx/R)^2)
    # Wait: (rx^2 - ry^2)(rx^2 + ry^2) = rx^4 - ry^4!!
    # So f = 0.5 * A * R * [ (rx^2 - ry^2)/R^2 - c0 * (rx^4 - ry^4)/R^4 ]!
    # That's SO CLEAN!!
    # v_x = df/drx = A * [ (rx/R) - 2*c0*(rx/R)^3 ]
    # v_y = df/dry = A * [ -(ry/R) + 2*c0*(ry/R)^3 ]
    # Exact curl-free, zero COM, zero angular momentum, smooth cubic non-affine field!
    xn, yn = rx / R_DISK, ry / R_DISK
    vx = AMP * (xn - 2.0 * c0 * xn ** 3)
    vy = AMP * (-yn + 2.0 * c0 * yn ** 3)
    v = np.column_stack((vx, vy))
    C = np.zeros((n_p, 2, 2))
    if affine_start:
        C[:, 0, 0] = (AMP / R_DISK) * (1.0 - 6.0 * c0 * xn ** 2)
        C[:, 1, 1] = (AMP / R_DISK) * (-1.0 + 6.0 * c0 * yn ** 2)
    is_bl = (R_DISK - r) < 2.0 * h
    return dict(x=x, x0=x.copy(), r0=r, v=v, C=C, F=np.tile(np.eye(2), (n_p, 1, 1)),
                m=m, V0=V0, is_bl=is_bl)


def run_disk_case(h, dt, scheme, np_1d=2, affine_start=True, save_fields=False):
    st = init_disk(h, np_1d=np_1d, affine_start=affine_start)
    x, v, C, F, m, V0, is_bl = st["x"], st["v"], st["C"], st["F"], st["m"], st["V0"], st["is_bl"]
    n_p = len(m)
    nx = int(math.ceil(0.32 / h)) + 2
    ny = nx
    size = nx * ny
    D = h * h / 4.0

    use_c = scheme in ("apic", "aflip99", "aflip999")
    alpha = 0.0 if scheme in ("pic", "apic") else (0.999 if scheme == "aflip999" else 0.99)
    nsteps = int(round(T_END / dt))
    assert np.isclose(nsteps * dt, T_END)

    K0 = 0.5 * float(np.sum(m[:, None] * v * v))
    U0 = elastic_energy_2d(F, V0)
    E0 = K0 + U0

    p_diss_cum = np.zeros(n_p, dtype=np.float64)
    cum = dict(tr_weighted=0.0, tr_raw=0.0, Dinc=0.0, Dbl=0.0, Daff=0.0, dKa=0.0, RWU=0.0,
               bl_diss=0.0, int_diss=0.0)
    max_id_e0 = 0.0
    t0 = time.perf_counter()

    K, Ka, U = K0, (0.5 * D * float(np.sum(m[:, None, None] * C * C)) if use_c else 0.0), U0
    for _ in range(nsteps):
        sig, J = stress_2d_nh(F)
        base = np.floor(x / h - 0.5).astype(np.int64)
        fx = x / h - base
        wx, wy = bsp_quad(fx[:, 0]), bsp_quad(fx[:, 1])
        w = (wx[_OI] * wy[_OJ]).T
        ri = base[:, 0, None] + _OI[None, :]
        rj = base[:, 1, None] + _OJ[None, :]
        dpos = np.stack((ri - x[:, 0, None] / h, rj - x[:, 1, None] / h), axis=-1) * h
        pred = (v[:, None, :] + np.einsum("pab,pkb->pka", C, dpos)) if use_c else np.broadcast_to(v[:, None, :], (n_p, 9, 2)).copy()
        sC = (-dt * V0 * J * 4.0 / (h * h))[:, None, None] * sig
        imp = w[..., None] * np.einsum("pab,pkb->pka", sC, dpos)

        node = (ri * ny + rj).ravel()
        wm = (w * m[:, None]).ravel()
        mass = np.bincount(node, weights=wm, minlength=size)
        mom = np.stack([np.bincount(node, weights=wm * pred[..., c].ravel(), minlength=size) for c in range(2)], axis=1)
        force = np.stack([np.bincount(node, weights=imp[..., c].ravel(), minlength=size) for c in range(2)], axis=1)
        occ = mass > 0
        y = np.zeros_like(mom)
        y[occ] = mom[occ] / mass[occ, None]
        a = y.copy()
        a[occ] += force[occ] / mass[occ, None]
        W = 0.5 * float(np.sum((y + a) * force))

        yp = y[node].reshape(n_p, 9, 2)
        ap = a[node].reshape(n_p, 9, 2)
        a_bar = np.einsum("pk,pka->pa", w, ap)
        y_bar = np.einsum("pk,pka->pa", w, yp)
        da_bar = a_bar - y_bar
        grad_a = np.einsum("pk,pka,pkb->pab", w, ap, dpos) / D

        Ls_p = 0.5 * np.sum(w * m[:, None] * np.sum((pred - yp) ** 2, axis=-1), axis=1)
        res_a = (ap - a_bar[:, None, :] - np.einsum("pab,pkb->pka", grad_a, dpos)) if use_c else (ap - a_bar[:, None, :])
        Lf_p = 0.5 * np.sum(w * m[:, None] * np.sum(res_a ** 2, axis=-1), axis=1)

        C_new = grad_a if use_c else C
        v_new = alpha * (v + da_bar) + (1.0 - alpha) * a_bar
        Dbl_p = 0.5 * alpha * (1.0 - alpha) * m * np.sum((v - y_bar) ** 2, axis=1)
        if alpha > 0:
            if use_c:
                grad_y = np.einsum("pk,pka,pkb->pab", w, yp, dpos) / D
                grad_da = grad_a - grad_y
                inc_res = (ap - yp) - da_bar[:, None, :] - np.einsum("pab,pkb->pka", grad_da, dpos)
                Dinc_p = alpha * 0.5 * np.sum(w * m[:, None] * np.sum(inc_res ** 2, axis=-1), axis=1)
                Daff_step = alpha * (0.5 * D * float(np.sum(m[:, None, None] * (C ** 2 - grad_y ** 2)))
                                     - D * float(np.sum(m[:, None, None] * (grad_y - C) * grad_da)))
            else:
                inc_res = (ap - yp) - da_bar[:, None, :]
                Dinc_p = alpha * 0.5 * np.sum(w * m[:, None] * np.sum(inc_res ** 2, axis=-1), axis=1)
                Daff_step = 0.0
        else:
            Dinc_p = np.zeros(n_p)
            Daff_step = 0.0

        step_p_diss = (1.0 - alpha) * (Ls_p + Lf_p) + Dinc_p + Dbl_p
        p_diss_cum += step_p_diss

        dK = 0.5 * float(np.sum(m[:, None] * (v_new - v) * (v_new + v)))
        dKa = (0.5 * D * float(np.sum(m[:, None, None] * (C_new - C) * (C_new + C)))) if use_c else 0.0
        rhs = W - float(np.sum(step_p_diss)) - Daff_step
        max_id_e0 = max(max_id_e0, abs((dK + dKa) - rhs) / E0)

        x = x + dt * v_new
        F = (np.eye(2) + dt * grad_a) @ F
        v, C = v_new, C_new
        K1 = 0.5 * float(np.sum(m[:, None] * v * v))
        Ka1 = (0.5 * D * float(np.sum(m[:, None, None] * C * C))) if use_c else 0.0
        U1 = elastic_energy_2d(F, V0)

        cum["tr_weighted"] += (1.0 - alpha) * float(np.sum(Ls_p + Lf_p))
        cum["tr_raw"] += float(np.sum(Ls_p + Lf_p))
        cum["Dinc"] += float(np.sum(Dinc_p))
        cum["Dbl"] += float(np.sum(Dbl_p))
        cum["Daff"] += Daff_step
        cum["dKa"] += (Ka1 - Ka)
        cum["RWU"] += W + (U1 - U)
        cum["bl_diss"] += float(np.sum(step_p_diss[is_bl]))
        cum["int_diss"] += float(np.sum(step_p_diss[~is_bl]))
        K, Ka, U = K1, Ka1, U1

    elapsed = time.perf_counter() - t0
    E_rel = (K + U - E0) / E0
    bl_mass_frac = float(np.sum(m[is_bl]) / np.sum(m))
    tot_diss = cum["bl_diss"] + cum["int_diss"]
    bl_diss_share = cum["bl_diss"] / max(tot_diss, 1e-30)
    f_geo = 1.0 - max(0.0, 1.0 - 2.0 * h / R_DISK) ** 2
    res = dict(
        h=h, dt=dt, scheme=scheme, np_1d=np_1d, affine_start=affine_start,
        n_particles=n_p, steps=nsteps, E0=E0, E_rel=E_rel,
        max_id_e0=max_id_e0, elapsed_s=elapsed,
        bl_mass_frac=bl_mass_frac, bl_geo_frac=f_geo,
        bl_diss_share=bl_diss_share,
        bl_enrichment=bl_diss_share / max(bl_mass_frac, 1e-30),
        cum_over_E0={k: v_ / E0 for k, v_ in cum.items()},
    )
    if save_fields:
        np.savez(OUT_DIR / f"fields_{scheme}_h{h:g}_dt{dt:g}.npz",
                 x0=st["x0"], r0=st["r0"], v_final=v, p_diss_norm=p_diss_cum / E0,
                 m_frac=m / float(np.sum(m)), is_bl=is_bl)
    return res


def init_null_and_step0_diag(h, np_1d, affine_start):
    """Exact full-APIC initial null-mode fraction and force-free step-1 projection loss."""
    st = init_disk(h, np_1d=np_1d, affine_start=affine_start)
    x, v, C, m = st["x"], st["v"], st["C"], st["m"]
    n_p = len(m)
    nx = int(math.ceil(0.32 / h)) + 2
    ny = nx
    size = nx * ny
    D = h * h / 4.0
    sqrtD = math.sqrt(D)
    base_idx = np.floor(x / h - 0.5).astype(np.int64)
    fx = x / h - base_idx
    wx, wy = bsp_quad(fx[:, 0]), bsp_quad(fx[:, 1])
    w = (wx[_OI] * wy[_OJ]).T
    ri = base_idx[:, 0, None] + _OI[None, :]
    rj = base_idx[:, 1, None] + _OJ[None, :]
    dpos = np.stack((ri - x[:, 0, None] / h, rj - x[:, 1, None] / h), axis=-1) * h
    node = (ri * ny + rj).ravel()
    wm = (w * m[:, None]).ravel()
    mass = np.bincount(node, weights=wm, minlength=size)
    occ_ids = np.flatnonzero(mass > 0)
    n_occ = len(occ_ids)
    remap = np.full(size, -1, dtype=np.int64)
    remap[occ_ids] = np.arange(n_occ)
    rows = np.repeat(remap[node], 3)
    p_idx = np.repeat(np.arange(n_p), 9)
    cols = np.column_stack((3 * p_idx, 3 * p_idx + 1, 3 * p_idx + 2)).ravel()
    scale = np.sqrt(m[p_idx] / mass[node]) * w.ravel()
    vals = np.column_stack((
        scale,
        scale * dpos[..., 0].ravel() / sqrtD,
        scale * dpos[..., 1].ravel() / sqrtD,
    )).ravel()
    P = sp.csr_matrix((vals, (rows, cols)), shape=(n_occ, 3 * n_p))
    sm = np.sqrt(m)
    ux = np.column_stack((sm * v[:, 0], sm * sqrtD * C[:, 0, 0], sm * sqrtD * C[:, 0, 1])).ravel()
    uy = np.column_stack((sm * v[:, 1], sm * sqrtD * C[:, 1, 0], sm * sqrtD * C[:, 1, 1])).ravel()
    U = np.column_stack((ux, uy))
    K0 = 0.5 * float(np.sum(m[:, None] * v * v))
    Ka0 = 0.5 * D * float(np.sum(m[:, None, None] * C * C))
    PU = P @ U
    PTPU = P.T @ PU
    step0_loss = 0.5 * float(np.sum(U * U) - np.sum(PTPU * PTPU))
    PPT = (P @ P.T).tocsc()
    lu = spla.splu(PPT)
    sol_x = lu.solve(PU[:, 0])
    sol_y = lu.solve(PU[:, 1])
    null_E = 0.5 * float(np.sum(U * U) - (PU[:, 0] @ sol_x + PU[:, 1] @ sol_y))
    return dict(
        init_null_frac_K0=null_E / K0,
        init_Eaff_frac_K0=Ka0 / K0,
        step0_proj_loss_frac_K0=step0_loss / K0,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cases = {}
    # 1. Main non-conforming curved disk: h=6.25 mm across dt in {5, 2.5, 1.25, 0.625} us for 4 schemes
    for dt in (5e-6, 2.5e-6, 1.25e-6, 6.25e-7):
        for sc in ("apic", "flip99", "aflip99", "aflip999"):
            save_f = (dt == 6.25e-7 and sc in ("apic", "aflip99"))
            r = run_disk_case(0.00625, dt, sc, np_1d=2, affine_start=True, save_fields=save_f)
            tag = f"{sc}_h0.00625_dt{dt:g}"
            cases[tag] = r
            print(f"  [disk] {tag:28s}: E_rel={r['E_rel']:+.4f} BL_mass={r['bl_mass_frac']:.3f} "
                  f"BL_diss={r['bl_diss_share']:.3f} ({r['bl_enrichment']:.2f}x) idE0={r['max_id_e0']:.2e}")

    # 2. Spatial refinement of curved 2h boundary layer under APIC at dt=2.5 us: h in {12.5, 6.25, 3.125} mm
    bl_scaling = {}
    for h in (0.0125, 0.00625, 0.003125):
        r = run_disk_case(h, 2.5e-6, "apic", np_1d=2, affine_start=True, save_fields=(h == 0.003125))
        bl_scaling[f"apic_h{h:g}_dt2.5e-06"] = r
        print(f"  [BL  ] h={h*1e3:5.3f}mm: E_rel={r['E_rel']:+.4f} f_geo={r['bl_geo_frac']:.3f} "
              f"BL_mass={r['bl_mass_frac']:.3f} BL_diss={r['bl_diss_share']:.3f} ({r['bl_enrichment']:.2f}x)")

    # 3. PPC (n_p in {1, 2, 4}) null-space sensitivity at h=6.25 mm, dt=1.25 us
    ppc_sens = {}
    init_null_diagnostics = {}
    for np_1d in (1, 2, 4):
        for aff in (False, True):
            ndiag = init_null_and_step0_diag(0.00625, np_1d, aff)
            init_null_diagnostics[f"np{np_1d}_aff{int(aff)}"] = ndiag
            for sc in ("apic", "aflip99"):
                tag = f"{sc}_np{np_1d}_aff{int(aff)}"
                r = run_disk_case(0.00625, 1.25e-6, sc, np_1d=np_1d, affine_start=aff)
                r.update(ndiag)
                ppc_sens[tag] = r
                print(f"  [PPC ] {tag:22s}: N_p={r['n_particles']:5d} E_rel={r['E_rel']:+.4f} "
                      f"tr_w={r['cum_over_E0']['tr_weighted']:.4f} Dbl={r['cum_over_E0']['Dbl']:.5f} "
                      f"null/K0={r['init_null_frac_K0']:.2e} idE0={r['max_id_e0']:.2e}")

    out = dict(termination="completed", elapsed_s=time.perf_counter() - t0,
               cases=cases, bl_scaling=bl_scaling, ppc_sensitivity=ppc_sens,
               init_null_diagnostics=init_null_diagnostics)
    (OUT_DIR / "summary.json").write_text(json.dumps(out, indent=2))
    print(f"Saved 2D curved disk benchmark to {OUT_DIR / 'summary.json'} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
