"""2D elastic colliding disks and oblique large-rotation benchmark.

2D plane-strain compressible neo-Hookean elastic disks (quadratic B-spline UL MLS-MPM, float64):
  R = 0.2 m, rho = 1000 kg/m^3, E = 1000 Pa, nu = 0.3 (mu = 384.615 Pa, lam = 576.923 Pa, c_p = 1.1602 m/s),
  domain [0, 1.6] x [0, 1.6] m, h = 0.025 m, 2x2 particles/cell (approx. 1608 total particles).
Subcases:
  2A. Head-on collision (b = 0): centers (0.50, 0.80) and (1.10, 0.80), v_x = +/- 0.15 m/s, t_end = 2.5 s.
      Tests PIC, FLIP-0.99, APIC, AFLIP-0.99, AFLIP-0.999 across dt in {4e-3, 2e-3, 1e-3, 5e-4} s.
      Archives full time histories at dt = 1e-3 s separating contact-window projection dissipation
      from post-rebound free-flight transfer cooling, plus restitution ratio e_rest = |v_sep| / v0.
  2B. Oblique off-center collision (b = 0.20 m = R): centers (0.50, 0.70) and (1.10, 0.90),
      v_x = +/- 0.15 m/s, dt = 1e-3 s, t_end = 4.5 s (large rigid rotation + deformation).
      Tests total linear & angular momentum conservation and energy preservation, and saves snapshots.

Strictly standalone; writes only to runs/td_colliding_disks_supp_20261219/.
"""
import concurrent.futures
import json
import math
import os
import pathlib
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
OUT_DIR = PKG_ROOT / "runs" / "td_colliding_disks_supp_20261219"

R_DISK = 0.2
RHO = 1000.0
E_MOD = 1000.0
NU = 0.3
MU = E_MOD / (2.0 * (1.0 + NU))
LAME = E_MOD * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
CP = math.sqrt((LAME + 2.0 * MU) / RHO)

DOMAIN_L = 1.6
H = 0.025
NP_1D = 2
V0_SPEED = 0.15

_OI, _OJ = (a.ravel() for a in np.meshgrid(np.arange(3), np.arange(3), indexing="ij"))


def bsp_quad(t):
    return np.stack([0.5 * (1.5 - t) ** 2, 0.75 - (t - 1.0) ** 2, 0.5 * (t - 0.5) ** 2])


def stress_2d_nh(F):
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


def init_two_disks(c1, c2, v1, v2):
    dh = H / NP_1D
    nh = int(math.ceil(R_DISK / dh)) + 1
    offs = (np.arange(-nh, nh) + 0.5) * dh
    gx, gy = np.meshgrid(offs, offs, indexing="ij")
    rx, ry = gx.ravel(), gy.ravel()
    inside = (rx * rx + ry * ry) < R_DISK * R_DISK
    rx, ry = rx[inside], ry[inside]
    n_one = len(rx)

    x1 = np.column_stack((c1[0] + rx, c1[1] + ry))
    x2 = np.column_stack((c2[0] + rx, c2[1] + ry))
    x = np.vstack((x1, x2))
    rel = np.vstack((np.column_stack((rx, ry)), np.column_stack((rx, ry))))
    disk_id = np.concatenate((np.zeros(n_one, dtype=np.int64), np.ones(n_one, dtype=np.int64)))

    v1_arr = np.tile(np.asarray(v1, dtype=np.float64), (n_one, 1))
    v2_arr = np.tile(np.asarray(v2, dtype=np.float64), (n_one, 1))
    v = np.vstack((v1_arr, v2_arr))
    n_p = len(x)
    V0 = np.full(n_p, dh * dh, dtype=np.float64)
    m = RHO * V0
    C = np.zeros((n_p, 2, 2), dtype=np.float64)
    F = np.tile(np.eye(2), (n_p, 1, 1))
    return dict(x=x, x0=x.copy(), rel0=rel, disk_id=disk_id, v=v, C=C, F=F, m=m, V0=V0)


def total_angular_momentum(x, v, C, m, D, use_c):
    L_orb = float(np.sum(m * (x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0])))
    L_aff = float(D * np.sum(m * (C[:, 1, 0] - C[:, 0, 1]))) if use_c else 0.0
    return L_orb + L_aff, L_orb, L_aff


def mean_rotation_deg(x, disk_id, rel0):
    """Mean rigid-body rotation angle (deg) fitted to disk 0 via orthogonal Procrustes / atan2."""
    angles = []
    for d_id in (0, 1):
        mask = disk_id == d_id
        xd = x[mask]
        xc = np.mean(xd, axis=0)
        dx = xd - xc
        r0 = rel0[mask]
        # cross & dot products give sin & cos of optimal 2D rotation angle
        s = float(np.sum(r0[:, 0] * dx[:, 1] - r0[:, 1] * dx[:, 0]))
        c = float(np.sum(r0[:, 0] * dx[:, 0] + r0[:, 1] * dx[:, 1]))
        angles.append(math.degrees(math.atan2(s, c)))
    return angles[0], angles[1]


def _count_support_nodes(x, m, n_half, nx, ny):
    """Evaluate active and two-disk shared B-spline support nodes on particle coordinates x."""
    size = nx * ny
    base = np.floor(x / H - 0.5).astype(np.int64)
    fx = x / H - base
    wx, wy = bsp_quad(fx[:, 0]), bsp_quad(fx[:, 1])
    w = (wx[_OI] * wy[_OJ]).T
    ri = base[:, 0, None] + _OI[None, :]
    rj = base[:, 1, None] + _OJ[None, :]
    if ri.min() < 0 or ri.max() >= nx or rj.min() < 0 or rj.max() >= ny:
        raise RuntimeError(f"domain exited at support check: ri=[{ri.min()},{ri.max()}], rj=[{rj.min()},{rj.max()}]")
    node = (ri * ny + rj).ravel()
    wm = (w * m[:, None]).ravel()
    mass = np.bincount(node, weights=wm, minlength=size)
    m0 = np.bincount(node[:n_half * 9], weights=wm[:n_half * 9], minlength=size)
    m1 = np.bincount(node[n_half * 9:], weights=wm[n_half * 9:], minlength=size)
    shared = (m0 > 0) & (m1 > 0)
    return int(np.sum(shared)), int(np.sum(mass > 0))


def run_case(args):
    if len(args) == 10:
        kind, c1, c2, v1, v2, dt, t_end, scheme, save_hist, save_snaps = args
        advection = "particle"
        out_dir = OUT_DIR
    else:
        kind, c1, c2, v1, v2, dt, t_end, scheme, save_hist, save_snaps, advection, out_dir = args
    st = init_two_disks(c1, c2, v1, v2)
    x, v, C, F, m, V0 = st["x"], st["v"], st["C"], st["F"], st["m"], st["V0"]
    disk_id, rel0 = st["disk_id"], st["rel0"]
    n_p = len(m)

    nx = int(round(DOMAIN_L / H)) + 1
    ny = nx
    size = nx * ny
    D = H * H / 4.0

    use_c = scheme in ("apic", "aflip99", "aflip999")
    alpha = 0.0 if scheme in ("pic", "apic") else (0.999 if scheme == "aflip999" else 0.99)
    nsteps = int(round(t_end / dt))
    assert np.isclose(nsteps * dt, t_end)

    K0 = 0.5 * float(np.sum(m[:, None] * v * v))
    U0 = elastic_energy_2d(F, V0)
    E0 = K0 + U0
    Ka0 = (0.5 * D * float(np.sum(m[:, None, None] * C * C))) if use_c else 0.0
    P0 = np.sum(m[:, None] * v, axis=0)
    Lz0, _, _ = total_angular_momentum(x, v, C, m, D, use_c)

    if save_hist:
        hist = {k: np.zeros(nsteps + 1) for k in (
            "t", "K", "U", "Ka", "E_rel", "tr_w", "Dinc", "Dbl", "Daff", "R_WU",
            "v_cm0_x", "v_cm1_x", "gap", "Lz_rel", "theta0_deg", "shared_frac"
        )}
        hist["t"][0] = 0.0
        hist["K"][0], hist["U"][0], hist["Ka"][0] = K0, U0, Ka0
        hist["v_cm0_x"][0] = float(np.mean(v[disk_id == 0, 0]))
        hist["v_cm1_x"][0] = float(np.mean(v[disk_id == 1, 0]))
        hist["gap"][0] = float(np.linalg.norm(np.mean(x[disk_id == 1], 0) - np.mean(x[disk_id == 0], 0)) - 2.0 * R_DISK)

    snap_times = [0.0, 1.0, 2.25, t_end] if save_snaps else []
    snap_steps = {int(round(ts / dt)): ts for ts in snap_times}
    snaps = {}
    if 0 in snap_steps:
        snaps["t0"] = dict(x=x.copy(), disk_id=disk_id.copy(), theta=mean_rotation_deg(x, disk_id, rel0)[0])

    max_id_e0 = 0.0
    max_P_err = 0.0
    max_Lz_err = 0.0
    min_J = 1.0
    in_contact_steps = 0
    contact_t_start = None
    contact_t_end = None

    cum = dict(tr_w=0.0, Dinc=0.0, Dbl=0.0, Daff=0.0, dKa=0.0, RWU=0.0)
    cum_contact_tr = 0.0
    cum_free_tr = 0.0
    K, Ka, U = K0, Ka0, U0
    t0 = time.perf_counter()

    last_shared = 0
    last_occ = 0
    for step in range(1, nsteps + 1):
        sig, J = stress_2d_nh(F)
        min_J = min(min_J, float(np.min(J)))
        base = np.floor(x / H - 0.5).astype(np.int64)
        fx = x / H - base
        wx, wy = bsp_quad(fx[:, 0]), bsp_quad(fx[:, 1])
        w = (wx[_OI] * wy[_OJ]).T
        ri = base[:, 0, None] + _OI[None, :]
        rj = base[:, 1, None] + _OJ[None, :]
        if ri.min() < 0 or ri.max() >= nx or rj.min() < 0 or rj.max() >= ny:
            raise RuntimeError(f"domain exited at step {step}: ri=[{ri.min()},{ri.max()}], rj=[{rj.min()},{rj.max()}]")
        dpos = np.stack((ri - x[:, 0, None] / H, rj - x[:, 1, None] / H), axis=-1) * H
        pred = (v[:, None, :] + np.einsum("pab,pkb->pka", C, dpos)) if use_c else np.broadcast_to(v[:, None, :], (n_p, 9, 2)).copy()
        sC = (-dt * V0 * J * 4.0 / (H * H))[:, None, None] * sig
        imp = w[..., None] * np.einsum("pab,pkb->pka", sC, dpos)

        node = (ri * ny + rj).ravel()
        wm = (w * m[:, None]).ravel()
        mass = np.bincount(node, weights=wm, minlength=size)
        mom = np.stack([np.bincount(node, weights=wm * pred[..., c].ravel(), minlength=size) for c in range(2)], axis=1)
        force = np.stack([np.bincount(node, weights=imp[..., c].ravel(), minlength=size) for c in range(2)], axis=1)

        # Track two-disk contact nodes (nodes touched by both disk 0 and disk 1)
        n_half = n_p // 2
        m0 = np.bincount(node[:n_half * 9], weights=wm[:n_half * 9], minlength=size)
        m1 = np.bincount(node[n_half * 9:], weights=wm[n_half * 9:], minlength=size)
        shared_nodes = (m0 > 0) & (m1 > 0)
        is_shared = bool(np.any(shared_nodes))
        if is_shared:
            in_contact_steps += 1
            if contact_t_start is None:
                contact_t_start = step * dt
            contact_t_end = step * dt

        occ = mass > 0
        last_shared = int(np.sum(shared_nodes))
        last_occ = int(np.sum(occ))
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

        Ls = 0.5 * float(np.sum(w * m[:, None] * np.sum((pred - yp) ** 2, axis=-1)))
        res_a = (ap - a_bar[:, None, :] - np.einsum("pab,pkb->pka", grad_a, dpos)) if use_c else (ap - a_bar[:, None, :])
        Lf = 0.5 * float(np.sum(w * m[:, None] * np.sum(res_a ** 2, axis=-1)))

        C_new = grad_a if use_c else C
        v_new = alpha * (v + da_bar) + (1.0 - alpha) * a_bar
        Dbl = 0.5 * alpha * (1.0 - alpha) * float(np.sum(m * np.sum((v - y_bar) ** 2, axis=1)))
        if alpha > 0:
            if use_c:
                grad_y = np.einsum("pk,pka,pkb->pab", w, yp, dpos) / D
                grad_da = grad_a - grad_y
                inc_res = (ap - yp) - da_bar[:, None, :] - np.einsum("pab,pkb->pka", grad_da, dpos)
                Dinc = alpha * 0.5 * float(np.sum(w * m[:, None] * np.sum(inc_res ** 2, axis=-1)))
                Daff = alpha * (0.5 * D * float(np.sum(m[:, None, None] * (C ** 2 - grad_y ** 2)))
                                - D * float(np.sum(m[:, None, None] * (grad_y - C) * grad_da)))
            else:
                inc_res = (ap - yp) - da_bar[:, None, :]
                Dinc = alpha * 0.5 * float(np.sum(w * m[:, None] * np.sum(inc_res ** 2, axis=-1)))
                Daff = 0.0
        else:
            Dinc = 0.0
            Daff = 0.0

        tr_w = (1.0 - alpha) * (Ls + Lf)
        dK = 0.5 * float(np.sum(m[:, None] * (v_new - v) * (v_new + v)))
        dKa = (0.5 * D * float(np.sum(m[:, None, None] * (C_new - C) * (C_new + C)))) if use_c else 0.0
        rhs = W - tr_w - Dinc - Dbl - Daff
        max_id_e0 = max(max_id_e0, abs((dK + dKa) - rhs) / E0)

        x = x + dt * (a_bar if advection == "grid" else v_new)
        F = (np.eye(2) + dt * grad_a) @ F
        v, C = v_new, C_new

        K1 = 0.5 * float(np.sum(m[:, None] * v * v))
        Ka1 = (0.5 * D * float(np.sum(m[:, None, None] * C * C))) if use_c else 0.0
        U1 = elastic_energy_2d(F, V0)
        R_WU = W + (U1 - U)

        cum["tr_w"] += tr_w
        cum["Dinc"] += Dinc
        cum["Dbl"] += Dbl
        cum["Daff"] += Daff
        cum["dKa"] += (Ka1 - Ka)
        cum["RWU"] += R_WU
        step_diss = tr_w + Dinc + Dbl + Daff
        if is_shared:
            cum_contact_tr += step_diss
        else:
            cum_free_tr += step_diss

        P1 = np.sum(m[:, None] * v, axis=0)
        max_P_err = max(max_P_err, float(np.linalg.norm(P1 - P0)))
        Lz1, _, _ = total_angular_momentum(x, v, C, m, D, use_c)
        if abs(Lz0) > 1e-12:
            lz_rel = abs(Lz1 - Lz0) / abs(Lz0)
        else:
            lz_rel = abs(Lz1 - Lz0)
        max_Lz_err = max(max_Lz_err, lz_rel)

        K, Ka, U = K1, Ka1, U1
        if save_hist:
            hist["t"][step] = step * dt
            hist["K"][step], hist["U"][step], hist["Ka"][step] = K, U, Ka
            hist["E_rel"][step] = (K + U - E0) / E0
            hist["tr_w"][step] = tr_w / E0
            hist["Dinc"][step] = Dinc / E0
            hist["Dbl"][step] = Dbl / E0
            hist["Daff"][step] = Daff / E0
            hist["R_WU"][step] = R_WU / E0
            hist["v_cm0_x"][step] = float(np.mean(v[disk_id == 0, 0]))
            hist["v_cm1_x"][step] = float(np.mean(v[disk_id == 1, 0]))
            hist["gap"][step] = float(np.linalg.norm(np.mean(x[disk_id == 1], 0) - np.mean(x[disk_id == 0], 0)) - 2.0 * R_DISK)
            hist["Lz_rel"][step] = lz_rel
            hist["theta0_deg"][step] = mean_rotation_deg(x, disk_id, rel0)[0]
            hist["shared_frac"][step] = float(np.sum(shared_nodes) / max(np.sum(occ), 1))

        if step in snap_steps:
            th0, th1 = mean_rotation_deg(x, disk_id, rel0)
            snaps[f"t{step}"] = dict(x=x.copy(), disk_id=disk_id.copy(), t=step * dt, theta0=th0, theta1=th1)

    elapsed = time.perf_counter() - t0
    E_rel = (K + U - E0) / E0
    v_sep0 = float(np.mean(v[disk_id == 0, 0]))
    v_sep1 = float(np.mean(v[disk_id == 1, 0]))
    e_rest = 0.5 * (abs(v_sep0) + abs(v_sep1)) / V0_SPEED
    th0_f, th1_f = mean_rotation_deg(x, disk_id, rel0)
    last_shared, last_occ = _count_support_nodes(x, m, n_p // 2, nx, ny)

    x_mid = 0.5 * (c1[0] + c2[0])
    tag = f"{kind}_{scheme}_dt{dt:g}"
    if save_hist:
        np.savez(out_dir / f"history_{tag}.npz", **hist)
    if save_snaps:
        flat = {}
        for k, d in snaps.items():
            for kk, vv in d.items():
                flat[f"{k}_{kk}"] = vv
        np.savez(out_dir / f"snapshots_{tag}.npz", **flat)

    return tag, dict(
        tag=tag, kind=kind, scheme=scheme, advection=advection, dt=dt, t_end=t_end, steps=nsteps, n_particles=n_p,
        E0=E0, E_rel=E_rel, min_J=min_J, max_id_e0=max_id_e0,
        max_P_err=max_P_err, Lz0=Lz0, max_Lz_err=max_Lz_err,
        e_restitution=e_rest, theta0_final_deg=th0_f, theta1_final_deg=th1_f,
        contact_t_start=contact_t_start, contact_t_end=contact_t_end,
        shared_nodes_end=last_shared, active_nodes_end=last_occ,
        x_mid=x_mid,
        left_crossed_mid=int(np.sum(x[disk_id == 0, 0] > x_mid)),
        right_crossed_mid=int(np.sum(x[disk_id == 1, 0] < x_mid)),
        contact_diss_over_E0=cum_contact_tr / E0,
        free_diss_over_E0=cum_free_tr / E0,
        cum_over_E0={k: v_ / E0 for k, v_ in cum.items()},
        elapsed_s=elapsed,
    )


def run_phase_shift_sweep(out_dir):
    """Run grid-phase shift sensitivity across delta/h in {0, 1/8, 1/4, 3/8, 1/2} for head-on disks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    shifts = (0.0, 0.125, 0.25, 0.375, 0.5)
    tasks = []
    labels = []
    for frac in shifts:
        dx = H * frac
        c1, c2 = (0.50 + dx, 0.80), (1.10 + dx, 0.80)
        for dt, sc, adv in (
            (1e-3, "aflip99", "particle"),
            (5e-4, "aflip99", "particle"),
            (1e-3, "aflip99", "grid"),
            (1e-3, "aflip999", "grid"),
        ):
            tasks.append(("headon", c1, c2, (V0_SPEED, 0.0), (-V0_SPEED, 0.0),
                          dt, 2.5, sc, False, False, adv, out_dir))
            labels.append((frac, dt, sc, adv))
    tasks.append(("headon", (0.50 + 0.5 * H, 0.80), (1.10 + 0.5 * H, 0.80),
                  (V0_SPEED, 0.0), (-V0_SPEED, 0.0), 1e-3, 2.5, "apic", False, False, "particle", out_dir))
    labels.append((0.5, 1e-3, "apic", "particle"))

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(run_case, tasks))

    cases = {}
    for (frac, dt, sc, adv), (_, row) in zip(labels, rows):
        row_out = dict(row, shift_frac=frac, shift_dx=H * frac)
        key = f"shift{frac:g}_{adv}_{sc}_dt{dt:g}"
        cases[key] = row_out
    summary = dict(
        termination="completed",
        elapsed_s=time.perf_counter() - t0,
        h=H,
        shifts_frac=list(shifts),
        max_id_e0=max(r["max_id_e0"] for r in cases.values()),
        cases=cases,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"Saved grid-phase shift sweep ({len(cases)} runs) -> {out_dir / 'summary.json'}", flush=True)
    return summary


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--advection", choices=("particle", "grid"), default="particle")
    ap.add_argument("--shift-frac", type=float, default=0.0,
                    help="Fraction of cell width h shifting both initial disk x-centers")
    ap.add_argument("--phase-sweep", action="store_true",
                    help="Run the 5-shift grid-phase sensitivity study and exit")
    args = ap.parse_args()
    if args.phase_sweep:
        run_phase_shift_sweep(PKG_ROOT / "runs" / "td_colliding_disks_phase_shift")
        return

    dx = H * args.shift_frac
    c1_ho, c2_ho = (0.50 + dx, 0.80), (1.10 + dx, 0.80)
    c1_ob, c2_ob = (0.50 + dx, 0.70), (1.10 + dx, 0.90)
    out_dir = OUT_DIR if (args.advection == "particle" and args.shift_frac == 0.0) else (
        PKG_ROOT / "runs" / ("td_colliding_disks_grid_adv" if args.advection == "grid"
                             else f"td_colliding_disks_shift{args.shift_frac:g}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    schemes = ("pic", "flip99", "apic", "aflip99", "aflip999")
    dts = (4e-3, 2e-3, 1e-3, 5e-4)

    tasks = []
    # 2A: Head-on collision
    for dt in dts:
        for sc in schemes:
            tasks.append(("headon", c1_ho, c2_ho, (V0_SPEED, 0.0), (-V0_SPEED, 0.0),
                          dt, 2.5, sc, abs(dt - 1e-3) < 1e-12, False, args.advection, out_dir))
    # 2B: Oblique collision with large rotation
    for sc in schemes:
        tasks.append(("oblique", c1_ob, c2_ob, (V0_SPEED, 0.0), (-V0_SPEED, 0.0),
                      1e-3, 4.5, sc, True, sc in ("pic", "apic", "aflip99"), args.advection, out_dir))

    (out_dir / "config.json").write_text(json.dumps(dict(
        R=R_DISK, rho=RHO, E=E_MOD, nu=NU, mu=MU, lam=LAME, c_p=CP,
        h=H, np_1d=NP_1D, v0=V0_SPEED, advection=args.advection, shift_frac=args.shift_frac,
        headon_centers=[list(c1_ho), list(c2_ho)],
        oblique_centers=[list(c1_ob), list(c2_ob)], dts_headon=list(dts), dt_oblique=1e-3,
        t_end_headon=2.5, t_end_oblique=4.5,
    ), indent=1))

    print(f"=== Step 2: Running {len(tasks)} colliding-disk cases (advection={args.advection}) ===", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        results = dict(ex.map(run_case, tasks))

    print("\n--- 2A Head-on (dt = 1 ms) ---")
    for sc in schemes:
        r = results[f"headon_{sc}_dt0.001"]
        print(f"  {sc:8s}: E_rel={r['E_rel']:+.5f} (contact={r['contact_diss_over_E0']:.5f}, free={r['free_diss_over_E0']:.5f}) "
              f"e_rest={r['e_restitution']:.4f} minJ={r['min_J']:.4f} idE0={r['max_id_e0']:.2e}")
    print("\n--- 2A Head-on dt-refinement ---")
    for sc in schemes:
        vals = [results[f"headon_{sc}_dt{d:g}"]["E_rel"] for d in dts]
        print(f"  {sc:8s}: E_rel across dt=[4,2,1,0.5]ms = {[round(x, 5) for x in vals]}")

    print("\n--- 2B Oblique Large Rotation (t = 4.5 s, dt = 1 ms) ---")
    for sc in schemes:
        r = results[f"oblique_{sc}_dt0.001"]
        print(f"  {sc:8s}: E_rel={r['E_rel']:+.5f} Lz_rel_err={r['max_Lz_err']:.2e} P_err={r['max_P_err']:.2e} "
              f"theta={r['theta0_final_deg']:+.2f} deg minJ={r['min_J']:.4f} idE0={r['max_id_e0']:.2e}")

    summary = dict(
        termination="completed",
        elapsed_s=time.perf_counter() - t0,
        advection=args.advection,
        max_id_e0=max(r["max_id_e0"] for r in results.values()),
        min_J=min(r["min_J"] for r in results.values()),
        cases=results,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nDone in {summary['elapsed_s']:.1f}s -> {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
