"""3D dynamic GPU benchmarks (Taichi CUDA float64).

Architecture: Fields are allocated ONCE at maximum capacity (MAX_NP = 216,000, MAX_NG = 56^3)
with zero `ti.reset()` calls. Scalar kernel parameters are passed as `ti.template()` constants
and stencil loops are NOT unrolled (`for i in range(sten)`) so CUDA LLVM compiles each variant
in ~0.4 s and executes 100 3D cubic steps in ~0.06 s on RTX 4060 in strict IEEE float64.

3A. 3D periodic elastic P-wave dynamic verification of Proposition 2's 3D formula:
    L_diag / L_axis = (1 + c2^2 / c4) / 3, matching equal-modulus body-diagonal
    k_diag = (1,1,1) on N=26 (|k|=0.41857) vs axial k_ax = (2,0,0) on N=30 (|k|=0.41888)
    across all 3 anisotropy regimes: Quad np=1 o=0, Cubic np=1 o=0, Quad np=2 o=1/2,
    Cubic np=2 o=1/2, comparing APIC vs AFLIP-0.99.
3B. 3D non-conforming curved-boundary compressible neo-Hookean elastic sphere (R = 0.1 m):
    - Quadratic B-spline UL MLS-MPM (27-node stencil, 9-float C_p), GPU f64.
    - Grid h = 10 mm (2x2x2 ppc, N_p = 33,552) across PIC, FLIP-0.99, APIC, AFLIP-0.99,
      AFLIP-0.999 and dt in {5.0, 2.5, 1.25, 0.625} us to t_end = 1.0 ms.
    - Fine grid h = 6.25 mm (2x2x2 ppc, N_p = 137,376) for APIC and AFLIP-0.99 at dt = 2.5 us
      quantifying 3D 2h spherical-shell boundary-layer enrichment and saving equatorial slice.
    - Exact 3D GPU per-step wall-clock timing benchmark at h = 10 mm (N_p = 33,552) after warm-up.

Strictly standalone; writes only to runs/td_3d_benchmarks_supp_20261219/.
"""
import json
import math
import pathlib
import time

import numpy as np
import taichi as ti

ti.init(arch=ti.cuda, default_fp=ti.f64, random_seed=42)

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
OUT_DIR = PKG_ROOT / "runs" / "td_3d_benchmarks_supp_20261219"

MAX_NP = 216000
MAX_NG = 56 * 56 * 56  # N=54 => 157,464 <= 175,616

px = ti.Vector.field(3, dtype=ti.f64, shape=MAX_NP)
pv = ti.Vector.field(3, dtype=ti.f64, shape=MAX_NP)
pC = ti.Matrix.field(3, 3, dtype=ti.f64, shape=MAX_NP)
pF = ti.Matrix.field(3, 3, dtype=ti.f64, shape=MAX_NP)
p_bl = ti.field(dtype=ti.i32, shape=MAX_NP)
p_diss = ti.field(dtype=ti.f64, shape=MAX_NP)

g_m = ti.field(dtype=ti.f64, shape=MAX_NG)
g_mom = ti.Vector.field(3, dtype=ti.f64, shape=MAX_NG)
g_f = ti.Vector.field(3, dtype=ti.f64, shape=MAX_NG)
g_y = ti.Vector.field(3, dtype=ti.f64, shape=MAX_NG)
g_a = ti.Vector.field(3, dtype=ti.f64, shape=MAX_NG)
s_acc = ti.field(dtype=ti.f64, shape=13)


@ti.func
def bsp1d_weights(f: ti.f64, is_cubic: ti.template()):
    w = ti.Vector.zero(ti.f64, 4)
    dw = ti.Vector.zero(ti.f64, 4)
    if ti.static(is_cubic == 0):
        d0 = 1.5 - f
        d1 = f - 1.0
        d2 = f - 0.5
        w[0] = 0.5 * d0 * d0
        w[1] = 0.75 - d1 * d1
        w[2] = 0.5 * d2 * d2
        dw[0] = -d0
        dw[1] = -2.0 * d1
        dw[2] = d2
    else:
        for k in ti.static(range(4)):
            r = f - ti.cast(k, ti.f64)
            a = ti.abs(r)
            s = 1.0 if r > 0.0 else (-1.0 if r < 0.0 else 0.0)
            if a < 1.0:
                w[k] = (2.0 / 3.0) - a * a + 0.5 * a * a * a
                dw[k] = s * (-2.0 * a + 1.5 * a * a)
            elif a < 2.0:
                d = 2.0 - a
                w[k] = (d * d * d) / 6.0
                dw[k] = s * (-0.5 * d * d)
    return w, dw


@ti.func
def x_minus_log1p_f(x: ti.f64) -> ti.f64:
    res = 0.0
    if ti.abs(x) < 1e-3:
        x2 = x * x
        res = x2 * (0.5 - x / 3.0 + x2 / 4.0 - x * x2 / 5.0 + x2 * x2 / 6.0)
    else:
        res = x - ti.log(1.0 + x)
    return res


@ti.kernel
def k_clear_grid(n_grid: ti.template()):
    for i in range(n_grid):
        g_m[i] = 0.0
        g_mom[i] = ti.Vector.zero(ti.f64, 3)
        g_f[i] = ti.Vector.zero(ti.f64, 3)


@ti.kernel
def k_clear_acc():
    for i in range(13):
        s_acc[i] = 0.0


@ti.kernel
def k_clear_pdiss(n_p: ti.template()):
    for p in range(n_p):
        p_diss[p] = 0.0


@ti.kernel
def k_eval_energy(n_p: ti.template(), m_val: ti.template(), V0_val: ti.template(),
                  D: ti.template(), lam: ti.template(), mu: ti.template(),
                  use_c: ti.template(), is_nh: ti.template()):
    I3 = ti.Matrix.identity(ti.f64, 3)
    k_acc = 0.0
    u_acc = 0.0
    ka_acc = 0.0
    for p in range(n_p):
        vp = pv[p]
        Cp = pC[p]
        Fp = pF[p]
        k_acc += 0.5 * m_val * vp.dot(vp)
        if ti.static(use_c == 1):
            ka_acc += 0.5 * D * m_val * (Cp * Cp).sum()
        if ti.static(is_nh == 0):
            E = 0.5 * ((Fp - I3) + (Fp - I3).transpose())
            trE = E.trace()
            u_acc += V0_val * (0.5 * lam * trE * trE + mu * (E * E).sum())
        else:
            G = Fp - I3
            g00, g01, g02 = G[0, 0], G[0, 1], G[0, 2]
            g10, g11, g12 = G[1, 0], G[1, 1], G[1, 2]
            g20, g21, g22 = G[2, 0], G[2, 1], G[2, 2]
            trG = g00 + g11 + g22
            m2 = (g00 * g11 - g01 * g10) + (g00 * g22 - g02 * g20) + (g11 * g22 - g12 * g21)
            detG = G.determinant()
            d3 = trG + m2 + detG
            logJ = ti.log(1.0 + d3)
            shear = 2.0 * x_minus_log1p_f(d3) - 2.0 * (m2 + detG) + (G * G).sum()
            u_acc += V0_val * (0.5 * mu * shear + 0.5 * lam * logJ * logJ)
    s_acc[8] = k_acc
    s_acc[9] = u_acc
    s_acc[10] = ka_acc


@ti.kernel
def k_p2g(n_p: ti.template(), N: ti.template(), h: ti.template(), dt: ti.template(),
          m_val: ti.template(), V0_val: ti.template(), D: ti.template(),
          lam: ti.template(), mu: ti.template(), use_c: ti.template(),
          is_cubic: ti.template(), periodic: ti.template(), is_nh: ti.template()):
    I3 = ti.Matrix.identity(ti.f64, 3)
    sten = 4 if ti.static(is_cubic == 1) else 3
    for p in range(n_p):
        xp = px[p]
        vp = pv[p]
        Cp = pC[p]
        Fp = pF[p]
        P = ti.Matrix.zero(ti.f64, 3, 3)
        tau = ti.Matrix.zero(ti.f64, 3, 3)
        if ti.static(is_nh == 0):
            E = 0.5 * ((Fp - I3) + (Fp - I3).transpose())
            P = lam * E.trace() * I3 + 2.0 * mu * E
        else:
            G = Fp - I3
            g00, g01, g02 = G[0, 0], G[0, 1], G[0, 2]
            g10, g11, g12 = G[1, 0], G[1, 1], G[1, 2]
            g20, g21, g22 = G[2, 0], G[2, 1], G[2, 2]
            d3 = (g00 + g11 + g22) + (g00 * g11 - g01 * g10 + g00 * g22 - g02 * g20 + g11 * g22 - g12 * g21) + G.determinant()
            J = 1.0 + d3
            tau = mu * (Fp @ Fp.transpose() - I3) + (lam * ti.log(J)) * I3

        xs = xp / h
        bx = ti.cast(ti.floor(xs[0]) - 1.0 if ti.static(is_cubic == 1) else ti.floor(xs[0] - 0.5), ti.i32)
        by = ti.cast(ti.floor(xs[1]) - 1.0 if ti.static(is_cubic == 1) else ti.floor(xs[1] - 0.5), ti.i32)
        bz = ti.cast(ti.floor(xs[2]) - 1.0 if ti.static(is_cubic == 1) else ti.floor(xs[2] - 0.5), ti.i32)
        wx, dwx = bsp1d_weights(xs[0] - bx, is_cubic)
        wy, dwy = bsp1d_weights(xs[1] - by, is_cubic)
        wz, dwz = bsp1d_weights(xs[2] - bz, is_cubic)

        for i in range(sten):
            ix = (bx + i + N) % N if ti.static(periodic == 1) else (bx + i)
            dx = (ti.cast(bx + i, ti.f64) - xs[0]) * h
            for j in range(sten):
                iy = (by + j + N) % N if ti.static(periodic == 1) else (by + j)
                dy = (ti.cast(by + j, ti.f64) - xs[1]) * h
                wxy = wx[i] * wy[j]
                for k in range(sten):
                    iz = (bz + k + N) % N if ti.static(periodic == 1) else (bz + k)
                    dz = (ti.cast(bz + k, ti.f64) - xs[2]) * h
                    w = wxy * wz[k]
                    dpos = ti.Vector([dx, dy, dz])
                    node = (ix * N + iy) * N + iz
                    wm = w * m_val
                    ti.atomic_add(g_m[node], wm)
                    pred = vp + Cp @ dpos if ti.static(use_c == 1) else vp
                    ti.atomic_add(g_mom[node], wm * pred)
                    if ti.static(is_nh == 0):
                        dw = ti.Vector([dwx[i] * wy[j] * wz[k] / h,
                                        wx[i] * dwy[j] * wz[k] / h,
                                        wxy * dwz[k] / h])
                        ti.atomic_add(g_f[node], (-dt * V0_val) * (P @ dw))
                    else:
                        ti.atomic_add(g_f[node], (-dt * V0_val / D) * w * (tau @ dpos))


@ti.kernel
def k_grid(n_grid: ti.template(), compute_w: ti.template()):
    w_acc = 0.0
    for i in range(n_grid):
        mi = g_m[i]
        if mi > 0.0:
            yi = g_mom[i] / mi
            fi = g_f[i]
            ai = yi + fi / mi
            g_y[i] = yi
            g_a[i] = ai
            if ti.static(compute_w == 1):
                w_acc += 0.5 * (yi + ai).dot(fi)
    if ti.static(compute_w == 1):
        s_acc[0] = w_acc


@ti.kernel
def k_g2p(n_p: ti.template(), N: ti.template(), h: ti.template(), dt: ti.template(),
          L_box: ti.template(), m_val: ti.template(), D: ti.template(),
          alpha: ti.template(), use_c: ti.template(), is_cubic: ti.template(),
          periodic: ti.template(), use_mls_F: ti.template(), diag: ti.template()):
    I3 = ti.Matrix.identity(ti.f64, 3)
    sten = 4 if ti.static(is_cubic == 1) else 3
    dp_acc = 0.0
    dg_acc = 0.0
    dinc_acc = 0.0
    dbl_acc = 0.0
    daff_acc = 0.0
    dk_acc = 0.0
    dka_acc = 0.0
    bl_acc = 0.0
    int_acc = 0.0
    for p in range(n_p):
        xp = px[p]
        vp = pv[p]
        Cp = pC[p]
        Fp = pF[p]
        xs = xp / h
        bx = ti.cast(ti.floor(xs[0]) - 1.0 if ti.static(is_cubic == 1) else ti.floor(xs[0] - 0.5), ti.i32)
        by = ti.cast(ti.floor(xs[1]) - 1.0 if ti.static(is_cubic == 1) else ti.floor(xs[1] - 0.5), ti.i32)
        bz = ti.cast(ti.floor(xs[2]) - 1.0 if ti.static(is_cubic == 1) else ti.floor(xs[2] - 0.5), ti.i32)
        wx, dwx = bsp1d_weights(xs[0] - bx, is_cubic)
        wy, dwy = bsp1d_weights(xs[1] - by, is_cubic)
        wz, dwz = bsp1d_weights(xs[2] - bz, is_cubic)

        a_bar = ti.Vector.zero(ti.f64, 3)
        y_bar = ti.Vector.zero(ti.f64, 3)
        grad_a = ti.Matrix.zero(ti.f64, 3, 3)
        grad_y = ti.Matrix.zero(ti.f64, 3, 3)
        grad_v = ti.Matrix.zero(ti.f64, 3, 3)

        for i in range(sten):
            ix = (bx + i + N) % N if ti.static(periodic == 1) else (bx + i)
            dx = (ti.cast(bx + i, ti.f64) - xs[0]) * h
            for j in range(sten):
                iy = (by + j + N) % N if ti.static(periodic == 1) else (by + j)
                dy = (ti.cast(by + j, ti.f64) - xs[1]) * h
                wxy = wx[i] * wy[j]
                for k in range(sten):
                    iz = (bz + k + N) % N if ti.static(periodic == 1) else (bz + k)
                    dz = (ti.cast(bz + k, ti.f64) - xs[2]) * h
                    w = wxy * wz[k]
                    dpos = ti.Vector([dx, dy, dz])
                    node = (ix * N + iy) * N + iz
                    ai = g_a[node]
                    a_bar += w * ai
                    if ti.static(alpha > 0.0 or diag == 1):
                        yi = g_y[node]
                        y_bar += w * yi
                        if ti.static(use_c == 1):
                            grad_y += w * yi.outer_product(dpos) / D
                    if ti.static(use_c == 1 or use_mls_F == 1):
                        grad_a += w * ai.outer_product(dpos) / D
                    if ti.static(use_mls_F == 0):
                        dw = ti.Vector([dwx[i] * wy[j] * wz[k] / h,
                                        wx[i] * dwy[j] * wz[k] / h,
                                        wxy * dwz[k] / h])
                        grad_v += ai.outer_product(dw)

        da_bar = a_bar - y_bar
        grad_da = grad_a - grad_y
        C_new = grad_a if ti.static(use_c == 1) else Cp
        v_new = alpha * (vp + da_bar) + (1.0 - alpha) * a_bar

        if ti.static(diag == 1):
            Dp_loc = 0.0
            Dg_loc = 0.0
            Vinc_loc = 0.0
            for i in range(sten):
                ix = (bx + i + N) % N if ti.static(periodic == 1) else (bx + i)
                dx = (ti.cast(bx + i, ti.f64) - xs[0]) * h
                for j in range(sten):
                    iy = (by + j + N) % N if ti.static(periodic == 1) else (by + j)
                    dy = (ti.cast(by + j, ti.f64) - xs[1]) * h
                    wxy = wx[i] * wy[j]
                    for k in range(sten):
                        iz = (bz + k + N) % N if ti.static(periodic == 1) else (bz + k)
                        dz = (ti.cast(bz + k, ti.f64) - xs[2]) * h
                        w = wxy * wz[k]
                        dpos = ti.Vector([dx, dy, dz])
                        node = (ix * N + iy) * N + iz
                        ai = g_a[node]
                        yi = g_y[node]
                        pred = vp + Cp @ dpos if ti.static(use_c == 1) else vp
                        rp = pred - yi
                        rg = ai - a_bar - (grad_a @ dpos if ti.static(use_c == 1) else ti.Vector.zero(ti.f64, 3))
                        rinc = (ai - yi) - da_bar - (grad_da @ dpos if ti.static(use_c == 1) else ti.Vector.zero(ti.f64, 3))
                        Dp_loc += 0.5 * m_val * w * rp.dot(rp)
                        Dg_loc += 0.5 * m_val * w * rg.dot(rg)
                        Vinc_loc += 0.5 * m_val * w * rinc.dot(rinc)

            tr_raw_loc = Dp_loc + Dg_loc
            tr_w_loc = (1.0 - alpha) * tr_raw_loc
            Dinc_loc = alpha * Vinc_loc
            Dbl_loc = 0.5 * alpha * (1.0 - alpha) * m_val * (vp - y_bar).dot(vp - y_bar)
            Daff_loc = 0.0
            if ti.static(use_c == 1 and alpha > 0.0):
                Daff_loc = alpha * (
                    0.5 * D * m_val * ((Cp * Cp).sum() - (grad_y * grad_y).sum())
                    - D * m_val * ((grad_y - Cp) * grad_da).sum()
                )
            p_step_diss = tr_w_loc + Dinc_loc + Dbl_loc
            p_diss[p] += p_step_diss
            if p_bl[p] == 1:
                bl_acc += p_step_diss
            else:
                int_acc += p_step_diss

            dp_acc += Dp_loc
            dg_acc += Dg_loc
            dinc_acc += Dinc_loc
            dbl_acc += Dbl_loc
            daff_acc += Daff_loc
            dk_acc += 0.5 * m_val * (v_new - vp).dot(v_new + vp)
            if ti.static(use_c == 1):
                dka_acc += 0.5 * D * m_val * ((C_new * C_new).sum() - (Cp * Cp).sum())

        x_new = xp + dt * v_new
        if ti.static(periodic == 1):
            for d in ti.static(range(3)):
                if x_new[d] < 0.0:
                    x_new[d] += L_box
                elif x_new[d] >= L_box:
                    x_new[d] -= L_box
        px[p] = x_new
        pv[p] = v_new
        pC[p] = C_new
        gv_use = grad_a if ti.static(use_mls_F == 1) else grad_v
        pF[p] = (I3 + dt * gv_use) @ Fp
    if ti.static(diag == 1):
        s_acc[1] = dp_acc
        s_acc[2] = dg_acc
        s_acc[3] = dinc_acc
        s_acc[4] = dbl_acc
        s_acc[5] = daff_acc
        s_acc[6] = dk_acc
        s_acc[7] = dka_acc
        s_acc[11] = bl_acc
        s_acc[12] = int_acc


def _load_slice(n_p, arr, field):
    buf = field.to_numpy()
    buf[:n_p] = arr
    field.from_numpy(buf)


def run_pwave_3d(N, mx, my, mz, basis, np_1d, offset, scheme, cr=0.1, n_periods=2.0, amp=1e-4):
    h = 1.0 / N
    L = 1.0
    kx = 2.0 * math.pi * mx / L
    ky = 2.0 * math.pi * my / L
    kz = 2.0 * math.pi * mz / L
    kmag = math.sqrt(kx * kx + ky * ky + kz * kz)
    kh = kmag * h
    ex, ey, ez = kx / kmag, ky / kmag, kz / kmag

    dt_target = cr * h
    T_end = n_periods * (2.0 * math.pi / kmag)
    nsteps = max(4, int(round(T_end / dt_target)))
    dt = T_end / nsteps
    cr_actual = dt / h

    coords = (np.arange(N * np_1d) + offset) / (N * np_1d)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    x_np = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())).astype(np.float64)
    n_p = len(x_np)
    assert n_p <= MAX_NP
    n_grid = N * N * N
    assert n_grid <= MAX_NG

    m_val = 1.0 / n_p
    V0_val = m_val
    phase = kx * x_np[:, 0] + ky * x_np[:, 1] + kz * x_np[:, 2]
    ehat = np.array([ex, ey, ez], dtype=np.float64)
    kvec = np.array([kx, ky, kz], dtype=np.float64)
    v_np = (amp * np.cos(phase))[:, None] * ehat[None, :]
    use_c = 1 if scheme in ("apic", "aflip99") else 0
    alpha = 0.99 if scheme == "aflip99" else 0.0
    if use_c:
        C_np = (-amp * np.sin(phase))[:, None, None] * np.outer(ehat, kvec)[None, :, :]
    else:
        C_np = np.zeros((n_p, 3, 3), dtype=np.float64)
    s_half = -amp * math.sin(0.5 * kmag * dt) * np.sin(phase)
    F_np = np.tile(np.eye(3, dtype=np.float64), (n_p, 1, 1)) + s_half[:, None, None] * np.outer(ehat, ehat)[None, :, :]

    LAM, MU = 0.5, 0.25
    D = (h * h / 4.0) if basis == "quad" else (h * h / 3.0)
    is_cubic = 1 if basis == "cubic" else 0

    _load_slice(n_p, x_np, px)
    _load_slice(n_p, v_np, pv)
    _load_slice(n_p, C_np, pC)
    _load_slice(n_p, F_np, pF)
    k_clear_pdiss(n_p)

    k_clear_acc()
    k_eval_energy(n_p, m_val, V0_val, D, LAM, MU, use_c, 0)
    ti.sync()
    E0 = float(s_acc[8] + s_acc[9])

    cum_tr = 0.0
    max_id_e0 = 0.0
    t0 = time.perf_counter()
    for _ in range(nsteps):
        k_clear_acc()
        k_clear_grid(n_grid)
        k_p2g(n_p, N, h, dt, m_val, V0_val, D, LAM, MU, use_c, is_cubic, 1, 0)
        k_grid(n_grid, 1)
        k_g2p(n_p, N, h, dt, L, m_val, D, alpha, use_c, is_cubic, 1, 0, 1)
        ti.sync()
        acc_np = s_acc.to_numpy()
        W, Dp, Dg, Dinc, Dbl, Daff, dK, dKa = acc_np[:8]
        rhs = W - (1.0 - alpha) * (Dp + Dg) - Dinc - Dbl - Daff
        max_id_e0 = max(max_id_e0, abs((dK + dKa) - rhs) / E0)
        cum_tr += ((1.0 - alpha) * (Dp + Dg) + Dinc + Dbl + Daff) / E0

    k_clear_acc()
    k_eval_energy(n_p, m_val, V0_val, D, LAM, MU, use_c, 0)
    ti.sync()
    acc_end = s_acc.to_numpy()
    E1 = float(acc_end[8] + acc_end[9])
    E_rel = (E1 - E0) / E0
    elapsed = time.perf_counter() - t0
    return dict(
        N=N, mx=mx, my=my, mz=mz, kh=kh, cr=cr_actual, nsteps=nsteps, n_particles=n_p,
        basis=basis, np_1d=np_1d, offset=offset, scheme=scheme,
        E0=E0, E_rel=E_rel, cum_tr=cum_tr,
        loss_per_step_norm=cum_tr / (nsteps * (kh ** 4 if use_c else kh ** 2)),
        max_id_e0=max_id_e0, elapsed_s=elapsed,
    )


R_SPHERE = 0.1
X_CENTER = 0.16
RHO_S = 7800.0
MU_S = 80.0e6
LAME_S = 120.0e6
AMP_S = 5.0e-3
T_END_S = 1.0e-3


def _build_sphere_state(h, use_c):
    dh = h / 2.0
    nh = int(math.ceil(R_SPHERE / dh)) + 1
    offs = (np.arange(-nh, nh) + 0.5) * dh
    gx, gy, gz = np.meshgrid(offs, offs, offs, indexing="ij")
    rx, ry, rz = gx.ravel(), gy.ravel(), gz.ravel()
    r = np.sqrt(rx * rx + ry * ry + rz * rz)
    inside = r < R_SPHERE
    rx, ry, rz, r = rx[inside], ry[inside], rz[inside], r[inside]
    n_p = len(rx)
    x_np = np.column_stack((X_CENTER + rx, X_CENTER + ry, X_CENTER + rz)).astype(np.float64)
    is_bl_np = ((R_SPHERE - r) < 2.0 * h).astype(np.int32)
    m_val = RHO_S * (dh ** 3)
    V0_val = dh ** 3
    c0 = 0.4
    xn, yn, zn = rx / R_SPHERE, ry / R_SPHERE, rz / R_SPHERE
    v_np = np.column_stack((
        AMP_S * (xn - 2.0 * c0 * xn ** 3),
        AMP_S * (yn - 2.0 * c0 * yn ** 3),
        AMP_S * (-2.0 * zn + 4.0 * c0 * zn ** 3),
    )).astype(np.float64)
    C_np = np.zeros((n_p, 3, 3), dtype=np.float64)
    if use_c:
        C_np[:, 0, 0] = (AMP_S / R_SPHERE) * (1.0 - 6.0 * c0 * xn ** 2)
        C_np[:, 1, 1] = (AMP_S / R_SPHERE) * (1.0 - 6.0 * c0 * yn ** 2)
        C_np[:, 2, 2] = (AMP_S / R_SPHERE) * (-2.0 + 12.0 * c0 * zn ** 2)
    F_np = np.tile(np.eye(3, dtype=np.float64), (n_p, 1, 1))
    return rx, ry, rz, dh, n_p, x_np, v_np, C_np, F_np, is_bl_np, m_val, V0_val


def run_sphere_3d(h, dt, scheme, t_end=T_END_S, save_slice=False):
    use_c = 1 if scheme in ("apic", "aflip99", "aflip999") else 0
    alpha = 0.0 if scheme in ("pic", "apic") else (0.999 if scheme == "aflip999" else 0.99)
    rx, ry, rz, dh, n_p, x_np, v_np, C_np, F_np, is_bl_np, m_val, V0_val = _build_sphere_state(h, use_c)
    assert n_p <= MAX_NP
    N = int(math.ceil(0.32 / h)) + 2
    n_grid = N * N * N
    assert n_grid <= MAX_NG
    D = h * h / 4.0
    nsteps = int(round(t_end / dt))
    assert np.isclose(nsteps * dt, t_end)

    _load_slice(n_p, x_np, px)
    _load_slice(n_p, v_np, pv)
    _load_slice(n_p, C_np, pC)
    _load_slice(n_p, F_np, pF)
    bl_buf = p_bl.to_numpy()
    bl_buf[:n_p] = is_bl_np
    p_bl.from_numpy(bl_buf)
    k_clear_pdiss(n_p)

    k_clear_acc()
    k_eval_energy(n_p, m_val, V0_val, D, LAME_S, MU_S, use_c, 1)
    ti.sync()
    E0 = float(s_acc[8] + s_acc[9])

    max_id_e0 = 0.0
    cum = np.zeros(7, dtype=np.float64)
    t0 = time.perf_counter()
    for _ in range(nsteps):
        k_clear_acc()
        k_clear_grid(n_grid)
        k_p2g(n_p, N, h, dt, m_val, V0_val, D, LAME_S, MU_S, use_c, 0, 0, 1)
        k_grid(n_grid, 1)
        k_g2p(n_p, N, h, dt, 1.0, m_val, D, alpha, use_c, 0, 0, 1, 1)
        ti.sync()
        acc_np = s_acc.to_numpy()
        W, Dp, Dg, Dinc, Dbl, Daff, dK, dKa = acc_np[:8]
        tr_raw = Dp + Dg
        tr_w = (1.0 - alpha) * tr_raw
        rhs = W - tr_w - Dinc - Dbl - Daff
        max_id_e0 = max(max_id_e0, abs((dK + dKa) - rhs) / E0)
        cum[0] += tr_w
        cum[1] += tr_raw
        cum[2] += Dinc
        cum[3] += Dbl
        cum[4] += Daff
        cum[5] += acc_np[11]
        cum[6] += acc_np[12]
    elapsed = time.perf_counter() - t0

    k_clear_acc()
    k_eval_energy(n_p, m_val, V0_val, D, LAME_S, MU_S, use_c, 1)
    ti.sync()
    acc_end = s_acc.to_numpy()
    E1 = float(acc_end[8] + acc_end[9])
    E_rel = (E1 - E0) / E0
    bl_mass_frac = float(np.mean(is_bl_np))
    f_geo = 1.0 - max(0.0, 1.0 - 2.0 * h / R_SPHERE) ** 3
    tot_diss = float(cum[5] + cum[6])
    bl_share = float(cum[5] / max(tot_diss, 1e-300))

    if save_slice:
        pd_np = p_diss.to_numpy()[:n_p]
        sl = np.abs(rz) < 0.5 * dh * 1.01
        np.savez(
            OUT_DIR / f"sphere_slice_{scheme}_h{h:g}.npz",
            rx=rx[sl], ry=ry[sl], rz=rz[sl],
            p_diss_norm=pd_np[sl] / E0,
            m_frac=np.full(int(np.sum(sl)), 1.0 / n_p),
            mean_all_p_diss=float(np.mean(pd_np / E0)),
            h=h, R=R_SPHERE, scheme=scheme, bl_enrichment=bl_share / bl_mass_frac,
        )

    return dict(
        h=h, dt=dt, scheme=scheme, n_particles=n_p, steps=nsteps,
        E0=E0, E_rel=E_rel, max_id_e0=max_id_e0, elapsed_s=elapsed,
        ms_per_step=1e3 * elapsed / nsteps,
        bl_mass_frac=bl_mass_frac, bl_geo_frac=f_geo,
        bl_diss_share=bl_share, bl_enrichment=bl_share / bl_mass_frac,
        cum_over_E0=dict(
            tr_weighted=float(cum[0] / E0),
            tr_raw=float(cum[1] / E0),
            Dinc=float(cum[2] / E0),
            Dbl=float(cum[3] / E0),
            Daff=float(cum[4] / E0),
            bl_diss=float(cum[5] / E0),
            int_diss=float(cum[6] / E0),
        ),
    )


def benchmark_3d_timing(schemes=("pic", "flip99", "apic", "aflip99"), n_steps=400, h=0.01, dt=2.5e-6):
    N = int(math.ceil(0.32 / h)) + 2
    n_grid = N * N * N
    D = h * h / 4.0
    timings = {}
    for scheme in schemes:
        use_c = 1 if scheme in ("apic", "aflip99") else 0
        alpha = 0.99 if scheme in ("flip99", "aflip99") else 0.0
        _, _, _, _, n_p, x_np, v_np, C_np, F_np, _, m_val, V0_val = _build_sphere_state(h, use_c)
        _load_slice(n_p, x_np, px)
        _load_slice(n_p, v_np, pv)
        _load_slice(n_p, C_np, pC)
        _load_slice(n_p, F_np, pF)

        for _ in range(30):
            k_clear_grid(n_grid)
            k_p2g(n_p, N, h, dt, m_val, V0_val, D, LAME_S, MU_S, use_c, 0, 0, 1)
            k_grid(n_grid, 0)
            k_g2p(n_p, N, h, dt, 1.0, m_val, D, alpha, use_c, 0, 0, 1, 0)
        ti.sync()

        t0 = time.perf_counter()
        for _ in range(n_steps):
            k_clear_grid(n_grid)
            k_p2g(n_p, N, h, dt, m_val, V0_val, D, LAME_S, MU_S, use_c, 0, 0, 1)
            k_grid(n_grid, 0)
            k_g2p(n_p, N, h, dt, 1.0, m_val, D, alpha, use_c, 0, 0, 1, 0)
        ti.sync()
        dt_wall = time.perf_counter() - t0
        timings[scheme] = dict(n_particles=n_p, steps=n_steps, total_s=dt_wall, ms_per_step=1e3 * dt_wall / n_steps)

    t_pic = timings["pic"]["ms_per_step"]
    for sc in timings:
        timings[sc]["rel_to_pic"] = timings[sc]["ms_per_step"] / t_pic
    return timings


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    cases_3a = [
        ("quad_np1_o0", "quad", 1, 0.0, 0.25, 3.0 / 64.0),
        ("cubic_np1_o0", "cubic", 1, 0.0, 1.0 / 3.0, 1.0 / 18.0),
        ("cubic_np2_o05", "cubic", 2, 0.5, 1.0 / 3.0, 431.0 / 9216.0),
        ("quad_np2_o05", "quad", 2, 0.5, 0.25, 99.0 / 4096.0),
    ]

    pwave_results = {}
    print("=== Step 3A: 3D Periodic P-Wave Dynamic Anisotropy (GPU f64) ===", flush=True)
    for key, basis, np_1d, off, c2, c4 in cases_3a:
        th_3d = (1.0 + (c2 * c2) / c4) / 3.0
        runs = {}
        for scheme in ("apic", "aflip99"):
            ax = run_pwave_3d(30, 2, 0, 0, basis, np_1d, off, scheme, cr=0.1, n_periods=2.0)
            dg = run_pwave_3d(26, 1, 1, 1, basis, np_1d, off, scheme, cr=0.1, n_periods=2.0)
            ratio_tr = dg["loss_per_step_norm"] / ax["loss_per_step_norm"]
            runs[scheme] = dict(axial_200=ax, diag_111=dg, ratio_diag_axis=ratio_tr)
        ratio_apic = runs["apic"]["ratio_diag_axis"]
        ax_drop = abs(runs["apic"]["axial_200"]["E_rel"]) / abs(runs["aflip99"]["axial_200"]["E_rel"])
        dg_drop = abs(runs["apic"]["diag_111"]["E_rel"]) / abs(runs["aflip99"]["diag_111"]["E_rel"])
        print(f"  {key:14s}: Prop.2(3D)={th_3d:.4f}, Meas APIC={ratio_apic:.4f} | "
              f"APIC E_rel=({runs['apic']['axial_200']['E_rel']:+.4f}, {runs['apic']['diag_111']['E_rel']:+.4f}), "
              f"AFLIP=({runs['aflip99']['axial_200']['E_rel']:+.4f}, {runs['aflip99']['diag_111']['E_rel']:+.4f}) "
              f"drop=({ax_drop:.1f}x, {dg_drop:.1f}x) idE0={max(runs['apic']['diag_111']['max_id_e0'], runs['aflip99']['diag_111']['max_id_e0']):.2e}",
              flush=True)
        pwave_results[key] = dict(
            basis=basis, np_1d=np_1d, offset=off, theory_ratio_3d=th_3d,
            axial_drop=ax_drop, diag_drop=dg_drop, runs=runs,
        )

    print("\n=== Step 3B: 3D Non-Conforming Elastic Sphere (GPU f64) ===", flush=True)
    sphere_cases = {}
    dts_3d = (5.0e-6, 2.5e-6, 1.25e-6, 6.25e-7)
    for dt in dts_3d:
        for sc in ("pic", "flip99", "apic", "aflip99", "aflip999"):
            tag = f"{sc}_h0.01_dt{dt:g}"
            r = run_sphere_3d(0.01, dt, sc, t_end=T_END_S, save_slice=False)
            sphere_cases[tag] = r
            print(f"  {tag:24s}: E_rel={r['E_rel']:+.5f}, bl_share={r['bl_diss_share']:.3f}, "
                  f"enrich={r['bl_enrichment']:.2f}x, idE0={r['max_id_e0']:.2e}", flush=True)

    print("\n--- Fine 3D sphere h = 6.25 mm (N_p = 137,376) ---", flush=True)
    fine_cases = {}
    for sc in ("apic", "aflip99"):
        tag = f"{sc}_h0.00625_dt2.5e-06"
        r = run_sphere_3d(0.00625, 2.5e-6, sc, t_end=T_END_S, save_slice=True)
        fine_cases[tag] = r
        print(f"  {tag:28s}: E_rel={r['E_rel']:+.5f}, bl_mass={r['bl_mass_frac']:.4f} (geo={r['bl_geo_frac']:.4f}), "
              f"bl_share={r['bl_diss_share']:.4f}, enrich={r['bl_enrichment']:.2f}x, idE0={r['max_id_e0']:.2e}", flush=True)

    print("\n--- 3D GPU Timing Benchmark (h = 10 mm, N_p = 33,552, ti.cuda f64) ---", flush=True)
    timings = benchmark_3d_timing()
    for sc, tv in timings.items():
        print(f"  {sc:8s}: {tv['ms_per_step']:.4f} ms/step ({tv['rel_to_pic']:.2f}x PIC)", flush=True)

    max_id_3a = max(
        max(r["axial_200"]["max_id_e0"], r["diag_111"]["max_id_e0"])
        for grp in pwave_results.values() for r in grp["runs"].values()
    )
    max_id_3b = max(
        max(r["max_id_e0"] for r in sphere_cases.values()),
        max(r["max_id_e0"] for r in fine_cases.values()),
    )
    summary = dict(
        termination="completed",
        backend="Taichi CUDA (arch=ti.cuda, default_fp=ti.f64)",
        elapsed_s=time.perf_counter() - t_all,
        max_id_e0_3d_pwave=max_id_3a,
        max_id_e0_3d_sphere=max_id_3b,
        pwave_3d=pwave_results,
        sphere_h10=sphere_cases,
        sphere_fine=fine_cases,
        timings_3d_gpu=timings,
    )
    (OUT_DIR / "config.json").write_text(json.dumps(dict(
        R_sphere=R_SPHERE, rho=RHO_S, mu=MU_S, lam=LAME_S, amp=AMP_S, t_end=T_END_S,
        dts_h10=list(dts_3d), h_fine=0.00625, dt_fine=2.5e-6, backend="ti.cuda f64",
    ), indent=1))
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nAll 3D benchmarks finished in {summary['elapsed_s']:.1f}s -> {OUT_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
