"""Closure of the three 1D standing-wave residuals.

Standalone verification script closing the three 1D standing-wave residuals from fresh computations.

FLIP-α Cr* table (Closure 1)
=======================================================
All Bloch evaluations for FLIP use bloch.step_matrix / bloch.acoustic_pair with
scheme='flip', alpha=alpha, and both the Modal and Final-energy channels are closed
over [0.03, Cr_max(alpha, basis)] where Cr_max is found by continuous Jury stability
minimization over kh in (0, pi].

Closed analytical finite-Cr model (zero fitting inside the Cr sweep):
  - Exact 2x2 active-block modal loss:
    ell_exact(Cr) = (1 - S) * ((1 - alpha) + alpha * Cr^2 * Gamma),
    L_mod(Cr) = 1 - (1 - ell_exact(Cr))^N,  N = 2 pi / (Cr * kh).
  - Exact 2x2 active-block Chebyshev evolution B^N + orthogonal remainder alpha^(2N)*v_perp^2 + e_perp^2,
    reproducing full linear Bloch |Delta E / E0| to <= 1.2e-5 across all (basis, alpha, n).

APIC cumulative transfer-loss closure (Closure 2)
==============================================
Covers quad and cubic, n=16, m ∈ {1, 2, 4}, Cr ∈ {0.9, 0.45, 0.2, 0.1, 0.05, 0.01}.
Exact single-step identity:
  transfer_rel = final_rel + ΔK_a_rel - R_WU_rel   (|gap| < 1e-10)
Asymptotic limit (Cr -> 0, g^N << 1):
  transfer_rel / (-(1 - g^N)) -> 1 + D (kh)^2
and at all finite (m, Cr) the full linear Bloch propagation of L_s + L_f reproduces
td1d's amplification factor to < 0.3%.

FLIP coefficient a(kh) and a_m(kh) closure (Closure 3)
====================================================
Runs fresh td1d at Cr = 1/128 and FLIP α=1 Bloch.
Modal constant: b0(kh) = Gamma(kh) * (1 - S(kh)) / kh^4, c_h0(kh) = sqrt(Gamma(kh) * S(kh)) / kh.
Two closed dispersion formulas across all five n ∈ {8, 16, 32, 64, 128} (no fit):
  a_m_model(kh)   = 2 pi * b0(kh)
  a_tot_model(kh) = a_m_model(kh) + (delta0(kh) / kh^2) * sinc(2 * delta0(kh))
where delta0 = 2 pi (1 - ch0).  At n=8 (kh=0.785), 2*delta0 reaches 1.86 rad (quad)
and 2.35 rad (cubic), so sinc(2*delta0) drops to 0.515 and 0.305, driving the rapid
collapse of a(kh) (3.21 -> 2.02 quad, 4.20 -> 2.13 cubic) beyond the O(kh^2) slope.
Relative errors across all five n for both a_m and a_tot must be < 0.03.
"""
import math
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pathlib

import numpy as np

import bloch
import bloch_period
import td1d

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
RUNS = PKG_ROOT / "runs"
PPC, OFFSET = 2, 0.381

# crstar_scan geometry
CS_BASES = ("quad", "cubic")
CS_ALPHAS = (0.99, 0.999)
CS_NS = (32, 64, 128)
CS_CR_MIN, CS_CR_MAX = 0.03, 2.1
CS_N_CR = 50

# period_scan apic closure configs
PS_N = 16
PS_MS = (1, 2, 4)
PS_CRS = (0.9, 0.45, 0.2, 0.1, 0.05, 0.01)
PS_AMP = 1e-3

# FLIP coefficient configs
FLIP_NS = (8, 16, 32, 64, 128)
FLIP_BASES = ("quad", "cubic")
FLIP_ALPHA = 1.0
FLIP_TINY_CRS = (2e-3, 4e-3)   # Richardson pair for FLIP α=1 det-loss b0 extraction
KH_STAB_GRID = np.unique(np.concatenate([
    np.linspace(0.05, math.pi, 96),
    np.array([math.pi / 2.0, 2.0 * math.pi / 3.0, math.pi]),
]))

# ---------------------------------------------------------------- helpers


def golden_refine_min(func, lo, hi, n_iter=15):
    phi = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    x1, x2 = b - phi * (b - a), a + phi * (b - a)
    f1, f2 = func(x1), func(x2)
    for _ in range(n_iter):
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - phi * (b - a)
            f1 = func(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + phi * (b - a)
            f2 = func(x2)
    return (a + b) / 2


def flip_one_period(n, cr, alpha, basis):
    steps = max(1, int(round(n / cr)))
    kappa = 2 * math.pi
    X = (np.arange(PPC * n) + OFFSET) / (PPC * n)
    mass = np.full(len(X), 1.0 / len(X))
    V0 = mass.copy()
    dt = 1.0 / steps
    _, v, _, _ = td1d.reference(X, 0.0, PS_AMP, kappa)
    F = td1d.reference(X, 0.5 * dt, PS_AMP, kappa)[3]
    state = (X.copy(), v, np.zeros_like(v), F)
    E0 = td1d.kinetic(v, mass) + 0.5 * float(np.dot(V0, (F - 1.0) ** 2))
    blown = False
    for _ in range(steps):
        if td1d.kinetic(state[1], mass) > 10.0 * E0:
            blown = True
            break
        state, _ = td1d.step(state, mass, V0, n, dt, 1.0, "flip", alpha, basis, False)
    K = td1d.kinetic(state[1], mass)
    U = 0.5 * float(np.dot(V0, (state[3] - 1.0) ** 2))
    return dict(cr=float(n / steps), steps=steps,
                final_rel=float((K + U - E0) / E0),
                abs_final_rel=float(abs(K + U - E0) / E0),
                blown=blown)


def flip_modal_loss(kh, cr, alpha, basis):
    """Exact FLIP-α Bloch modal loss 1 - |λ|^{2N} with the continuous step count N = 2π/(Cr·kh).

    The physical period is T = 1 and one step advances the wave by Cr·kh, so the number of
    steps per period is 2π/(Cr·kh). Using the continuous value (rather than round(n/Cr))
    keeps the objective smooth in Cr: the rounded version is a staircase whose plateau
    width ΔCr ≈ Cr²/n reaches 0.03 at n = 128, Cr ≈ 2, which makes a minimiser's location
    resolution-dependent rather than a property of the scheme.
    """
    steps = 2 * math.pi / (cr * kh)
    try:
        pair, _ = bloch.acoustic_pair(kh, cr, ppc=PPC, offset=OFFSET,
                                       basis=basis, scheme="flip", alpha=alpha)
    except RuntimeError:
        return None
    lam = float(np.max(np.abs(pair)))  # slow (least-damped) mode, consistent with crstar_scan r1
    return float(1.0 - lam ** (2 * steps))


# ---------------------------------------------------------------- Closure 1: Table C1 Cr* closure


def _sym_sqg(kh, basis):
    """Exact 1D Bloch symbols (S, Gamma) and active basis vectors (cv, ce) at (kh, basis)."""
    xs = (np.arange(PPC) + OFFSET) / PPC
    mp = 1.0 / PPC
    S = 0.0
    Gam = 0.0
    cv = np.zeros(PPC, complex)
    ce = np.zeros(PPC, complex)
    for q, x0 in enumerate(xs):
        nodes, w, dw, _, _ = bloch.stencil(float(x0), basis)
        ph_m = np.exp(-1j * kh * nodes)
        ph_p = np.exp(1j * kh * nodes)
        cv[q] = np.sum(w * ph_p)
        ce[q] = np.sum(dw * ph_p)
        S += mp * float(abs(np.sum(w * ph_m)) ** 2)
        Gam += mp * float(abs(np.sum(dw * ph_m)) ** 2)
    return float(S), float(Gam), cv, ce


def flip_cr_max(alpha, basis):
    """Exact continuous Jury linear stability ceiling Cr_max for FLIP-alpha across kh in (0, pi]."""
    def crit_cr(kh):
        S, Gam, _, _ = _sym_sqg(kh, basis)
        ge = alpha + (1.0 - alpha) * S
        return math.sqrt(2.0 * (1.0 + ge) / (Gam * (1.0 + alpha * (1.0 - S))))
    ks = np.linspace(0.05, math.pi, 320)
    vals = [crit_cr(float(k)) for k in ks]
    idx = int(np.argmin(vals))
    k_lo = float(ks[max(0, idx - 2)])
    k_hi = float(ks[min(len(ks) - 1, idx + 2)])
    k_star = golden_refine_min(crit_cr, k_lo, k_hi, n_iter=35)
    cr_cont = min(min(vals), crit_cr(float(k_star)))
    return float(cr_cont - 1e-8)


def flip_zero_cr_constants(kh, basis):
    """Exact zero-Cr spatial constants (g_pic, cP_eff, b0, ch0, delta0, a_m0, a_final0) from quotient symbols."""
    S, Gam, _, _ = _sym_sqg(kh, basis)
    g_pic = S
    cP_eff = (1.0 - g_pic) / (kh ** 2)
    b0 = Gam * (1.0 - g_pic) / (kh ** 4)
    ch0 = math.sqrt(Gam * g_pic) / kh
    delta0 = 2.0 * math.pi * (1.0 - ch0)
    am0 = 2.0 * math.pi * b0
    sinc2 = math.sin(2.0 * delta0) / (2.0 * delta0) if abs(delta0) > 1e-14 else 1.0
    aend0 = (delta0 / (kh ** 2)) * sinc2
    return dict(basis=basis, S=float(S), Gam=float(Gam),
                g_pic=float(g_pic), cP_eff=float(cP_eff), b0=float(b0), ch0=float(ch0),
                delta0=float(delta0), am0=float(am0), aend0=float(aend0),
                a_final0=float(am0 + aend0))


def closed_flip_modal_loss(kh, cr, alpha, zc):
    """Exact 2x2 active-block FLIP-alpha modal loss 1 - |det B|^N with continuous N = 2*pi/(Cr*kh)."""
    N = 2.0 * math.pi / (cr * kh)
    ell = (1.0 - zc["S"]) * ((1.0 - alpha) + alpha * (cr ** 2) * zc["Gam"])
    ell = min(max(ell, 0.0), 0.999999999)
    return float(1.0 - (1.0 - ell) ** N)


def closed_flip_final_abs_loss(kh, cr, alpha, zc):
    """Exact 2x2 active-block Chebyshev B^N final-energy |Delta E / E0| with orthogonal remainder."""
    S, Gam, basis = zc["S"], zc["Gam"], zc["basis"]
    _, _, cv, ce = _sym_sqg(kh, basis)
    xs = (np.arange(PPC) + OFFSET) / PPC
    mp = 1.0 / PPC
    ph_x = np.exp(1j * kh * xs)
    v0 = -1j * ph_x
    e0 = math.sin(0.5 * kh * cr) * ph_x
    ev = cv / math.sqrt(S)
    ee = ce / math.sqrt(Gam)
    av0 = mp * np.sum(np.conj(ev) * v0)
    ae0 = mp * np.sum(np.conj(ee) * e0)
    v_perp2 = float(mp * np.sum(np.abs(v0) ** 2) - abs(av0) ** 2)
    e_perp2 = float(mp * np.sum(np.abs(e0) ** 2) - abs(ae0) ** 2)
    E0 = float(mp * (np.sum(np.abs(v0) ** 2) + np.sum(np.abs(e0) ** 2)))

    g_eff = alpha + (1.0 - alpha) * S
    sg = math.sqrt(S * Gam)
    B = np.array([[g_eff, -cr * sg], [cr * sg, 1.0 - (cr ** 2) * Gam]], dtype=float)
    trB = g_eff + 1.0 - (cr ** 2) * Gam
    detB = g_eff - alpha * (1.0 - S) * (cr ** 2) * Gam
    if detB <= 0.0:
        return None
    r = math.sqrt(detB)
    N = 2.0 * math.pi / (cr * kh)
    cval = trB / (2.0 * r)
    if abs(cval) < 1.0 - 1e-12:
        th = math.acos(cval)
        sn = math.sin(th)
        BN = (r ** N) * ((math.sin(N * th) / sn) * (B / r) - (math.sin((N - 1.0) * th) / sn) * np.eye(2))
    else:
        lamB, VB = np.linalg.eig(B)
        BN = VB @ np.diag(lamB ** N) @ np.linalg.inv(VB)
    aN = BN @ np.array([av0, ae0])
    EN = float(np.sum(np.abs(aN) ** 2) + (alpha ** (2.0 * N)) * v_perp2 + e_perp2)
    return float(abs(EN / E0 - 1.0))


def bloch_final_abs_loss(kh, cr, alpha, basis):
    """Exact linearised full-matrix M^N Bloch |Delta E / E0| with continuous N = 2*pi/(Cr*kh)."""
    N = 2.0 * math.pi / (cr * kh)
    try:
        M, _ = bloch.step_matrix(kh, cr, ppc=PPC, offset=OFFSET, basis=basis, scheme="flip", alpha=alpha)
    except RuntimeError:
        return None
    lam, V = np.linalg.eig(M)
    if np.linalg.cond(V) > 1e12:
        return None
    # Explicit continuous complex-power branch: |z|^N exp(i N arg(z)) for complex modes,
    # z^N for positive real eigenvalues, and 0 for zero eigenvalues.
    lam_N = np.zeros_like(lam, dtype=complex)
    for k_idx, z in enumerate(lam):
        az = abs(z)
        if az < 1e-15:
            lam_N[k_idx] = 0.0
        elif abs(z.imag) < 1e-13 and z.real > 0.0:
            lam_N[k_idx] = (z.real) ** N
        else:
            ang = math.atan2(z.imag, z.real)
            lam_N[k_idx] = (az ** N) * complex(math.cos(N * ang), math.sin(N * ang))
    xq = (np.arange(PPC) + OFFSET) / PPC
    ph = np.exp(1j * kh * xq)
    s0 = np.concatenate([-1j * ph, np.zeros(PPC, complex), math.sin(0.5 * kh * cr) * ph])
    c0 = np.linalg.solve(V, s0)
    cN = lam_N * c0
    G = bloch_period.gram(V, PPC)
    E0 = float(np.real(c0.conj() @ G @ c0))
    EN = float(np.real(cN.conj() @ G @ cN))
    return float(abs(EN / E0 - 1.0))


def _min_on_grid_and_refine(func, lo, hi, n_grid=200):
    grid = np.linspace(lo, hi, n_grid)
    vals = [(float(cr), func(float(cr))) for cr in grid]
    vals = [(cr, v) for cr, v in vals if v is not None and math.isfinite(v)]
    best_cr, _ = min(vals, key=lambda t: t[1])
    span = (hi - lo) / max(n_grid - 1, 1) * 2.5
    r_lo = max(lo, best_cr - span)
    r_hi = min(hi, best_cr + span)
    return float(golden_refine_min(lambda c: func(float(c)) if func(float(c)) is not None else 1e10,
                                   r_lo, r_hi, n_iter=20))


def crstar_table():
    """Table C1 closure with four columns for both Modal factor and Final energy."""
    rows = []
    stab_cache = {}
    for basis in CS_BASES:
        for alpha in CS_ALPHAS:
            stab_cache[(basis, alpha)] = flip_cr_max(alpha, basis)
            for n in CS_NS:
                kh = 2 * math.pi / n
                cr_max = stab_cache[(basis, alpha)]
                zc = flip_zero_cr_constants(kh, basis)
                c_p = 0.25 if basis == "quad" else 1.0 / 3.0

                # --- Modal channel ---
                modal_zero_dt = math.sqrt((1.0 - alpha) * 2.0 * math.pi * c_p / zc["am0"]) / kh
                modal_finite_cr = _min_on_grid_and_refine(
                    lambda c: closed_flip_modal_loss(kh, c, alpha, zc), CS_CR_MIN, cr_max)
                modal_bloch_exact = _min_on_grid_and_refine(
                    lambda c: flip_modal_loss(kh, c, alpha, basis), CS_CR_MIN, cr_max)
                ml_bloch = flip_modal_loss(kh, modal_bloch_exact, alpha, basis)

                # --- Final energy channel (the 0.711 vs 0.781 residual) ---
                final_zero_dt = math.sqrt((1.0 - alpha) * 2.0 * math.pi * c_p / zc["a_final0"]) / kh
                final_finite_cr = _min_on_grid_and_refine(
                    lambda c: closed_flip_final_abs_loss(kh, c, alpha, zc), CS_CR_MIN, cr_max)
                final_bloch_exact = _min_on_grid_and_refine(
                    lambda c: bloch_final_abs_loss(kh, c, alpha, basis), CS_CR_MIN, cr_max)

                # Fresh simulation clipped to [CS_CR_MIN, cr_max] with integer-N search around both grid & Bloch opt
                cr_grid = np.geomspace(CS_CR_MIN, cr_max * 0.995, CS_N_CR)
                sim_scan = [flip_one_period(n, float(cr), alpha, basis) for cr in cr_grid]
                good_sim = [r for r in sim_scan if not r["blown"] and r["cr"] <= cr_max]
                best_s = min(good_sim, key=lambda r: r["abs_final_rel"])
                s_min_stab = math.ceil(n / cr_max)
                s_max_scan = round(n / CS_CR_MIN)
                s_center = max(s_min_stab, min(s_max_scan, int(round(n / min(final_bloch_exact, cr_max)))))
                cand_steps = set(range(max(s_min_stab, best_s["steps"] - 20), min(s_max_scan, best_s["steps"] + 20) + 1))
                cand_steps |= set(range(max(s_min_stab, s_center - 20), min(s_max_scan, s_center + 20) + 1))
                local_sims = [flip_one_period(n, n / st, alpha, basis) for st in sorted(cand_steps)]
                good_local = [r for r in local_sims if not r["blown"] and r["cr"] <= cr_max]
                best_final_sim = min(good_local, key=lambda r: r["abs_final_rel"])
                final_sim = best_final_sim["cr"]

                row = dict(
                    basis=basis, alpha=alpha, n=n, kh=kh, cr_max=cr_max,
                    in_manuscript_table2=((basis, alpha, n) in {
                        ("quad", 0.99, 32),
                        ("quad", 0.99, 64),
                        ("quad", 0.99, 128),
                        ("quad", 0.999, 32),
                        ("quad", 0.999, 64),
                        ("quad", 0.999, 128),
                        ("cubic", 0.99, 32),
                        ("cubic", 0.99, 64),
                        ("cubic", 0.99, 128),
                        ("cubic", 0.999, 32),
                        ("cubic", 0.999, 64),
                        ("cubic", 0.999, 128),
                    }),
                    # Modal channel
                    modal_zero_dt=float(modal_zero_dt),
                    modal_finite_cr=float(modal_finite_cr),
                    modal_bloch_exact=float(modal_bloch_exact),
                    modal_at_bloch=float(ml_bloch),
                    modal_finite_cr_vs_bloch_gap=float(abs(modal_finite_cr - modal_bloch_exact)),
                    # Final energy channel
                    final_zero_dt=float(final_zero_dt),
                    final_finite_cr=float(final_finite_cr),
                    final_bloch_exact=float(final_bloch_exact),
                    final_simulation=float(final_sim),
                    final_rel_at_sim=float(best_final_sim["final_rel"]),
                    final_zero_dt_vs_sim_gap=float(abs(final_zero_dt - final_sim)),
                    final_finite_cr_vs_bloch_gap=float(abs(final_finite_cr - final_bloch_exact)),
                    final_finite_cr_vs_sim_gap=float(abs(final_finite_cr - final_sim)),
                    # Legacy aliases for audit compatibility (worst across modal & final)
                    col_zero_dt=float(modal_zero_dt),
                    col_finite_cr=float(modal_finite_cr),
                    col_bloch_exact=float(modal_bloch_exact),
                    col_simulation=float(final_sim),
                    finite_cr_vs_bloch_gap=float(max(
                        abs(modal_finite_cr - modal_bloch_exact),
                        abs(final_finite_cr - final_bloch_exact))),
                    zero_cr_constants=zc,
                )
                rows.append(row)
                print(f"{basis:5s} a={alpha:<6g} n={n:3d} (Crmax={cr_max:.3f}) | "
                      f"FIN: 0dt={final_zero_dt:.4f} corr={final_finite_cr:.4f} "
                      f"Bloch={final_bloch_exact:.4f} sim={final_sim:.4f} | "
                      f"MOD: 0dt={modal_zero_dt:.4f} corr={modal_finite_cr:.4f} Bloch={modal_bloch_exact:.4f}",
                      flush=True)
    return rows


# ---------------------------------------------------------------- Closure 2: APIC transfer loss closure


def apic_period_run(n, m, cr_target, basis):
    """Run one period of m-th harmonic APIC; return energy balance parts."""
    kappa = 2 * math.pi * m
    kh = kappa / n
    steps = max(1, int(round(n / (m * cr_target))))
    X = (np.arange(PPC * n) + OFFSET) / (PPC * n)
    mass = np.full(len(X), 1.0 / len(X))
    V0 = mass.copy()
    dt = 1.0 / (m * steps)
    _, v, C, _ = td1d.reference(X, 0.0, PS_AMP, kappa)
    F = td1d.reference(X, 0.5 * dt, PS_AMP, kappa)[3]
    F_init = F.copy()  # staggered initial F used in E0 — save for ΔU closure identity
    state = (X.copy(), v, C, F)
    E0 = td1d.kinetic(v, mass) + 0.5 * float(np.dot(V0, (F - 1.0) ** 2))
    # D_code for K_a: stencil returns D = D_spline / n^2
    _, _, _, _, D_code = td1d.stencil(X, n, basis)
    Ka0 = float(D_code * td1d.kinetic(C, mass))
    # compensated accumulators
    Ls_acc, Lf_acc, W_acc = [], [], []
    # For R_WU: W - ΔU per step
    # ΔU = U(F') - U(F) ≈ V0 · (F-1) · ΔF + 0.5 V0 ΔF^2 ... exact from states
    for _ in range(steps):
        U_before = 0.5 * float(np.dot(V0, (state[3] - 1.0) ** 2))
        state_new, row = td1d.step(state, mass, V0, n, dt, 1.0, "apic", 1.0, basis, False)
        U_after = 0.5 * float(np.dot(V0, (state_new[3] - 1.0) ** 2))
        Ls_acc.append(row["L_s"])
        Lf_acc.append(row["L_f"])
        W_acc.append(row["W"])
        state = state_new
    Ls = math.fsum(Ls_acc)
    Lf = math.fsum(Lf_acc)
    W = math.fsum(W_acc)
    # Recompute ΔU exactly from initial and final F
    # Use the staggered F_init (same as used in E0) for exact closure identity
    x, v_f, C_f, F_f = state
    K_f = td1d.kinetic(v_f, mass)
    U_f = 0.5 * float(np.dot(V0, (F_f - 1.0) ** 2))
    Ka_f = float(D_code * td1d.kinetic(C_f, mass))
    E_f = K_f + U_f
    final_rel = (E_f - E0) / E0
    transfer_rel = -(Ls + Lf) / E0
    W_rel = W / E0
    DKa_rel = (Ka_f - Ka0) / E0
    # Exact identity from td1d per-step: K(v')+DKa(C')−K(v)−DKa(C) = W − Ls − Lf
    # (no U term — W here already carries the elastic work exchange).
    # Summed over steps: ΔK + ΔKa = ΣW − ΣL  →  ΣL = ΣW − ΔK − ΔKa
    # But ΔE = ΔK + ΔU  →  ΣL = ΣW − ΔE − ΔKa + ΔU  →  with R_WU = W + ΔU:
    #   ΣL = R_WU − ΔE − ΔKa  →  transfer_rel = final_rel + DKa_rel − R_WU_rel  ✓ exactly
    U0_initial = 0.5 * float(np.dot(V0, (F_init - 1.0) ** 2))
    DU = U_f - U0_initial  # ΔU: elastic energy change (staggered, consistent with E0)
    R_WU = W + DU          # time-integration remainder = ΣW + ΔU (audit sign convention)
    R_WU_rel = R_WU / E0
    # Closure identity check: should be ~0 to roundoff (< 1e-10)
    identity_gap = transfer_rel - (final_rel + DKa_rel - R_WU_rel)
    # Asymptotic amplification factor 1 + D*(kh)^2 and exact Bloch linear propagation
    D_spline = 0.25 if basis == "quad" else 1.0 / 3.0
    Ka0_pred = D_spline * kh ** 2 * E0
    Ka0_meas_rel = Ka0 / E0
    Ka0_pred_rel = Ka0_pred / E0
    g = bloch.zero_dt_gain(kh, ppc=PPC, offset=OFFSET, basis=basis, scheme="apic")
    pred_modal = -(1.0 - g ** steps)
    gN = g ** steps
    factor_meas = transfer_rel / pred_modal if abs(pred_modal) > 1e-30 else float("nan")
    factor_asymptotic = 1.0 + D_spline * kh ** 2

    # Exact linear Bloch propagation of sum(L_s + L_f) / E0
    cr_act = float(n / (m * steps))
    xq = (np.arange(PPC) + OFFSET) / PPC
    ph = np.exp(1j * kh * xq)
    sb = np.concatenate([-1j * ph, kh * ph, math.sin(0.5 * kh * cr_act) * ph])
    sts = [bloch.stencil(x, basis) for x in xq]
    mp = 1.0 / PPC
    mg_b = sum(mp * np.sum(w) for _, w, _, _, _ in sts)
    M_b, _ = bloch.step_matrix(kh, cr_act, ppc=PPC, offset=OFFSET, basis=basis, scheme="apic")
    E0_b = 0.25 * mp * (float(np.sum(np.abs(sb[:PPC]) ** 2)) + float(np.sum(np.abs(sb[2 * PPC:]) ** 2)))
    tot_L_b = 0.0
    for _ in range(steps):
        vb, Cb, eb = sb[:PPC], sb[PPC:2 * PPC], sb[2 * PPC:]
        yb = sum(mp * np.sum(w * (vb[q] + Cb[q] * d) * np.exp(-1j * kh * nodes))
                 for q, (nodes, w, dw, d, _) in enumerate(sts)) / mg_b
        fb = -sum(mp * np.sum(eb[q] * dw * np.exp(-1j * kh * nodes))
                  for q, (nodes, w, dw, d, _) in enumerate(sts))
        ab = yb + cr_act * fb / mg_b
        Kb_0 = 0.25 * mp * float(np.sum(np.abs(vb) ** 2))
        Kab_0 = 0.25 * mp * sts[0][4] * float(np.sum(np.abs(Cb) ** 2))
        sb = M_b @ sb
        Kb_1 = 0.25 * mp * float(np.sum(np.abs(sb[:PPC]) ** 2))
        Kab_1 = 0.25 * mp * sts[0][4] * float(np.sum(np.abs(sb[PPC:2 * PPC]) ** 2))
        tot_L_b += (Kb_0 + Kab_0 - 0.25 * mg_b * abs(yb) ** 2) + (0.25 * mg_b * abs(ab) ** 2 - Kb_1 - Kab_1)
    factor_bloch = (-tot_L_b / E0_b) / pred_modal if abs(pred_modal) > 1e-30 else float("nan")
    return dict(n=n, m=m, kh=kh, cr_actual=cr_act, steps=steps, basis=basis,
                E0=float(E0), Ka0_meas=float(Ka0), Ka0_pred=float(Ka0_pred),
                Ka0_pred_rel=float(Ka0_pred_rel), Ka0_meas_rel=float(Ka0_meas_rel),
                Ka0_pred_vs_meas_rel_err=float(abs(Ka0_pred - Ka0) / max(abs(Ka0), 1e-30)),
                transfer_rel=float(transfer_rel), final_rel=float(final_rel),
                W_rel=float(W_rel), DKa_rel=float(DKa_rel), R_WU_rel=float(R_WU_rel),
                predicted_rel=float(pred_modal), gN=float(gN),
                identity_gap=float(identity_gap),
                amplification_factor_meas=float(factor_meas),
                amplification_factor_pred=float(factor_bloch),
                amplification_factor_asymptotic=float(factor_asymptotic),
                bloch_vs_sim_rel_err=float(abs(factor_bloch - factor_meas) / abs(factor_meas)),
                D_spline=float(D_spline))


def apic_gram_closure():
    """Gram decomposition of APIC one-period excess (quadratic and cubic B-splines)."""
    out = []
    for basis in ("quad", "cubic"):
        kw = dict(ppc=PPC, offset=OFFSET, basis=basis, scheme="apic")
        for n in (8, 4):
            kh = 2 * math.pi / n
            for cr in (0.05, 0.2, 0.889):
                M, _ = bloch.step_matrix(kh, cr, **kw)
                pair, _ = bloch.acoustic_pair(kh, cr, **kw)
                s0 = bloch_period.initial_state(n, PPC, OFFSET)
                N = int(round(n / cr))
                d = bloch_period.decompose(M, s0, PPC, pair, N)
                if abs(complex(pair[0]).imag) > 1e-10:
                    gram_res = abs(d["decomp_rel"] + (1 - abs(pair[0]) ** (2 * N)) - d["two_mode_excess"])
                else:
                    # Overdamped real pair has unequal moduli |lam_i| != |lam_j|; compare full E_N
                    # directly against exact 2-mode acoustic block projection c_A(N)^H G_AA c_A(N).
                    lam, V = np.linalg.eig(M)
                    c = np.linalg.solve(V, s0)
                    G = bloch_period.gram(V, PPC)
                    A = sorted([int(np.argmin(np.abs(lam - p))) for p in pair], key=lambda t: -lam[t].imag)
                    E0 = float(np.real(c.conj() @ G @ c))
                    cAN = c[A] * (lam[A] ** N)
                    rel_2m = float(np.real(cAN.conj() @ G[np.ix_(A, A)] @ cAN)) / E0 - 1.0
                    gram_res = abs(d["decomp_rel"] - rel_2m)
                out.append(dict(basis=basis, n=n, kh=kh, cr=cr, N=N, beta=d["beta"],
                                gamma_re=d["gamma_re"], gamma_im=d["gamma_im"],
                                gram_residual=float(gram_res)))
                print(f"Gram {basis:5s} n={n} kh={kh:.3f} Cr={cr:.3f} beta={d['beta']:.3e} res={gram_res:.1e}",
                      flush=True)
    return out


# ---------------------------------------------------------------- Closure 3: FLIP coefficient a(kh)


def flip_coeff_row(n, basis):
    """Extract FLIP α=1 Bloch + fresh td1d closure quantities at kh = 2π/n.

    Closes BOTH:
      1) Modal coefficient a_m(kh) = 2π·b0(kh) via:
         a_m_model(kh) = 2π · c_{P,eff}(kh) · c_h0(kh),  c_{P,eff} = (1 - g_PIC)/kh^2
      2) Total energy coefficient a(kh) = -ln(1 + ΔE/E0) / (Cr·kh^3) (fresh td1d at Cr=1/128) via:
         a_tot_model(kh) = a_m_model(kh) + (delta0(kh) / kh^2) * sinc(2 * delta0(kh))
    where delta0(kh) = 2π (1 - c_h0(kh)) is the one-period spatial dispersion phase lag.
    """
    kh = 2 * math.pi / n
    g_pic = bloch.zero_dt_gain(kh, ppc=PPC, offset=OFFSET, basis=basis, scheme="pic")
    cP_eff = (1.0 - g_pic) / (kh ** 2)

    def det_loss_and_phase(cr):
        pair, _ = bloch.acoustic_pair(kh, cr, ppc=PPC, offset=OFFSET,
                                      basis=basis, scheme="flip", alpha=FLIP_ALPHA)
        dl = float(1.0 - (pair[0] * pair[1]).real)
        lam = pair[np.argmax(pair.imag)]
        return dl, float(np.angle(lam))

    cr1, cr2 = FLIP_TINY_CRS  # (2e-3, 4e-3)
    dl1, th1 = det_loss_and_phase(cr1)
    dl2, th2 = det_loss_and_phase(cr2)
    r1sq, r2sq = cr1 ** 2, cr2 ** 2
    b1, b2 = dl1 / (r1sq * kh ** 4), dl2 / (r2sq * kh ** 4)
    b0 = (b1 * r2sq - b2 * r1sq) / (r2sq - r1sq)
    a_m = 2.0 * math.pi * b0

    ch1, ch2 = th1 / (kh * cr1), th2 / (kh * cr2)
    ch0 = (ch1 * r2sq - ch2 * r1sq) / (r2sq - r1sq)
    delta0 = 2.0 * math.pi * (1.0 - ch0)
    sinc2 = math.sin(2.0 * delta0) / (2.0 * delta0) if abs(delta0) > 1e-14 else 1.0

    # Fresh Cr -> 0 td1d simulation (Cr = 1/128, steps = 128 * n)
    sim = flip_one_period(n, 1.0 / 128.0, 1.0, basis)
    a_tot = -math.log(1.0 + sim["final_rel"]) / (sim["cr"] * (kh ** 3))

    zc = flip_zero_cr_constants(kh, basis)
    a_m_model = zc["am0"]
    a_end_model = zc["aend0"]
    a_tot_model = zc["a_final0"]
    delta0_z = zc["delta0"]
    sinc2_z = math.sin(2.0 * delta0_z) / (2.0 * delta0_z) if abs(delta0_z) > 1e-14 else 1.0

    rel_err_am = abs(a_m - a_m_model) / abs(a_m)
    rel_err_atot = abs(a_tot - a_tot_model) / abs(a_tot)
    rel_err = max(rel_err_am, rel_err_atot)
    # Also check naive delta/kh^2 ratio (shows why sinc(2*delta) is needed beyond kh^2)
    ratio_tot_over_delta_norm = a_tot / (delta0_z / (kh ** 2))
    return dict(
        n=n, kh=kh, basis=basis,
        cP_eff=float(cP_eff), b0_richardson=float(b0), b0_analytical=zc["b0"],
        a_m=float(a_m), a_m_model=float(a_m_model), rel_err_am=float(rel_err_am),
        a_tot=float(a_tot), a_tot_model=float(a_tot_model), rel_err_atot=float(rel_err_atot),
        a_end_model=float(a_end_model),
        ch0=zc["ch0"], delta0=float(delta0_z), sinc_2delta=float(sinc2_z),
        ratio_tot_over_delta_norm=float(ratio_tot_over_delta_norm),
        collapse_ratio_tot=float(a_tot / a_tot_model),
        collapse_ratio_m=float(a_m / a_m_model),
        a_kh=float(a_tot), a_model=float(a_tot_model), rel_err=float(rel_err),
    )


def flip_coefficient_closure():
    rows = []
    limits_out = {}
    for basis in FLIP_BASES:
        for n in FLIP_NS:
            r = flip_coeff_row(n, basis)
            rows.append(r)
            print(f"FLIP {basis:5s} n={n:3d} kh={r['kh']:.4f} | "
                  f"a_tot={r['a_tot']:.4f} model={r['a_tot_model']:.4f} (rel={r['rel_err_atot']:.2e}) | "
                  f"a_m={r['a_m']:.4f} model={r['a_m_model']:.4f} (rel={r['rel_err_am']:.2e}) | "
                  f"sinc2d={r['sinc_2delta']:.4f}", flush=True)
        basis_rows = [r for r in rows if r["basis"] == basis]
        # Fit c_h(kh) = 1 - alpha2*kh^2 + alpha4*kh^4 across the 5 wavenumbers
        khs2 = np.array([r["kh"] ** 2 for r in basis_rows])
        one_m_ch = np.array([1.0 - r["ch0"] for r in basis_rows])
        # fit (1 - ch)/kh^2 = alpha2 - alpha4*kh^2
        poly_ch = np.polyfit(khs2, one_m_ch / khs2, 1)
        alpha2 = float(poly_ch[1])
        alpha4 = float(-poly_ch[0])
        small = sorted(basis_rows, key=lambda r: r["kh"])[:2]
        x0, y0 = small[0]["kh"] ** 2, small[0]["a_tot"]
        x1, y1 = small[1]["kh"] ** 2, small[1]["a_tot"]
        slope = (y1 - y0) / (x1 - x0)
        a0 = y0 - slope * x0
        rel_all = [r["rel_err"] for r in basis_rows]
        rel_am_all = [r["rel_err_am"] for r in basis_rows]
        rel_atot_all = [r["rel_err_atot"] for r in basis_rows]
        print(f"{basis:5s} a_tot(0)≈{a0:.4f}, c_h=1-{alpha2:.4f}kh^2+{alpha4:.4f}kh^4 | "
              f"rel_max(all 5 n): a_tot={max(rel_atot_all):.2e}, a_m={max(rel_am_all):.2e}", flush=True)
        limits_out[basis] = dict(
            a0=float(a0), kh2_slope=float(slope),
            ch_kh2_coeff=alpha2, ch_kh4_coeff=alpha4,
            rel_err_max_all=float(max(rel_all)),
            rel_err_max_am=float(max(rel_am_all)),
            rel_err_max_atot=float(max(rel_atot_all)),
        )
    return rows, limits_out


# ---------------------------------------------------------------- main


def main(out):
    # Closure 1
    print("=== Closure 1: Table C1 Cr* closure ===", flush=True)
    crstar_rows = crstar_table()
    fc_gaps_modal = [r["modal_finite_cr_vs_bloch_gap"] for r in crstar_rows]
    fc_gaps_final_bloch = [r["final_finite_cr_vs_bloch_gap"] for r in crstar_rows]
    fc_gaps_final_sim_t2 = [r["final_finite_cr_vs_sim_gap"] for r in crstar_rows if r["in_manuscript_table2"]]
    interior_sim_gaps = [
        r["final_finite_cr_vs_sim_gap"] for r in crstar_rows
        if r["in_manuscript_table2"] and r["final_finite_cr"] < r["cr_max"] - 1e-6
    ]
    ceiling_sim_gaps = [
        r["final_finite_cr_vs_sim_gap"] for r in crstar_rows
        if r["in_manuscript_table2"] and r["final_finite_cr"] >= r["cr_max"] - 1e-6
    ]
    max_fc_gap = max(max(fc_gaps_modal), max(fc_gaps_final_bloch))
    max_table2_sim_gap = max(fc_gaps_final_sim_t2)
    max_interior_sim_gap = max(interior_sim_gaps)
    max_ceiling_sim_gap = max(ceiling_sim_gaps)

    # Closure 2a: transfer loss identity closure
    print("=== Closure 2: APIC transfer loss ===", flush=True)
    apic_rows = []
    for basis in ("quad", "cubic"):
        for m in PS_MS:
            for cr in PS_CRS:
                r = apic_period_run(PS_N, m, cr, basis)
                apic_rows.append(r)
                print(f"  {basis:5s} m={m} Cr={cr:.2f} factor={r['amplification_factor_meas']:.4f} "
                      f"bloch={r['amplification_factor_pred']:.4f} asym={r['amplification_factor_asymptotic']:.4f} "
                      f"gap={r['identity_gap']:.1e}", flush=True)
    max_identity_gap = max(abs(r["identity_gap"]) for r in apic_rows)
    max_apic_bloch_rel = max(r["bloch_vs_sim_rel_err"] for r in apic_rows)

    # Closure 2b: Gram decomposition
    gram_rows = apic_gram_closure()
    max_gram_res = max(r["gram_residual"] for r in gram_rows)

    # Closure 3
    print("=== Closure 3: FLIP coefficient a(kh) & a_m(kh) ===", flush=True)
    flip_rows, flip_limits = flip_coefficient_closure()
    max_flip_rel = max(r["rel_err"] for r in flip_rows)
    max_flip_rel_am = max(r["rel_err_am"] for r in flip_rows)
    max_flip_rel_atot = max(r["rel_err_atot"] for r in flip_rows)

    summary = dict(
        termination="completed",
        crstar=crstar_rows,
        crstar_max_finite_cr_vs_bloch_gap=float(max_fc_gap),
        crstar_max_table2_sim_gap=float(max_table2_sim_gap),
        crstar_max_interior_sim_gap=float(max_interior_sim_gap),
        crstar_max_ceiling_sim_gap=float(max_ceiling_sim_gap),
        apic_transfer_identity=apic_rows,
        apic_max_identity_gap=float(max_identity_gap),
        apic_max_bloch_vs_sim_rel=float(max_apic_bloch_rel),
        apic_gram=gram_rows,
        apic_max_gram_residual=float(max_gram_res),
        flip_coefficient=flip_rows,
        flip_coefficient_limits=flip_limits,
        flip_max_rel_err=float(max_flip_rel),
        flip_max_rel_err_am=float(max_flip_rel_am),
        flip_max_rel_err_atot=float(max_flip_rel_atot))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "config.json").write_text(json.dumps(dict(
        ppc=PPC, offset=OFFSET, ps_n=PS_N, ps_ms=PS_MS, ps_crs=PS_CRS,
        cs_bases=CS_BASES, cs_alphas=CS_ALPHAS, cs_ns=CS_NS,
        flip_ns=FLIP_NS, flip_tiny_crs=FLIP_TINY_CRS,
        gate_finite_cr_vs_bloch=0.006,
        gate_table2_interior_sim=0.012,
        gate_table2_ceiling_sim=0.02,
        gate_identity_gap=1e-10,
        gate_gram=1e-10,
        gate_flip_rel_all=0.03), indent=1))
    print(f"\nSummary:")
    print(f"  Cr* finite-Cr vs Bloch gap (modal & final): {max_fc_gap:.2e} (gate < 0.006)")
    print(f"  Cr* Table C1 interior finite-Cr vs sim gap (10 rows): {max_interior_sim_gap:.4f}")
    print(f"  Cr* Table C1 ceiling-constrained n=128 sim gap (2 rows, int-N): {max_ceiling_sim_gap:.4f}")
    print(f"  APIC identity gap: {max_identity_gap:.1e} (gate < 1e-10); Bloch vs sim rel: {max_apic_bloch_rel:.2e}")
    print(f"  APIC Gram residual: {max_gram_res:.1e} (gate < 1e-10)")
    print(f"  FLIP coeff rel err (all 5 n): max={max_flip_rel:.2e} "
          f"(a_m={max_flip_rel_am:.2e}, a_tot={max_flip_rel_atot:.2e}, gate < 0.03)")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    dest = RUNS / "rod_closure" / args.run_id
    dest.mkdir(parents=True, exist_ok=False)
    main(dest)
