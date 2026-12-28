"""Spectral analysis and optimal Courant number of alpha-AFLIP on the periodic rod.

Scheme: AFLIP keeps the APIC affine momentum C_p in the P2G step and rebuilds C_p from
the updated grid velocity; the particle velocity is the FLIP-alpha blend
    v' = alpha (v + S(a - y)) + (1 - alpha) S a.
FLIP-PIC (C_p = 0, same blend) is run as a control.

Order facts (pure AFLIP, alpha = 1):
  per-step modal loss = c_A * Cr^2 * (kh)^6
  one-period modal loss = 2 pi * c_A * Cr * (kh)^5
  c_A approximately equals the APIC 4th-order c_4 evaluated at the run offset;
  doubling the resolution at fixed Cr divides the per-step loss by 64 (kh factor).

Two distinct optima are reported for each (basis, alpha, n):
  (a) Cr*_modal  : minimises 1 - |lambda|^{2N} from the Bloch matrix;
                   analytic law: Cr*_AF,modal = sqrt((1 - alpha) / alpha) / kh (spline-independent);
  (b) Cr*_final  : minimises |E_final - E0| / E0 (absolute value -- energy overshoot
                   is not treated as a minimum);
                   attributed to balance of the symplectic-Euler endpoint phase term
                   ~ c_E Cr(kh)^3 and the AFLIP-alpha dissipation ~ (1-alpha)c_A(kh)^3/Cr;
                   the resulting Cr*_final = sqrt((1-alpha) * 2*pi * c_A / |c_E|)
                   (with c_E = -delta_0 / (kh)^2) is n-independent.

Courant-number stability limits Cr_max are determined via exact continuous Jury
minimization over kh in (0, pi] (<= 1e-8 tolerance) for AFLIP and FLIP-PIC separately
for each (basis, alpha).  The scan covers Cr in [1e-3, 2.2]
(AFLIP cannot exceed its stability limit; FLIP-PIC may differ).  Rows above the limit
are flagged unstable=True; the coarse grid is clipped to the stability limit.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pathlib

import mpmath as mp
import numpy as np

import bloch
import td1d

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
RUNS = PKG_ROOT / "runs"
DATA = PKG_ROOT / "data"

PPC, OFFSET = 2, 0.381
AMP = 1e-3
NS_MODAL = (16, 32, 64, 128) # for Bloch-only modal sweep across all 4 n
NS_SIM = (32, 64)              # simulation + modal; add n=16 for AFLIP n-independence demo
NS_SIM_INDEP = (16,)           # extra for AFLIP alpha=0.99 to show n-independence
ALPHAS = (1.0, 0.99, 0.999, 0.9999)
BASES = ("quad", "cubic")
CR_ABS_MAX = 2.2               # absolute upper bound for the scan
CR_MIN = 1e-3
N_CR_COARSE = 36               # coarse log grid over [CR_MIN, Cr_max]
N_REFINE = 10                   # golden-section refinements near each optimum

ORDER_PROBE_N = (32, 64, 128, 256)
ORDER_PROBE_CR = (1e-3, 2e-3, 4e-3, 0.02, 0.05, 0.1)
KH_STAB_GRID = np.unique(np.concatenate([
    np.linspace(0.05, math.pi, 96),
    np.array([math.pi / 2.0, 2.0 * math.pi / 3.0, math.pi]),
]))


def aflip_matrix(kappa, dt, alpha, basis):
    """3*PPC x 3*PPC Bloch step matrix for alpha-AFLIP (state order: v, C, eps)."""
    xs = (np.arange(PPC) + OFFSET) / PPC
    m = V0 = 1.0 / PPC
    sts = [bloch.stencil(x, basis) for x in xs]
    D = sts[0][4]
    nq = PPC
    rv = np.zeros(nq, complex)
    rc = np.zeros(nq, complex)
    re = np.zeros(nq, complex)
    mg = 0.0
    for q, (nodes, w, dw, d, _) in enumerate(sts):
        ph = np.exp(-1j * kappa * nodes)
        rv[q] = np.sum(m * w * ph)
        rc[q] = np.sum(m * w * d * ph)
        re[q] = -np.sum(V0 * dw * ph)
        mg += m * np.sum(w)
    cv = np.array([np.sum(w * np.exp(1j * kappa * nodes)) for nodes, w, dw, d, _ in sts])
    cc = np.array([np.sum(w * d * np.exp(1j * kappa * nodes)) / D for nodes, w, dw, d, _ in sts])
    ce = np.array([np.sum(dw * np.exp(1j * kappa * nodes)) for nodes, w, dw, d, _ in sts])
    Y = np.concatenate([rv, rc, np.zeros(nq)]) / mg
    A = Y + dt * np.concatenate([np.zeros(2 * nq), re]) / mg
    M = np.zeros((3 * nq, 3 * nq), complex)
    M[:nq] = alpha * (np.eye(3 * nq)[:nq] + np.outer(cv, A - Y)) + (1 - alpha) * np.outer(cv, A)
    M[nq:2 * nq] = np.outer(cc, A)
    M[2 * nq:] = np.eye(3 * nq)[2 * nq:] + dt * np.outer(ce, A)
    return M


def spectral_radius_and_loss(kappa, dt, alpha, basis):
    """Per-step acoustic-pair modal loss and spectral radius for AFLIP."""
    M = aflip_matrix(kappa, dt, alpha, basis)
    lam = np.linalg.eigvals(M)
    radius = float(np.max(np.abs(lam)))
    complex_eigs = lam[np.abs(lam.imag) > 1e-9]
    if len(complex_eigs) < 2:
        return 0.0, radius, radius > 1.0 + 1e-7
    pair = complex_eigs[np.argsort(-np.abs(complex_eigs))][:2]
    loss = float(1.0 - np.min(np.abs(pair)) ** 2)
    return loss, radius, radius > 1.0 + 1e-7


def flip_spectral_radius(kappa, dt, alpha, basis):
    """Spectral radius of the FLIP-PIC Bloch matrix (control)."""
    pair, all_lam = bloch.acoustic_pair(kappa, dt, ppc=PPC, offset=OFFSET,
                                        basis=basis, scheme="flip", alpha=alpha)
    return float(np.max(np.abs(all_lam)))


def max_spectral_radius(cr, alpha, basis, kind):
    """Maximum spectral radius over all wavenumbers kh in (0, pi], plus critical kh."""
    best_r = 0.0
    best_kh = 0.0
    for kh in KH_STAB_GRID:
        if kind == "aflip":
            _, r, _ = spectral_radius_and_loss(float(kh), cr, alpha, basis)
        else:
            r = flip_spectral_radius(float(kh), cr, alpha, basis)
        if r > best_r:
            best_r = r
            best_kh = float(kh)
    return best_r, best_kh


def _sqg(kh, basis):
    xs = (np.arange(PPC) + OFFSET) / PPC
    mp = 1.0 / PPC
    S = Q = Gam = 0.0
    for x0 in xs:
        nodes, w, dw, d, D = bloch.stencil(float(x0), basis)
        ph = np.exp(-1j * kh * nodes)
        S += mp * float(abs(np.sum(w * ph)) ** 2)
        Q += mp * float(abs(np.sum(w * d * ph)) ** 2) / D
        Gam += mp * float(abs(np.sum(dw * ph)) ** 2)
    return float(S), float(Q), float(Gam)


def _cr_max_at_kh(kh, alpha, basis, kind):
    """Exact Jury linear stability ceiling Cr(kh) at fixed wavenumber kh."""
    S, Q, Gam = _sqg(kh, basis)
    if kind == "flip":
        ge = alpha + (1.0 - alpha) * S
        return math.sqrt(2.0 * (1.0 + ge) / (Gam * (1.0 + alpha * (1.0 - S))))
    lo, hi = 0.05, CR_ABS_MAX
    D3 = alpha * Q
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        u = mid * mid * Gam
        T = 1.0 + alpha + (1.0 - alpha) * S + Q - u
        p2 = alpha * Q + alpha + (1.0 - alpha) * S + Q - u * alpha * (1.0 - S)
        p1 = 1.0 - T + p2 - D3
        pm1 = 1.0 + T + p2 + D3
        sc_minus = 1.0 - p2 + T * D3 - D3 * D3
        sc_plus = 1.0 + p2 - T * D3 - D3 * D3
        if (abs(D3) < 1.0) and (p1 > 0.0) and (pm1 > 0.0) and (sc_minus > 0.0) and (sc_plus > 0.0):
            lo = mid
        else:
            hi = mid
    return lo


def cr_max_bisect(alpha, basis, kind, cr_lo=0.1, cr_hi=CR_ABS_MAX, tol=1e-8):
    """Exact continuous Jury stability limit min_{kh in (0, pi]} Cr_max(kh) to <= 1e-8."""
    ks = np.linspace(0.05, math.pi, 320)
    vals = [_cr_max_at_kh(float(k), alpha, basis, kind) for k in ks]
    idx = int(np.argmin(vals))
    k_lo = float(ks[max(0, idx - 2)])
    k_hi = float(ks[min(len(ks) - 1, idx + 2)])
    kh_crit = golden_refine(lambda k: _cr_max_at_kh(float(k), alpha, basis, kind), k_lo, k_hi, n_iter=36)
    cr_cont = min(min(vals), _cr_max_at_kh(float(kh_crit), alpha, basis, kind))
    cr_lim = min(CR_ABS_MAX, max(cr_lo, cr_cont - tol))
    return float(cr_lim), bool(cr_lim < CR_ABS_MAX), float(kh_crit)


def ablip_step(state, mass, n, dt, basis, alpha):
    """One USL step of alpha-AFLIP (affine momentum kept, velocity blended, C rebuilt)."""
    x, v, C, F = state
    idx, w, dw, d, D = td1d.stencil(x, n, basis)
    flat = idx.ravel()
    mg = np.bincount(flat, (mass[:, None] * w).ravel(), minlength=n)
    mom = mass[:, None] * w * (v[:, None] + C[:, None] * d)
    y = np.bincount(flat, mom.ravel(), minlength=n) / mg
    force = -np.bincount(flat, (mass[:, None] * (F - 1.0)[:, None] * F[:, None] * dw).ravel(),
                         minlength=n)
    a = y + dt * force / mg
    gathered = np.sum(w * a[idx], axis=1)
    v_new = alpha * (v + gathered - np.sum(w * y[idx], axis=1)) + (1 - alpha) * gathered
    C_new = np.sum(w * a[idx] * d, axis=1) / D
    F_new = (1.0 + dt * np.sum(dw * a[idx], axis=1)) * F
    return (x, v_new, C_new, F_new)


def aflip_one_period(n, cr, alpha, basis):
    """One period of AFLIP; returns signed final-energy change and blown flag."""
    steps = max(1, int(round(n / cr)))
    X = (np.arange(PPC * n) + OFFSET) / (PPC * n)
    mass = np.full(len(X), 1.0 / len(X))
    dt = 1.0 / steps
    _, v, C, _ = td1d.reference(X, 0.0, AMP, 2 * math.pi)
    F = td1d.reference(X, 0.5 * dt, AMP, 2 * math.pi)[3]
    state = (X.copy(), v, C, F)
    E0 = td1d.kinetic(v, mass) + 0.5 * float(np.dot(mass, (F - 1.0) ** 2))
    blown = False
    for _ in range(steps):
        if td1d.kinetic(state[1], mass) > 10.0 * E0:
            blown = True
            break
        state = ablip_step(state, mass, n, dt, basis, alpha)
    K = td1d.kinetic(state[1], mass)
    U = 0.5 * float(np.dot(mass, (state[3] - 1.0) ** 2))
    return dict(cr=n / steps, steps=steps,
                final_rel=(K + U - E0) / E0,
                abs_final_rel=abs(K + U - E0) / E0,
                blown=blown)


def flip_one_period(n, cr, alpha, basis):
    """One period of FLIP-PIC control."""
    steps = max(1, int(round(n / cr)))
    X = (np.arange(PPC * n) + OFFSET) / (PPC * n)
    mass = np.full(len(X), 1.0 / len(X))
    dt = 1.0 / steps
    _, v, _, _ = td1d.reference(X, 0.0, AMP, 2 * math.pi)
    F = td1d.reference(X, 0.5 * dt, AMP, 2 * math.pi)[3]
    state = (X.copy(), v, np.zeros_like(v), F)
    E0 = td1d.kinetic(v, mass) + 0.5 * float(np.dot(mass, (F - 1.0) ** 2))
    blown = False
    for _ in range(steps):
        if td1d.kinetic(state[1], mass) > 10.0 * E0:
            blown = True
            break
        state, _ = td1d.step(state, mass, mass, n, dt, 1.0, "flip", alpha, basis, False)
    K = td1d.kinetic(state[1], mass)
    U = 0.5 * float(np.dot(mass, (state[3] - 1.0) ** 2))
    return dict(cr=n / steps, steps=steps,
                final_rel=(K + U - E0) / E0,
                abs_final_rel=abs(K + U - E0) / E0,
                blown=blown)


def modal_period_loss(kappa, cr, alpha, basis, kind):
    """1 - |lambda|^{2N} from the Bloch matrix using continuous N = 2*pi / (cr * kh)."""
    steps = 2.0 * math.pi / (cr * kappa)
    if kind == "aflip":
        loss_step, _, _ = spectral_radius_and_loss(kappa, cr, alpha, basis)
        lam_sq = 1.0 - loss_step
    else:
        try:
            pair, _ = bloch.acoustic_pair(kappa, cr, ppc=PPC, offset=OFFSET,
                                           basis=basis, scheme="flip", alpha=alpha)
            lam_sq = float(np.max(np.abs(pair)) ** 2)
        except RuntimeError:
            return None
    if lam_sq <= 0:
        return float("nan")
    return float(1.0 - lam_sq ** steps)


def golden_refine(func, cr_lo, cr_hi, n_iter=12):
    """Golden-section search for minimum of func on [cr_lo, cr_hi]."""
    phi = (math.sqrt(5) - 1) / 2
    a, b = cr_lo, cr_hi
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


def order_probe():
    """Leading powers of Cr and kh for AFLIP (alpha=0,1) from the Bloch matrix."""
    rows = []
    for basis in BASES:
        for n in ORDER_PROBE_N:
            kh = 2 * math.pi / n
            kappa = kh
            for alpha in (1.0, 0.99, 0.999):
                for cr in ORDER_PROBE_CR:
                    loss_step, radius, _ = spectral_radius_and_loss(kappa, cr, alpha, basis)
                    try:
                        ms = bloch.mode_summary(kh, cr, ppc=PPC, offset=OFFSET, basis=basis,
                                                scheme="flip", alpha=alpha)
                        flip_det = ms["loss_det"]
                    except RuntimeError:
                        flip_det = None
                    rows.append(dict(basis=basis, n=n, kh=kh, Cr=cr, alpha=alpha,
                                     aflip_loss_step=loss_step, aflip_radius=radius,
                                     flip_loss_det=flip_det))
    return rows


def fit_orders(probe_rows):
    """Fit per-step loss = (1-alpha)*d_A*(kh)^4 + c_A*Cr^2*(kh)^6 per basis.

    Filters out IEEE-754 float64 underflow rows (loss <= 1e-12) so ultra-small
    (Cr, kh) roundoff noise cannot bias c_A or the 64x resolution scaling ratio.
    Cross-checks c_A and d_A against constants_offset/r2 exact c_4 at o=0.381.
    """
    c4_ref = {}
    co_path = RUNS / "constants_offset" / "r2" / "summary.json"
    if not co_path.is_file():
        co_path = DATA / "constants_offset" / "r2" / "summary.json"
    if co_path.is_file():
        co = json.loads(co_path.read_text())
        for sp_row in co.get("special_offsets", []):
            if sp_row.get("o") == "381/1000" and "ppc=2" in sp_row.get("label", "") and "APIC" in sp_row.get("label", ""):
                b = "quad" if sp_row["label"].startswith("quad") else "cubic"
                from fractions import Fraction
                c4_ref[b] = float(Fraction(sp_row["coeffs"][2]))
    fits = {}
    for basis in BASES:
        alpha1 = [(r["kh"], r["Cr"], r["aflip_loss_step"])
                  for r in probe_rows if r["basis"] == basis and r["alpha"] == 1.0
                  and r["aflip_loss_step"] > 1e-12]
        # c_A: fit loss/(Cr^2 * kh^6) -> constant (cleanly above machine epsilon)
        cA_vals = [l / (cr ** 2 * kh ** 6) for kh, cr, l in alpha1]
        c_A = sum(cA_vals) / len(cA_vals)
        # d_A: (1-alpha) channel at kh^4 from alpha=0.99 rows above roundoff
        blend99 = [(r["kh"], r["Cr"], r["aflip_loss_step"])
                   for r in probe_rows if r["basis"] == basis and r["alpha"] == 0.99
                   and r["aflip_loss_step"] > 1e-12]
        da_vals = [(l - c_A * cr ** 2 * kh ** 6) / (0.01 * kh ** 4)
                   for kh, cr, l in blend99 if kh < 0.5 and cr < 0.05]
        d_A = sum(da_vals) / len(da_vals) if da_vals else float("nan")
        # Cr^2 kh^6 order verification: doubling resolution halves kh -> factor 1/64
        kh_ratio_check = {}
        for kh, cr, l in alpha1:
            kh2 = kh / 2
            match = [(kh3, cr3, l3) for kh3, cr3, l3 in alpha1
                     if abs(kh3 - kh2) < 1e-9 and abs(cr3 - cr) < 1e-9]
            if match:
                kh_ratio_check[(kh, cr)] = l / match[0][2]
        c4_ex = c4_ref.get(basis)
        fits[basis] = dict(
            c_A=c_A, d_A=d_A, c_A_sd=float(np.std(cA_vals)),
            c4_exact_o0381=c4_ex,
            c_A_vs_c4_rel=(abs(c_A - c4_ex) / c4_ex if c4_ex else None),
            d_A_vs_c4_rel=(abs(d_A - c4_ex) / c4_ex if c4_ex else None),
            expected_res_ratio_64=(float("nan") if not kh_ratio_check
                                   else float(np.mean(list(kh_ratio_check.values())))),
            n_alpha1_rows=len(alpha1))
    return fits


def compute_c_E(scan_rows_by_config):
    """Measure the endpoint phase coefficient c_E from alpha=1 final-energy vs Cr(kh)^3."""
    cE_by_basis = {}
    for basis in BASES:
        vals = []
        for (b, a, n), rows in scan_rows_by_config.items():
            if b != basis or abs(a - 1.0) > 1e-9 or n < 32:
                continue
            kh = 2 * math.pi / n
            for r in rows:
                if not r.get("blown", False) and not r.get("unstable", False) \
                        and 0.02 < r.get("cr", 0) < 0.25:
                    vals.append(r["final_rel"] / (r["cr"] * kh ** 3))
        vals.sort()
        cE_by_basis[basis] = vals[len(vals) // 2] if vals else float("nan")
    return cE_by_basis


def _sqg_mp(k, basis, offset=OFFSET, ppc=PPC):
    """Exact high-precision Bloch kernels S, Q, Gamma from truncated-power B-splines."""
    off = mp.mpf(str(offset))
    S = Q = Gam = mp.mpf(0)
    for q in range(ppc):
        x = (mp.mpf(q) + off) / ppc
        if basis == "quad":
            base_idx = int(mp.floor(x + mp.mpf("0.5")))
            nodes = [base_idx - 1, base_idx, base_idx + 1]
            D = mp.mpf(1) / 4
            w, dw = [], []
            for nd in nodes:
                u = x - nd
                au = abs(u)
                if au < mp.mpf("0.5"):
                    w.append(mp.mpf("0.75") - u * u)
                    dw.append(-2 * u)
                elif au < mp.mpf("1.5"):
                    s = mp.mpf("1.5") - au
                    w.append(mp.mpf("0.5") * s * s)
                    dw.append(-s * (1 if u >= 0 else -1))
                else:
                    w.append(mp.mpf(0))
                    dw.append(mp.mpf(0))
        elif basis == "cubic":
            base_idx = int(mp.floor(x))
            nodes = [base_idx - 1, base_idx, base_idx + 1, base_idx + 2]
            D = mp.mpf(1) / 3
            w, dw = [], []
            for nd in nodes:
                u = x - nd
                au = abs(u)
                if au < 1:
                    w.append(mp.mpf(2) / 3 - au * au + au ** 3 / 2)
                    dw.append((-2 * au + mp.mpf("1.5") * au * au) * (1 if u >= 0 else -1))
                elif au < 2:
                    s = 2 - au
                    w.append(s ** 3 / 6)
                    dw.append(-mp.mpf("0.5") * s * s * (1 if u >= 0 else -1))
                else:
                    w.append(mp.mpf(0))
                    dw.append(mp.mpf(0))
        else:
            raise ValueError(f"Unsupported basis: {basis}")
        sw = sum(w[j] * mp.exp(-1j * k * nodes[j]) for j in range(len(nodes)))
        sd = sum(w[j] * (nodes[j] - x) * mp.exp(-1j * k * nodes[j]) for j in range(len(nodes)))
        sg = sum(dw[j] * mp.exp(-1j * k * nodes[j]) for j in range(len(nodes)))
        S += abs(sw) ** 2 / ppc
        Q += abs(sd) ** 2 / (ppc * D)
        Gam += abs(sg) ** 2 / ppc
    return mp.re(S), mp.re(Q), mp.re(Gam)


def _modal_loss_mp(k, cr, alpha, S, Q, Gam):
    """High-precision one-period AFLIP Bloch modal loss via quotient real root."""
    gA = S + Q
    X = cr * cr * Gam

    def p(z):
        return (z - alpha * Q) * ((z - 1) ** 2 + X * z) + (1 - gA) * z * ((1 - alpha) * (z - 1) - alpha * X)

    def dp(z):
        return ((z - 1) ** 2 + X * z) + (z - alpha * Q) * (2 * (z - 1) + X) + (1 - gA) * ((1 - alpha) * (2 * z - 1) - alpha * X)

    z0 = alpha * Q
    for _ in range(16):
        fv = p(z0)
        if abs(fv) < mp.mpf("1e-50"):
            break
        z0 -= fv / dp(z0)
    lam_sq = alpha * Q / z0
    N = 2 * mp.pi / (cr * k)
    return -mp.expm1(N * mp.log(lam_sq))


def high_precision_modal_optima(stab, dps=55):
    """Compute exact stationary modal optima Cr*_mod using 55-digit mpmath arithmetic."""
    prev_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        optima = []
        eps = mp.mpf("1e-18")
        for basis in BASES:
            for alpha in ALPHAS:
                if alpha >= 1.0:
                    continue
                alp_mp = mp.mpf(str(alpha))
                cr_max_local = min(stab[(basis, alpha, "aflip")]["cr_max"], CR_ABS_MAX)
                cr_cap = mp.mpf(str(cr_max_local))
                for n in NS_MODAL:
                    kh_f = 2 * math.pi / n
                    k_mp = 2 * mp.pi / n
                    S, Q, Gam = _sqg_mp(k_mp, basis)
                    law_mp = mp.sqrt((1 - alp_mp) / alp_mp) / k_mp
                    law_f = float(law_mp)

                    def dL(cr, k=k_mp, a=alp_mp, s=S, q=Q, g=Gam):
                        return (_modal_loss_mp(k, cr + eps, a, s, q, g) -
                                _modal_loss_mp(k, cr - eps, a, s, q, g)) / (2 * eps)

                    c_lo = max(mp.mpf(str(CR_MIN)), law_mp * mp.mpf("0.90"))
                    c_hi = min(cr_cap * mp.mpf("0.999"), law_mp * mp.mpf("1.10"))
                    cr_opt_mp = None
                    ml_opt_mp = None
                    truncated = False
                    if c_lo < c_hi and dL(c_lo) < 0 and dL(c_hi) > 0:
                        cr_opt_mp = mp.findroot(dL, (c_lo, c_hi), solver="anderson", tol=mp.mpf("1e-28"))
                        ml_opt_mp = _modal_loss_mp(k_mp, cr_opt_mp, alp_mp, S, Q, Gam)
                    else:
                        # Interior stationary point exceeds Cr_max (or truncated boundary)
                        truncated = True
                        cr_opt_mp = cr_cap
                        ml_opt_mp = _modal_loss_mp(k_mp, cr_opt_mp, alp_mp, S, Q, Gam)

                    if float(cr_opt_mp) >= cr_max_local * 0.999:
                        truncated = True
                    rel_err = float(abs(cr_opt_mp - law_mp) / law_mp) if not truncated else None
                    optima.append(dict(
                        basis=basis, alpha=alpha, n=n, kh=kh_f, cr_max=cr_max_local,
                        cr_star_modal=float(cr_opt_mp),
                        modal_loss_at_opt=float(ml_opt_mp),
                        analytic_law_modal=law_f,
                        law_capped=min(law_f, cr_max_local),
                        truncated_at_cr_max=truncated,
                        rel_err_vs_law=rel_err,
                        precision_dps=dps,
                        method="mpmath_55dps_quotient_stationary",
                    ))
        return optima
    finally:
        mp.mp.dps = prev_dps


def main(out):
    # 0. Order probe (Bloch only, cheap)
    probe = order_probe()
    fits = fit_orders(probe)

    # 1. Stability limits per (basis, alpha, kind) over all kh in (0, pi]
    stab = {}
    print("Computing full-spectrum stability limits...", flush=True)
    for basis in BASES:
        for alpha in ALPHAS:
            for kind in ("aflip", "flip"):
                try:
                    cr_lim, hit, kh_crit = cr_max_bisect(alpha, basis, kind)
                except Exception:
                    cr_lim, hit, kh_crit = CR_ABS_MAX, False, float("nan")
                stab[(basis, alpha, kind)] = dict(cr_max=cr_lim, truncated=hit, critical_kh=kh_crit)
                print(f"  stab {kind:5s} {basis:5s} a={alpha:.4g} Cr_max={cr_lim:.3f} (at kh={kh_crit:.3f})", flush=True)

    # 2. Full scan: coarse grid + refinement
    scan_rows_by_config = {}
    table_aflip = []
    table_flip = []
    ns_to_sim = {
        "aflip": {alpha: sorted(set(list(NS_SIM) + (list(NS_SIM_INDEP) if abs(alpha - 0.99) < 1e-9 else [])))
                  for alpha in ALPHAS},
        "flip": {alpha: list(NS_SIM) for alpha in ALPHAS},
    }

    for basis in BASES:
        for alpha in ALPHAS:
            for kind in ("aflip", "flip"):
                ns_kind = ns_to_sim[kind][alpha]
                for n in ns_kind:
                    kh = 2 * math.pi / n
                    cr_max_local = min(stab[(basis, alpha, kind)]["cr_max"], CR_ABS_MAX)
                    cr_grid = np.geomspace(CR_MIN, max(cr_max_local * 0.99, CR_MIN * 1.5), N_CR_COARSE)
                    rows = []
                    for cr in cr_grid:
                        ml = modal_period_loss(kh, cr, alpha, basis, kind)
                        if kind == "aflip":
                            r = aflip_one_period(n, cr, alpha, basis)
                        else:
                            r = flip_one_period(n, cr, alpha, basis)
                        unstable = bool(r["cr"] > cr_max_local)
                        rows.append({**r, "modal_loss": ml, "modal_cr": float(cr),
                                     "basis": basis, "alpha": alpha,
                                     "n": n, "kind": kind, "unstable": unstable,
                                     "kh": kh})
                    good_modal = [r for r in rows if r["modal_loss"] is not None and not r["blown"] and not r["unstable"]]
                    good_final = [r for r in rows if not r["blown"] and not r["unstable"]]
                    # refine near modal optimum (continuous N)
                    cr_opt_modal = None
                    ml_opt_modal = None
                    if good_modal:
                        bm = min(good_modal, key=lambda r: r["modal_loss"])
                        def _modal_obj(cr, basis=basis, alpha=alpha, kh=kh, kind=kind):
                            ml = modal_period_loss(kh, cr, alpha, basis, kind)
                            return ml if ml is not None else 1e10
                        cr_ref_lo = max(CR_MIN, bm["modal_cr"] * 0.70)
                        cr_ref_hi = min(cr_max_local * 0.995, bm["modal_cr"] * 1.40)
                        cr_opt_modal = golden_refine(_modal_obj, cr_ref_lo, cr_ref_hi, 18)
                        ml_opt_modal = modal_period_loss(kh, cr_opt_modal, alpha, basis, kind)
                    # refine near final optimum: golden over [0.70*bf, 1.40*bf] for alpha < 1
                    if good_final and alpha < 1.0:
                        bf = min(good_final, key=lambda r: r["abs_final_rel"])
                        def _final_obj(cr, n=n, alpha=alpha, basis=basis, kind=kind):
                            if kind == "aflip":
                                r = aflip_one_period(n, cr, alpha, basis)
                            else:
                                r = flip_one_period(n, cr, alpha, basis)
                            return r["abs_final_rel"]
                        cr_ref_lo_f = max(CR_MIN, bf["cr"] * 0.70)
                        cr_ref_hi_f = min(cr_max_local * 0.995, bf["cr"] * 1.40)
                        cr_opt_final = golden_refine(_final_obj, cr_ref_lo_f, cr_ref_hi_f, 14)
                        r_opt_f = (aflip_one_period(n, cr_opt_final, alpha, basis)
                                   if kind == "aflip" else flip_one_period(n, cr_opt_final, alpha, basis))
                        ml_opt_f = modal_period_loss(kh, cr_opt_final, alpha, basis, kind)
                        rows.append({**r_opt_f, "modal_loss": ml_opt_f, "modal_cr": float(cr_opt_final),
                                     "basis": basis, "alpha": alpha,
                                     "n": n, "kind": kind, "unstable": bool(r_opt_f["cr"] > cr_max_local),
                                     "kh": kh})
                        if r_opt_f["steps"] <= 1500:
                            s_lo = max(math.ceil(n / (cr_max_local * 0.995)), r_opt_f["steps"] - 8)
                            s_hi = min(round(n / CR_MIN), r_opt_f["steps"] + 8)
                            for st_k in range(s_lo, s_hi + 1):
                                cr_k = n / st_k
                                if cr_k > cr_max_local:
                                    continue
                                rk = (aflip_one_period(n, cr_k, alpha, basis)
                                      if kind == "aflip" else flip_one_period(n, cr_k, alpha, basis))
                                mlk = modal_period_loss(kh, cr_k, alpha, basis, kind)
                                rows.append({**rk, "modal_loss": mlk, "modal_cr": float(cr_k),
                                             "basis": basis, "alpha": alpha,
                                             "n": n, "kind": kind, "unstable": bool(rk["cr"] > cr_max_local),
                                             "kh": kh})
                    scan_rows_by_config[(basis, alpha, n, kind)] = rows
                    good_final2 = [r for r in rows if not r["blown"] and not r["unstable"]]
                    best_final = min(good_final2, key=lambda r: r["abs_final_rel"]) if good_final2 else None
                    best_modal = (dict(cr=float(cr_opt_modal), modal_loss=float(ml_opt_modal),
                                       truncated=bool(cr_opt_modal >= cr_max_local * 0.97))
                                  if cr_opt_modal is not None else None)
                    law_modal = math.sqrt((1.0 - alpha) / alpha) / kh if (kind == "aflip" and alpha < 1.0) else None
                    summary_row = dict(
                        basis=basis, alpha=alpha, n=n, kind=kind, kh=kh,
                        cr_max=cr_max_local,
                        modal_truncated=bool(best_modal and best_modal["cr"] >= cr_max_local * 0.97),
                        final_truncated=bool(best_final and best_final["cr"] >= cr_max_local * 0.97),
                        best_modal=best_modal, best_final=best_final,
                        analytic_law_modal=law_modal,
                        analytic_law_modal_rel_err=(
                            abs(best_modal["cr"] - law_modal) / law_modal
                            if law_modal and best_modal else None),
                        stab=stab[(basis, alpha, kind)])
                    if kind == "aflip":
                        table_aflip.append(summary_row)
                    else:
                        table_flip.append(summary_row)
                    if best_modal:
                        law_str = f"{law_modal:.4f}" if law_modal else "None"
                        cr_final_str = f"{best_final['cr']:.4f}" if best_final else "None"
                        print(f"{kind:5s} {basis:5s} a={alpha:<6g} n={n:3d} "
                              f"modal Cr*={best_modal['cr']:.4f} law={law_str} "
                              f"final Cr*={cr_final_str} (Cr_max={cr_max_local:.3f})",
                              flush=True)

    # 3. modal-only Bloch sweep + 55-digit mpmath stationary optima for all NS_MODAL = (16, 32, 64, 128)
    modal_bloch = []
    for basis in BASES:
        for alpha in ALPHAS:
            for n in NS_MODAL:
                kh = 2 * math.pi / n
                cr_max_local = min(stab[(basis, alpha, "aflip")]["cr_max"], CR_ABS_MAX)
                cr_grid = np.geomspace(CR_MIN, max(cr_max_local * 0.995, CR_MIN * 1.5), N_CR_COARSE)
                for cr in cr_grid:
                    ml = modal_period_loss(kh, cr, alpha, basis, "aflip")
                    modal_bloch.append(dict(basis=basis, alpha=alpha, n=n, kh=kh, cr=float(cr),
                                            modal_loss=ml))
    modal_bloch_optima = high_precision_modal_optima(stab, dps=55)

    # 4. c_E measurement from signed final-energy of alpha=1 runs
    c_E = compute_c_E({(b, a, n): rows for (b, a, n, knd), rows in scan_rows_by_config.items() if knd == "aflip"})

    # Exact analytical c_4(o=0.381) and n=128 phase-lag offset c_E from quotient symbols
    o_val = 0.381
    c4_exact_o381 = dict(
        quad=(3.0 + o_val ** 2 - 5.0 * o_val ** 4 + 6.0 * o_val ** 5 - 2.0 * o_val ** 6) / 128.0,
        cubic=(55.0 - 18.0 * (o_val ** 2) * ((1.0 - o_val) ** 2)) / 1152.0,
    )
    k_128 = 2.0 * math.pi / 128.0
    c_E_analytic_n128 = {}
    for _b in BASES:
        _S, _Q, _G = _sqg(k_128, _b)
        _ch0 = math.sqrt(_G * _S / (1.0 - _Q)) / k_128
        c_E_analytic_n128[_b] = -2.0 * math.pi * (1.0 - _ch0) / (k_128 ** 2)

    # predicted Cr*_final = sqrt((1-alpha) * 2*pi * c_A / |c_E|)
    for row in table_aflip:
        b, a = row["basis"], row["alpha"]
        if a < 1.0 and not math.isnan(c_E.get(b, float("nan"))) and abs(c_E.get(b, 0)) > 1e-10:
            with_sign = c_E[b]
            if with_sign < 0:
                pred = math.sqrt((1 - a) * 2.0 * math.pi * fits[b]["c_A"] / abs(with_sign))
            else:
                pred = None
            row["analytic_law_final_source"] = "fitted_cA_median_cE"
            row["analytic_law_final"] = pred
            row["analytic_law_final_rel_err"] = (
                abs(row["best_final"]["cr"] - pred) / pred
                if pred and row["best_final"] else None)
            pred_exact = math.sqrt((1 - a) * 2.0 * math.pi * c4_exact_o381[b] / abs(c_E_analytic_n128[b]))
            row["analytic_law_final_exact"] = pred_exact
            row["analytic_law_final_exact_rel_err"] = (
                abs(row["best_final"]["cr"] - pred_exact) / pred_exact
                if row["best_final"] else None)
        else:
            row["analytic_law_final_source"] = None
            row["analytic_law_final"] = None
            row["analytic_law_final_rel_err"] = None
            row["analytic_law_final_exact"] = None
            row["analytic_law_final_exact_rel_err"] = None

    # Serialise scan_rows_by_config with string keys
    scan_dict = {f"{b}_{a}_{n}_{knd}": v for (b, a, n, knd), v in scan_rows_by_config.items()}
    summary = dict(
        termination="completed",
        order_probe=probe,
        fits=fits,
        stability=[(f"{b}_{a}_{kind}", v) for (b, a, kind), v in stab.items()],
        c_E=c_E,
        c4_exact_o381=c4_exact_o381,
        c_E_analytic_n128=c_E_analytic_n128,
        table_aflip=table_aflip,
        table_flip=table_flip,
        modal_optima_method="mpmath_55dps_quotient_stationary",
        modal_bloch_optima=modal_bloch_optima,
        modal_bloch_sweep=modal_bloch,
        scan_rows=scan_dict)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "config.json").write_text(json.dumps(dict(
        ppc=PPC, offset=OFFSET, amp=AMP,
        ns_modal=NS_MODAL, ns_sim=NS_SIM, ns_sim_indep=NS_SIM_INDEP,
        alphas=ALPHAS, bases=BASES,
        cr_abs_max=CR_ABS_MAX, cr_min=CR_MIN,
        modal_optima_precision_dps=55,
        scheme_aflip="AFLIP: affine P2G kept, velocity blend, C rebuilt from grid",
        scheme_flip="FLIP-PIC control: C=0 throughout"), indent=1))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    dest = RUNS / "aflip_scan" / args.run_id
    dest.mkdir(parents=True, exist_ok=False)
    main(dest)
