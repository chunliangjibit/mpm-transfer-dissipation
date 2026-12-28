"""Spectral dissipation, dispersion, stability and scheme-selection phase map on (kh, Cr).

Uses bloch.py, aflip_spectral.py, and summary datasets from {constants_offset/r2, aflip_scan/r2, rod_closure/r2}.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

from fractions import Fraction
import json
import math
import pathlib
import time

import numpy as np

import aflip_spectral
import bloch
import rod_residuals_closure as rrc

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
RUNS = PKG_ROOT / "runs"
DATA = PKG_ROOT / "data"

PPC = 2
OFFSET = 0.381
N_KH = 50
N_CR = 60
KH_MIN, KH_MAX = 0.02, 1.5
CR_MIN, CR_MAX = 0.005, 1.8

BASES = ("quad", "cubic")
SCHEMES = (
    ("pic", dict(kind="pic", alpha=0.0, label="PIC")),
    ("apic", dict(kind="apic", alpha=1.0, label="APIC")),
    ("flip99", dict(kind="flip", alpha=0.99, label="FLIP-0.99")),
    ("flip999", dict(kind="flip", alpha=0.999, label="FLIP-0.999")),
    ("aflip99", dict(kind="aflip", alpha=0.99, label="AFLIP-0.99")),
    ("aflip999", dict(kind="aflip", alpha=0.999, label="AFLIP-0.999")),
)
SCHEME_NAMES = [s[0] for s in SCHEMES]

KH_STAB_GRID = np.unique(np.concatenate([
    np.linspace(0.05, math.pi, 192),
    np.array([math.pi / 2.0, 2.0 * math.pi / 3.0, math.pi]),
]))


def spectral_radius_point(kh, cr, basis, kind, alpha):
    if kind == "aflip":
        M = aflip_spectral.aflip_matrix(kh, cr, alpha, basis)
    else:
        M, _ = bloch.step_matrix(kh, cr, ppc=PPC, offset=OFFSET, basis=basis, scheme=kind, alpha=alpha)
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def find_cr_max(basis, kind, alpha, cr_lo=0.2, cr_hi=2.5, tol=1e-8):
    """Exact continuous Jury linear stability limit over kh in (0, pi]."""
    k_eff = "flip" if kind == "pic" else ("aflip" if kind == "apic" else kind)
    a_eff = 0.0 if kind in ("pic", "apic") else alpha
    return aflip_spectral.cr_max_bisect(a_eff, basis, k_eff, cr_lo=cr_lo, cr_hi=cr_hi, tol=tol)


def eval_point(kh, cr, basis, kind, alpha):
    """Return (loss_mod, phase_err, local_radius, oscillatory) at (kh, cr)."""
    N = 2.0 * math.pi / (cr * kh)
    if kind == "aflip":
        M = aflip_spectral.aflip_matrix(kh, cr, alpha, basis)
        lam = np.linalg.eigvals(M)
        radius = float(np.max(np.abs(lam)))
        ce = lam[np.abs(lam.imag) > 1e-9]
        if len(ce) >= 2:
            # Take conjugate pair (right-going has negative imag part)
            pair = ce[np.argsort(-np.abs(ce))][:2]
            lam_r = pair[np.argmin(pair.imag)]
            lam_sq = float(abs(lam_r) ** 2)
            ch = float(-np.angle(lam_r) / (kh * cr))
            osc = True
        else:
            keep = lam[(np.abs(lam) > 1e-10) & (np.abs(lam - 1.0) > 1e-10)]
            if len(keep) >= 2:
                idx_mem = int(np.argmin(np.abs(keep - alpha)))
                keep = np.delete(keep, idx_mem)
            lam_sq = float(np.max(np.abs(keep)) ** 2) if len(keep) else 0.0
            ch = 0.0
            osc = False
    else:
        M, _ = bloch.step_matrix(kh, cr, ppc=PPC, offset=OFFSET, basis=basis, scheme=kind, alpha=alpha)
        lam = np.linalg.eigvals(M)
        radius = float(np.max(np.abs(lam)))
        pair, _ = bloch.acoustic_pair(kh, cr, ppc=PPC, offset=OFFSET, basis=basis, scheme=kind, alpha=alpha)
        osc = bool(np.max(np.abs(pair.imag)) > 1e-12)
        if osc:
            lam_r = pair[np.argmin(pair.imag)]
            lam_sq = float(abs(lam_r) ** 2)
            ch = float(-np.angle(lam_r) / (kh * cr))
        else:
            lam_sq = float(np.max(np.abs(pair)) ** 2)
            ch = 0.0

    if lam_sq <= 0.0:
        loss_mod = 1.0
    elif lam_sq >= 1.0:
        loss_mod = float(1.0 - math.exp(N * math.log(lam_sq))) if N * math.log(lam_sq) < 50.0 else float("-inf")
    else:
        # Compute 1 - lam_sq**N accurately even when lam_sq is very close to 1
        loss_mod = float(-math.expm1(N * math.log(lam_sq)))
    phase_err = abs(1.0 - ch)
    return loss_mod, phase_err, radius, osc


def extract_c_P(basis):
    """Exact PIC 2nd-order coefficient c_P from constants_offset/r2 (or 1/4, 1/3)."""
    co_path = RUNS / "constants_offset" / "r2" / "summary.json"
    if not co_path.is_file():
        co_path = DATA / "constants_offset" / "r2" / "summary.json"
    if co_path.is_file():
        co = json.loads(co_path.read_text())
        for sp_row in co.get("special_offsets", []):
            lbl = sp_row.get("label", "")
            if sp_row.get("o") == "381/1000" and "ppc=2" in lbl and lbl.endswith("PIC") and lbl.startswith(basis):
                return float(Fraction(sp_row["coeffs"][1]))
    return 0.25 if basis == "quad" else 1.0 / 3.0


def main(out):
    t0 = time.perf_counter()
    kh_grid = np.geomspace(KH_MIN, KH_MAX, N_KH)
    cr_grid = np.geomspace(CR_MIN, CR_MAX, N_CR)

    # Read aflip_scan parameters for analytic final/modal optimum curves
    af_path = RUNS / "aflip_scan" / "r2" / "summary.json"
    if not af_path.is_file():
        af_path = DATA / "aflip_scan" / "r2" / "summary.json"
    af_r2 = json.loads(af_path.read_text())

    n_b, n_s = len(BASES), len(SCHEMES)
    loss_mod = np.full((n_b, n_s, N_KH, N_CR), np.nan, dtype=np.float64)
    phase_err = np.full((n_b, n_s, N_KH, N_CR), np.nan, dtype=np.float64)
    local_rad = np.full((n_b, n_s, N_KH, N_CR), np.nan, dtype=np.float64)
    osc_mask = np.zeros((n_b, n_s, N_KH, N_CR), dtype=bool)
    full_stab_mask = np.zeros((n_b, n_s, N_KH, N_CR), dtype=bool)
    feasible_1e3 = np.zeros((n_b, n_s, N_KH, N_CR), dtype=bool)
    feasible_1e4 = np.zeros((n_b, n_s, N_KH, N_CR), dtype=bool)
    winner_idx = np.full((n_b, N_KH, N_CR), -1, dtype=np.int32)
    winner_loss = np.full((n_b, N_KH, N_CR), np.nan, dtype=np.float64)
    winner_idx_raw = np.full((n_b, N_KH, N_CR), -1, dtype=np.int32)

    cr_max_table = {}
    analytic_curves = {}

    for ib, basis in enumerate(BASES):
        c_P = extract_c_P(basis)
        c_A = af_r2["fits"][basis]["c_A"]
        c_E = abs(af_r2["c_E"][basis])

        for isch, (sname, cfg) in enumerate(SCHEMES):
            cr_max, trunc, k_crit = find_cr_max(basis, cfg["kind"], cfg["alpha"])
            cr_max_table[f"{basis}_{sname}"] = dict(cr_max=cr_max, truncated=trunc, critical_kh=k_crit)
            print(f"[stab] {basis:5s} {sname:9s}: Cr_max={cr_max:.4f} (at kh={k_crit:.3f})", flush=True)

            for ik, kh in enumerate(kh_grid):
                for ic, cr in enumerate(cr_grid):
                    lm, pe, rad, osc = eval_point(float(kh), float(cr), basis, cfg["kind"], cfg["alpha"])
                    loss_mod[ib, isch, ik, ic] = lm
                    phase_err[ib, isch, ik, ic] = pe
                    local_rad[ib, isch, ik, ic] = rad
                    osc_mask[ib, isch, ik, ic] = osc
                    st = (cr <= cr_max) and (rad <= 1.0 + 1e-7) and (lm >= -1e-12)
                    full_stab_mask[ib, isch, ik, ic] = st
                    if st:
                        lm_pos = max(0.0, lm)
                        feasible_1e3[ib, isch, ik, ic] = lm_pos <= 1e-3
                        feasible_1e4[ib, isch, ik, ic] = lm_pos <= 1e-4

        # Winner scheme at each (kh, Cr): minimum modal loss among full-spectrum stable propagating schemes
        for ik in range(N_KH):
            for ic in range(N_CR):
                cands_raw = []
                cands_osc = []
                for isch in range(n_s):
                    if full_stab_mask[ib, isch, ik, ic]:
                        lv = max(0.0, loss_mod[ib, isch, ik, ic])
                        cands_raw.append((lv, isch))
                        if osc_mask[ib, isch, ik, ic]:
                            cands_osc.append((lv, isch))
                if cands_raw:
                    _, best_raw_i = min(cands_raw)
                    winner_idx_raw[ib, ik, ic] = best_raw_i
                if cands_osc:
                    best_l, best_i = min(cands_osc)
                    winner_idx[ib, ik, ic] = best_i
                    winner_loss[ib, ik, ic] = best_l

        # Analytic optimum curves over kh_grid
        cr_flip99_zero = np.zeros(N_KH)
        cr_flip99_corr = np.zeros(N_KH)
        cr_flip999_zero = np.zeros(N_KH)
        cr_flip999_corr = np.zeros(N_KH)
        cr_aflip99_mod = np.zeros(N_KH)
        cr_aflip999_mod = np.zeros(N_KH)
        cr_max_f99 = cr_max_table[f"{basis}_flip99"]["cr_max"]
        cr_max_f999 = cr_max_table[f"{basis}_flip999"]["cr_max"]
        cr_max_af99 = cr_max_table[f"{basis}_aflip99"]["cr_max"]
        cr_max_af999 = cr_max_table[f"{basis}_aflip999"]["cr_max"]

        def safe_closed_flip(k, c, alpha, zc):
            return rrc.closed_flip_modal_loss(k, c, alpha, zc)

        cr_flip99_bloch = np.zeros(N_KH)
        cr_flip999_bloch = np.zeros(N_KH)
        for ik, kh in enumerate(kh_grid):
            k = float(kh)
            zc = rrc.flip_zero_cr_constants(k, basis)
            cr_flip99_zero[ik] = math.sqrt(0.01 * 2.0 * math.pi * c_P / zc["am0"]) / k
            cr_flip99_corr[ik] = rrc._min_on_grid_and_refine(
                lambda c, kk=k, z=zc: safe_closed_flip(kk, c, 0.99, z), 0.005, cr_max_f99)
            cr_flip999_zero[ik] = math.sqrt(0.001 * 2.0 * math.pi * c_P / zc["am0"]) / k
            cr_flip999_corr[ik] = rrc._min_on_grid_and_refine(
                lambda c, kk=k, z=zc: safe_closed_flip(kk, c, 0.999, z), 0.005, cr_max_f999)
            cr_flip99_bloch[ik] = rrc._min_on_grid_and_refine(
                lambda c, kk=k: eval_point(kk, c, basis, "flip", 0.99)[0], 0.005, cr_max_f99)
            cr_flip999_bloch[ik] = rrc._min_on_grid_and_refine(
                lambda c, kk=k: eval_point(kk, c, basis, "flip", 0.999)[0], 0.005, cr_max_f999)
            cr_aflip99_mod[ik] = math.sqrt(0.01 / 0.99) / k
            cr_aflip999_mod[ik] = math.sqrt(0.001 / 0.999) / k

        analytic_curves[basis] = dict(
            c_P=c_P, c_A=c_A, c_E_abs=c_E,
            cr_star_flip99_zero=cr_flip99_zero.tolist(),
            cr_star_flip99_finite=cr_flip99_corr.tolist(),
            cr_star_flip99_bloch=cr_flip99_bloch.tolist(),
            cr_star_flip999_zero=cr_flip999_zero.tolist(),
            cr_star_flip999_finite=cr_flip999_corr.tolist(),
            cr_star_flip999_bloch=cr_flip999_bloch.tolist(),
            cr_star_aflip99_modal=cr_aflip99_mod.tolist(),
            cr_star_aflip999_modal=cr_aflip999_mod.tolist(),
            cr_star_aflip99_modal_capped=np.minimum(cr_aflip99_mod, cr_max_af99).tolist(),
            cr_star_aflip999_modal_capped=np.minimum(cr_aflip999_mod, cr_max_af999).tolist(),
            cr_star_aflip99_final=math.sqrt(0.01 * 2.0 * math.pi * c_A / c_E),
            cr_star_aflip999_final=math.sqrt(0.001 * 2.0 * math.pi * c_A / c_E),
        )

    # Save binary arrays to map_data.npz
    np.savez(
        out / "map_data.npz",
        bases=np.array(BASES),
        schemes=np.array(SCHEME_NAMES),
        kh=kh_grid,
        cr=cr_grid,
        loss_mod=loss_mod,
        phase_err=phase_err,
        local_rad=local_rad,
        osc_mask=osc_mask,
        full_stab_mask=full_stab_mask,
        feasible_1e3=feasible_1e3,
        feasible_1e4=feasible_1e4,
        winner_idx=winner_idx,
        winner_idx_raw=winner_idx_raw,
        winner_loss=winner_loss,
        quad_cr_star_flip99_zero=np.array(analytic_curves["quad"]["cr_star_flip99_zero"]),
        quad_cr_star_flip99_finite=np.array(analytic_curves["quad"]["cr_star_flip99_finite"]),
        quad_cr_star_aflip99_modal=np.array(analytic_curves["quad"]["cr_star_aflip99_modal"]),
        quad_cr_star_flip999_finite=np.array(analytic_curves["quad"]["cr_star_flip999_finite"]),
        quad_cr_star_aflip999_modal=np.array(analytic_curves["quad"]["cr_star_aflip999_modal"]),
        cubic_cr_star_flip99_zero=np.array(analytic_curves["cubic"]["cr_star_flip99_zero"]),
        cubic_cr_star_flip99_finite=np.array(analytic_curves["cubic"]["cr_star_flip99_finite"]),
        cubic_cr_star_aflip99_modal=np.array(analytic_curves["cubic"]["cr_star_aflip99_modal"]),
        cubic_cr_star_flip999_finite=np.array(analytic_curves["cubic"]["cr_star_flip999_finite"]),
        cubic_cr_star_aflip999_modal=np.array(analytic_curves["cubic"]["cr_star_aflip999_modal"]),
    )

    # Summary statistics: region fractions, feasible fractions, boundary comparison
    stats = {}
    for ib, basis in enumerate(BASES):
        tot_pts = N_KH * N_CR
        valid = winner_idx[ib] >= 0
        n_valid = int(np.sum(valid))
        frac_winner = {}
        for isch, sname in enumerate(SCHEME_NAMES):
            frac_winner[sname] = dict(
                count_over_all=int(np.sum(winner_idx[ib] == isch)),
                share_of_all=float(np.sum(winner_idx[ib] == isch) / tot_pts),
                share_of_stable=float(np.sum(winner_idx[ib] == isch) / max(n_valid, 1)),
            )
        feasible_share = {}
        for isch, sname in enumerate(SCHEME_NAMES):
            feasible_share[sname] = dict(
                stable_share=float(np.mean(full_stab_mask[ib, isch])),
                feasible_1e3_share=float(np.mean(feasible_1e3[ib, isch])),
                feasible_1e4_share=float(np.mean(feasible_1e4[ib, isch])),
            )
        # Extract key contour boundary points Cr*(kh) at sample kh values
        sample_ik = [0, 12, 24, 36, 49]
        contours = []
        for ik in sample_ik:
            kh_v = float(kh_grid[ik])
            # Max Cr where APIC beats FLIP-0.99 / AFLIP-0.999 etc.
            w_row = winner_idx[ib, ik]
            c_best_i = int(np.argmin(winner_loss[ib, ik, valid[ik]])) if np.any(valid[ik]) else 0
            contours.append(dict(
                kh=kh_v,
                best_scheme_per_cr=[SCHEME_NAMES[int(x)] if x >= 0 else "unstable" for x in w_row[::12]],
                cr_star_flip99_finite=analytic_curves[basis]["cr_star_flip99_finite"][ik],
                cr_star_aflip99_modal=analytic_curves[basis]["cr_star_aflip99_modal"][ik],
                cr_star_aflip999_modal=analytic_curves[basis]["cr_star_aflip999_modal"][ik],
            ))
        # Crossover curve where AFLIP-0.999 <= APIC among stable points
        i_apic = SCHEME_NAMES.index("apic")
        i_af999 = SCHEME_NAMES.index("aflip999")
        cross_points = []
        for ik, kh_v in enumerate(kh_grid):
            l_ap = loss_mod[ib, i_apic, ik]
            l_af = loss_mod[ib, i_af999, ik]
            st_both = full_stab_mask[ib, i_apic, ik] & full_stab_mask[ib, i_af999, ik]
            mask_af_wins = st_both & (l_af < l_ap)
            cr_cross = float(cr_grid[mask_af_wins].max()) if np.any(mask_af_wins) else None
            cross_points.append(dict(kh=float(kh_v), cr_aflip999_lt_apic_max=cr_cross))

        stats[basis] = dict(
            n_stable_points=n_valid,
            n_all_unstable_points=int(tot_pts - n_valid),
            winner_shares=frac_winner,
            feasible_shares=feasible_share,
            sample_contours=contours,
            apic_vs_aflip999_crossover=cross_points,
        )

    summary = dict(
        termination="completed",
        elapsed_s=time.perf_counter() - t0,
        grid=dict(n_kh=N_KH, n_cr=N_CR, kh_min=KH_MIN, kh_max=KH_MAX, cr_min=CR_MIN, cr_max=CR_MAX,
                  ppc=PPC, offset=OFFSET),
        schemes=SCHEME_NAMES,
        cr_max=cr_max_table,
        analytic_curves=analytic_curves,
        statistics=stats,
    )
    (out / "config.json").write_text(json.dumps(dict(
        ppc=PPC, offset=OFFSET, kh_range=[KH_MIN, KH_MAX, N_KH], cr_range=[CR_MIN, CR_MAX, N_CR],
        bases=BASES, schemes=SCHEME_NAMES,
    ), indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\nSummary winner share of stable grid:")
    for b in BASES:
        print(f"  {b}:", {s: round(v["share_of_stable"], 3) for s, v in stats[b]["winner_shares"].items()})


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    dest = RUNS / "selection_map" / args.run_id
    dest.mkdir(parents=True, exist_ok=False)
    main(dest)
