"""Refined axisymmetric Q4 finite-element reference (n=16, 32, 64, 128) and MPM error evaluation.

Strictly standalone execution of q4_axisymmetric_reference.py with
Q4_REFERENCE_END_S=2.25e-3 and Q4_REFERENCE_SAMPLE_S=5.0e-6.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

os.environ["Q4_REFERENCE_END_S"] = "2.25e-3"
os.environ["Q4_REFERENCE_SAMPLE_S"] = "5.0e-6"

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

import q4_axisymmetric_reference as q4ref  # noqa: E402
import q4_ref_check as qrc  # noqa: E402
import td_cylinder as tc  # noqa: E402

R2_CYL = RUNS / "td_cylinder" / "r2"


def _run_q4_worker(args):
    n, dt, sample_every = args
    t0 = time.perf_counter()
    model = q4ref._AxisymmetricQ4(n, n)
    res = model.integrate(dt, sample_every)
    obs_u = np.asarray([q4ref._common_observation(model, f[0]) for f in res["fields"]], dtype=np.float64)
    obs_v = np.asarray([q4ref._common_observation(model, f[1]) for f in res["fields"]], dtype=np.float64)
    times = np.asarray([r["time_s"] for r in res["rows"]], dtype=np.float64)
    min_j = float(min(r["minimum_J"] for r in res["rows"]))
    # Save lightweight 50-us stride (46 frames: 0, 50us, ..., 2250us) for field NPZs
    stride = 10
    disp_arr = np.asarray([f[0] for f in res["fields"][::stride]], dtype=np.float64)
    vel_arr = np.asarray([f[1] for f in res["fields"][::stride]], dtype=np.float64)
    times_50us = times[::stride]
    return dict(
        n=n, dt=dt, runtime_s=time.perf_counter() - t0,
        steps=round(q4ref.END_S / dt),
        initial_energy_J=float(res["initial_energy_J"]),
        max_relative_energy_drift=float(res["max_relative_energy_drift"]),
        min_J=min_j,
        max_axial_internal_force_N=float(res["max_axial_internal_force_N"]),
        nodes=model.nodes, ids=model.ids,
        times_5us=times, obs_u=obs_u, obs_v=obs_v,
        times_50us=times_50us, disp_50us=disp_arr, vel_50us=vel_arr,
    )


def eval_common_grid_convergence(obs_by_n):
    """Compute common-observation RMS differences and convergence orders across n=16, 32, 64, 128."""
    def rms_vec(arr):
        return np.sqrt(np.mean(np.sum(arr * arr, axis=-1), axis=-1))

    pairs = [(16, 32), (32, 64), (64, 128)]
    conv = {}
    for na, nb in pairs:
        du = rms_vec(obs_by_n[na]["u"] - obs_by_n[nb]["u"])
        dv = rms_vec(obs_by_n[na]["v"] - obs_by_n[nb]["v"])
        nu = rms_vec(obs_by_n[nb]["u"])
        nv = rms_vec(obs_by_n[nb]["v"])
        conv[f"n{na}_vs_n{nb}"] = dict(
            du_final=float(du[-1]), du_max=float(du.max()),
            dv_final=float(dv[-1]), dv_max=float(dv.max()),
            u_rms_final=float(nu[-1]), v_rms_final=float(nv[-1]),
            du_rel_final=float(du[-1] / nu[-1]), dv_rel_final=float(dv[-1] / nv[-1]),
        )
    # Pairwise spatial convergence orders p = log2(err(n1,n2)/err(n2,n3))
    orders = {}
    for key_prev, key_cur, tag in (("n16_vs_n32", "n32_vs_n64", "p_16_32_64"),
                                   ("n32_vs_n64", "n64_vs_n128", "p_32_64_128")):
        orders[tag] = dict(
            order_u_final=math.log2(conv[key_prev]["du_final"] / conv[key_cur]["du_final"]),
            order_u_max=math.log2(conv[key_prev]["du_max"] / conv[key_cur]["du_max"]),
            order_v_final=math.log2(conv[key_prev]["dv_final"] / conv[key_cur]["dv_final"]),
            order_v_max=math.log2(conv[key_prev]["dv_max"] / conv[key_cur]["dv_max"]),
        )
    # Richardson error estimate at the finest grid of each pair using the observed order p:
    # e_{2n} approx |v_{2n} - v_n| / (2^p - 1).
    c32 = conv["n32_vs_n64"]
    c64 = conv["n64_vs_n128"]
    p1 = orders["p_16_32_64"]["order_v_final"]
    p2 = orders["p_32_64_128"]["order_v_final"]
    conv["e64_richardson_v_final"] = c32["dv_final"] / max(2.0 ** p1 - 1.0, 1e-12)
    conv["e128_richardson_v_final"] = c64["dv_final"] / max(2.0 ** p2 - 1.0, 1e-12)
    return conv, orders


def eval_volume_weighted_convergence(ref_files, mpm_h=0.003125):
    """Evaluate 2*pi*r volume-weighted Q4 spatial convergence on the MPM initial layout."""
    st0 = tc.initial_state(mpm_h)
    x0, V0 = st0["x"], st0["V0"]
    query = np.column_stack((x0[:, 0] - tc.X0, x0[:, 1]))
    refs = {n: qrc.reference_from(path, query) for n, path in ref_files.items()}
    pairs = {}
    for na, nb in ((16, 32), (32, 64), (64, 128)):
        du = tc.werr(refs[na][1][-1], refs[nb][1][-1], V0)
        dv = tc.werr(refs[na][2][-1], refs[nb][2][-1], V0)
        pairs[f"n{na}_vs_n{nb}"] = dict(du_final=float(du), dv_final=float(dv))
    pu1 = math.log2(pairs["n16_vs_n32"]["du_final"] / pairs["n32_vs_n64"]["du_final"])
    pu2 = math.log2(pairs["n32_vs_n64"]["du_final"] / pairs["n64_vs_n128"]["du_final"])
    pv1 = math.log2(pairs["n16_vs_n32"]["dv_final"] / pairs["n32_vs_n64"]["dv_final"])
    pv2 = math.log2(pairs["n32_vs_n64"]["dv_final"] / pairs["n64_vs_n128"]["dv_final"])
    e64 = pairs["n32_vs_n64"]["dv_final"] / (2.0 ** pv1 - 1.0)
    e128 = pairs["n64_vs_n128"]["dv_final"] / (2.0 ** pv2 - 1.0)
    return dict(pairs=pairs, pu=(pu1, pu2), pv=(pv1, pv2), e64_v=e64, e128_v=e128)


def _eval_mpm_r2(ref_files):
    mpm_reeval = {}
    for h in (0.025, 0.0125, 0.00625, 0.003125):
        st0 = tc.initial_state(h)
        x0 = st0["x"]
        V0 = st0["V0"]
        query = np.column_stack((x0[:, 0] - tc.X0, x0[:, 1]))
        refs = {}
        for nr, path in ref_files.items():
            tr, ur, vr = qrc.reference_from(path, query)
            refs[nr] = (tr, ur[-1], vr[-1])  # endpoint t=2.25ms
        u_rich = (4.0 * refs[128][1] - refs[64][1]) / 3.0
        v_rich = (4.0 * refs[128][2] - refs[64][2]) / 3.0
        for dt in (5e-6, 2.5e-6, 1.25e-6, 6.25e-7):
            tag = f"h{h:g}_dt{dt:g}"
            s_r2 = json.loads((R2_CYL / tag / "summary.json").read_text())
            with np.load(R2_CYL / tag / "final_state.npz") as fz:
                x_end = np.asarray(fz["x"])
                v_end = np.asarray(fz["v"])
            u_end = x_end - x0
            mpm_reeval[tag] = dict(
                h=h, dt=dt,
                # Reflects whatever Q4 resolution td_cylinder/r2 originally evaluated (n=128 in current release, n=32 in early baseline)
                r2_v_error_reported=float(s_r2["v_error_final"]),
                r2_u_error_reported=float(s_r2["u_error_final"]),
                v_err_n32=tc.werr(v_end, refs[32][2], V0),
                v_err_n64=tc.werr(v_end, refs[64][2], V0),
                v_err_n128=tc.werr(v_end, refs[128][2], V0),
                v_err_rich64_128=tc.werr(v_end, v_rich, V0),
                u_err_n32=tc.werr(u_end, refs[32][1], V0),
                u_err_n64=tc.werr(u_end, refs[64][1], V0),
                u_err_n128=tc.werr(u_end, refs[128][1], V0),
                u_err_rich64_128=tc.werr(u_end, u_rich, V0),
            )
            if h == 0.003125:
                print(f"[MPM reeval] {tag}: n32={mpm_reeval[tag]['v_err_n32']:.6e}, "
                      f"n64={mpm_reeval[tag]['v_err_n64']:.6e}, "
                      f"n128={mpm_reeval[tag]['v_err_n128']:.6e}, "
                      f"Rich={mpm_reeval[tag]['v_err_rich64_128']:.6e}", flush=True)
    return mpm_reeval


def main(out, eval_only=False):
    test_sha = hashlib.sha256(pathlib.Path(q4ref.__file__).read_bytes()).hexdigest()
    ref_files = {
        32: out / "q4_n32_fields.npz",
        64: out / "q4_n64_fields.npz",
        128: out / "q4_n128_fields.npz",
    }
    if eval_only:
        summary_path = out / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"--eval-only requires existing {summary_path}")
        for path in ref_files.values():
            if not path.is_file():
                raise FileNotFoundError(f"--eval-only missing Q4 reference archive: {path}")
        if not R2_CYL.is_dir():
            raise FileNotFoundError(f"--eval-only missing MPM runs directory: {R2_CYL}")
        summary = json.loads(summary_path.read_text())
        ref_files_all = {16: out / "q4_n16_fields.npz", **ref_files}
        if all(p.is_file() for p in ref_files_all.values()):
            summary["q4_volume_weighted_convergence"] = eval_volume_weighted_convergence(ref_files_all)
        summary["mpm_r2_reevaluation"] = _eval_mpm_r2(ref_files)
        summary_path.write_text(json.dumps(summary, indent=1))
        print(f"Updated mpm_r2_reevaluation in {summary_path}", flush=True)
        return
    t_all = time.perf_counter()

    specs = [
        (16, 1.25e-7, 5.0e-6),
        (32, 1.25e-7, 5.0e-6),
        (64, 1.25e-6, 5.0e-6),
        (64, 6.25e-7, 5.0e-6),
        (128, 6.25e-7, 5.0e-6),
    ]
    print("Running Q4 references in parallel (n=16, 32, 64, 128)...", flush=True)
    with mp.get_context("spawn").Pool(4) as pool:
        results = pool.map(_run_q4_worker, specs, chunksize=1)
    by_key = {(r["n"], r["dt"]): r for r in results}

    res16 = by_key[(16, 1.25e-7)]
    r32 = by_key[(32, 1.25e-7)]

    # Check n=64 dt sensitivity (1.25e-6 vs 6.25e-7)
    r64_125 = by_key[(64, 1.25e-6)]
    r64_625 = by_key[(64, 6.25e-7)]
    dt_sens_64 = dict(
        dv_rms_final=float(np.sqrt(np.mean(np.sum((r64_125["obs_v"][-1] - r64_625["obs_v"][-1]) ** 2, axis=-1)))),
        du_rms_final=float(np.sqrt(np.mean(np.sum((r64_125["obs_u"][-1] - r64_625["obs_u"][-1]) ** 2, axis=-1)))),
        dv_rel_final=float(np.sqrt(np.mean(np.sum((r64_125["obs_v"][-1] - r64_625["obs_v"][-1]) ** 2, axis=-1)))
                           / np.sqrt(np.mean(np.sum(r64_625["obs_v"][-1] ** 2, axis=-1)))),
    )
    print(f"n=64 dt check (1.25us vs 0.625us): dv_rms_final={dt_sens_64['dv_rms_final']:.2e}", flush=True)

    # Persist lightweight 50-us fields for n=16, 32, 64, 128
    for n, res_obj in (
        (16, res16),
        (32, r32),
        (64, r64_625),
        (128, by_key[(128, 6.25e-7)]),
    ):
        np.savez(
            out / f"q4_n{n}_fields.npz",
            times_s=res_obj["times_50us"],
            nodes_m=res_obj["nodes"],
            element_ids=res_obj["ids"],
            displacement_m=res_obj["disp_50us"],
            velocity_m_s=res_obj["vel_50us"],
        )

    # Build 4-level common-observation convergence sequence (n=16, 32, 64, 128)
    obs_by_n = {
        16: dict(u=res16["obs_u"], v=res16["obs_v"]),
        32: dict(u=r32["obs_u"], v=r32["obs_v"]),
        64: dict(u=r64_625["obs_u"], v=r64_625["obs_v"]),
        128: dict(u=by_key[(128, 6.25e-7)]["obs_u"], v=by_key[(128, 6.25e-7)]["obs_v"]),
    }

    conv, orders = eval_common_grid_convergence(obs_by_n)
    print("Q4 convergence orders:", json.dumps(orders, indent=1), flush=True)
    ref_files_all = {16: out / "q4_n16_fields.npz", **ref_files}
    vol_conv = eval_volume_weighted_convergence(ref_files_all)
    print("Q4 2pi*r volume-weighted orders:", json.dumps(vol_conv, indent=1), flush=True)

    # Re-evaluate all 16 MPM runs in runs/td_cylinder/r2 if present
    mpm_reeval = _eval_mpm_r2(ref_files) if R2_CYL.is_dir() else {}

    run_summaries = [
        {k: v for k, v in r.items()
         if k not in ("nodes", "ids", "times_5us", "obs_u", "obs_v", "times_50us", "disp_50us", "vel_50us")}
        for r in results
    ]
    summary = dict(
        termination="completed",
        elapsed_s=time.perf_counter() - t_all,
        q4_source="scripts/q4_axisymmetric_reference.py",
        q4_test_sha256=test_sha,
        n64_dt_sensitivity=dt_sens_64,
        runs=run_summaries,
        q4_convergence=conv,
        q4_orders=orders,
        q4_volume_weighted_convergence=vol_conv,
        mpm_r2_reevaluation=mpm_reeval,
    )
    (out / "config.json").write_text(json.dumps(dict(
        end_s=q4ref.END_S, sample_s=q4ref.SAMPLE_S,
        field_stride_s=50e-6, runs=specs,
        q4_source="scripts/q4_axisymmetric_reference.py",
        q4_sha256=test_sha,
    ), indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--eval-only", action="store_true",
                    help="Evaluate mpm_r2_reevaluation against existing Q4 fields without re-running Q4 FEM.")
    args = ap.parse_args()
    dest = RUNS / "q4_ref_refined" / args.run_id
    dest.mkdir(parents=True, exist_ok=args.eval_only)
    main(dest, eval_only=args.eval_only)
