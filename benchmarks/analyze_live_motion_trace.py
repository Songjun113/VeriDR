"""Analyze 14,292 live HMD motion_trace samples from formal session 20261216_195419:
  - True display-time patch age (t_now - t_cap) distribution
  - Head angular velocity stratification (<30, 30-100, 100-200, >200 deg/s)
  - Direct on-HMD optical flow ON vs network-velocity-only vs no-lead pixel error
    against linearly interpolated future SAM2 stereo-verified centroid trajectory!
"""
from __future__ import annotations
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("VERIDR_ROOT", str(Path(__file__).resolve().parents[1])))
SESS = ROOT / "experiments" / "exp13_live_demo" / "sessions" / "20261216_195419"
OUT_DIR = ROOT / "experiments" / "exp14_review_ablations"


def pct(arr, q):
    return None if len(arr) == 0 else round(float(np.percentile(arr, q)), 2)


def main():
    with open(SESS / "events.jsonl", "r", encoding="utf-8") as f:
        events = [json.loads(l) for l in f if l.strip()]

    step_starts = [(e["detail"]["step_id"], e["ts"]) for e in events if e.get("event") == "eval_step_started"]
    windows = {}
    for i, (sid, ts0) in enumerate(step_starts):
        if sid == "done":
            continue
        ts1 = step_starts[i + 1][1] if i + 1 < len(step_starts) else 1e18
        windows[sid] = (ts0, ts1)

    samples = []  # (step, epoch, t_cap, t_now, cx, cy, net_dx, net_dy, app_dx, app_dy, head_vel, applied)
    for e in events:
        if e.get("event") != "headset_telemetry":
            continue
        ts = float(e["ts"])
        step = None
        for sid, (t0, t1) in windows.items():
            if t0 <= ts < t1:
                step = sid
                break
        if step is None:
            continue
        d = e.get("detail", {})
        if d.get("stage") != "Diminishing":
            continue
        mt = d.get("motion_trace")
        if not isinstance(mt, list):
            continue
        for row in mt:
            if isinstance(row, list) and len(row) == 11:
                samples.append((step, int(row[0]), float(row[1]), float(row[2]),
                                float(row[3]), float(row[4]), float(row[5]), float(row[6]),
                                float(row[7]), float(row[8]), float(row[9]), int(row[10])))

    print(f"Total Diminishing motion_trace samples: {len(samples)}")

    # Group by (step, epoch) to build true centroid trajectories (unique t_cap -> (cx, cy))
    by_epoch = defaultdict(list)
    for s in samples:
        by_epoch[(s[0], s[1])].append(s)

    patch_ages = []
    head_vels = []
    eval_rows = []  # (true_disp_px, err_stale, err_net, err_flow, applied, head_vel, patch_age, step)

    for (step, ep), rows in by_epoch.items():
        # Build sorted unique committed centroids: t_cap -> (cx, cy)
        cap_map = {}
        for r in rows:
            t_cap, cx, cy = r[2], r[4], r[5]
            if t_cap > 0 and cx > 0 and cy > 0:
                cap_map[t_cap] = (cx, cy)
        if len(cap_map) < 3:
            continue
        t_caps = np.array(sorted(cap_map.keys()), dtype=np.float64)
        cxs = np.array([cap_map[t][0] for t in t_caps], dtype=np.float64)
        cys = np.array([cap_map[t][1] for t in t_caps], dtype=np.float64)

        for r in rows:
            _, _, t_cap, t_now, cx, cy, ndx, ndy, adx, ady, hvel, applied = r
            age = t_now - t_cap
            if 0.0 <= age <= 1000.0:
                patch_ages.append(age)
            head_vels.append(hvel)

            # Interpolate ground-truth SAM2 centroid at t_now if bracketed within 250 ms
            idx = int(np.searchsorted(t_caps, t_now))
            if 0 < idx < len(t_caps):
                t0, t1 = t_caps[idx - 1], t_caps[idx]
                if t0 <= t_now <= t1 and (t1 - t0) <= 250.0 and (t1 - t0) > 1e-3:
                    w = (t_now - t0) / (t1 - t0)
                    tx = cxs[idx - 1] * (1.0 - w) + cxs[idx] * w
                    ty = cys[idx - 1] * (1.0 - w) + cys[idx] * w
                    true_disp = float(np.hypot(tx - cx, ty - cy))
                    err_stale = true_disp
                    err_net = float(np.hypot((cx + ndx) - tx, (cy + ndy) - ty))
                    err_flow = float(np.hypot((cx + adx) - tx, (cy + ady) - ty))
                    # Note: test both +lead and -lead sign convention just in case!
                    err_flow_neg = float(np.hypot((cx - adx) - tx, (cy - ady) - ty))
                    err_net_neg = float(np.hypot((cx - ndx) - tx, (cy - ndy) - ty))
                    eval_rows.append((true_disp, err_stale, err_net, err_flow, err_net_neg, err_flow_neg, applied, hvel, age, step))

    pa = np.array(patch_ages, dtype=np.float64)
    hv = np.array(head_vels, dtype=np.float64)
    print(f"Display-time Patch Age (n={len(pa)}): P50={pct(pa,50)}ms, Mean={round(float(pa.mean()),2)}ms, P95={pct(pa,95)}ms, Max={round(float(pa.max()),1)}ms")
    print(f"Head Angular Vel (n={len(hv)}): P50={pct(hv,50)} deg/s, P95={pct(hv,95)} deg/s, Max={round(float(hv.max()),1)} deg/s")
    print(f"  <30 deg/s: {int((hv<30).sum())} ({100*(hv<30).mean():.1f}%) | 30-100: {int(((hv>=30)&(hv<100)).sum())} ({100*((hv>=30)&(hv<100)).mean():.1f}%) | 100-200: {int(((hv>=100)&(hv<200)).sum())} ({100*((hv>=100)&(hv<200)).mean():.1f}%) | >200: {int((hv>=200).sum())} ({100*(hv>=200).mean():.1f}%)")

    # Check sign convention of lead vs true_disp
    moving_app = [r for r in eval_rows if r[0] >= 5.0 and r[6] == 1]
    print(f"\nSign check on moving (disp>=5px, flow applied, n={len(moving_app)}):")
    if moving_app:
        print(f"  stale P50={pct([r[1] for r in moving_app],50)}px | +net P50={pct([r[2] for r in moving_app],50)}px | -net P50={pct([r[4] for r in moving_app],50)}px | +flow P50={pct([r[3] for r in moving_app],50)}px | -flow P50={pct([r[5] for r in moving_app],50)}px")

    # Use whichever sign matches shader convention (+lead vs -lead; shader samples uv - lead so mask moves by +lead!)
    def summarize_bucket(name, sub):
        if not sub:
            return {"n": 0}
        # Pick consistent sign: check if -flow < +flow on moving
        use_neg = np.median([r[5] for r in moving_app]) < np.median([r[3] for r in moving_app]) if moving_app else False
        es = [r[1] for r in sub]
        en = [r[4] if use_neg else r[2] for r in sub]
        ef = [r[5] if use_neg else r[3] for r in sub]
        app_rate = round(100.0 * sum(r[6] for r in sub) / len(sub), 1)
        return {
            "n": len(sub),
            "flow_applied_pct": app_rate,
            "stale_p50_px": pct(es, 50), "stale_mean_px": round(float(np.mean(es)), 2), "stale_p95_px": pct(es, 95),
            "net_lead_p50_px": pct(en, 50), "net_lead_mean_px": round(float(np.mean(en)), 2), "net_lead_p95_px": pct(en, 95),
            "hmd_flow_p50_px": pct(ef, 50), "hmd_flow_mean_px": round(float(np.mean(ef)), 2), "hmd_flow_p95_px": pct(ef, 95),
            "sign_neg_used": bool(use_neg),
        }

    buckets = {
        "all_bracketed": summarize_bucket("all", eval_rows),
        "stationary_lt_2px": summarize_bucket("stat", [r for r in eval_rows if r[0] < 2.0]),
        "slow_2_to_5px": summarize_bucket("slow", [r for r in eval_rows if 2.0 <= r[0] < 5.0]),
        "moving_ge_5px": summarize_bucket("mov5", [r for r in eval_rows if r[0] >= 5.0]),
        "fast_moving_ge_10px": summarize_bucket("mov10", [r for r in eval_rows if r[0] >= 10.0]),
        "moving_ge_5px_flow_applied_only": summarize_bucket("mov5_app", [r for r in eval_rows if r[0] >= 5.0 and r[6] == 1]),
    }
    print("\n=== ON-HMD OPTICAL FLOW VS NO-LEAD / NETWORK-LEAD (REAL 640x480 PIXEL RESIDUAL) ===")
    print(json.dumps(buckets, indent=2))

    out = {
        "total_samples": len(samples),
        "patch_age_ms": {"n": len(pa), "p50": pct(pa, 50), "mean": round(float(pa.mean()), 2), "p95": pct(pa, 95), "max": round(float(pa.max()), 1)},
        "head_ang_vel_deg_s": {
            "n": len(hv), "p50": pct(hv, 50), "p95": pct(hv, 95), "max": round(float(hv.max()), 1),
            "lt_30_pct": round(100.0 * float((hv < 30).mean()), 2),
            "30_to_100_pct": round(100.0 * float(((hv >= 30) & (hv < 100)).mean()), 2),
            "100_to_200_pct": round(100.0 * float(((hv >= 100) & (hv < 200)).mean()), 2),
            "ge_200_pct": round(100.0 * float((hv >= 200).mean()), 2),
        },
        "motion_compensation_buckets": buckets,
    }
    (OUT_DIR / "stage1_live_motion_trace_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
