"""Paired fast/full benchmark evaluator for reward-shaping screening batches.

Evaluates one or more candidate checkpoints (with strict zero-privileged verification)
on the 7 canonical Module 4 scenarios (optionally with a deterministic seed offset
for screening vs official N=100 holdout), and prints a clean side-by-side scoreboard
with paired delta & discordant wins against the designated baseline candidate.
"""

from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from marine_visdock.eval import DEFAULT_MODULE4_SCENARIOS, MethodSpec, run_module4_benchmark
from marine_visdock.viz import PUB_COLORS


def _extract_train_health(model_dir: Path) -> dict[str, Any]:
    summary_p = model_dir / "train_summary.json"
    if not summary_p.exists():
        return {}
    d = json.loads(summary_p.read_text(encoding="utf-8"))
    hist = d.get("history", [])
    val_hist = d.get("val_history", [])
    trans: dict[str, int] = {}
    prev = None
    for h in hist:
        st = h.get("stage")
        if prev is not None and st != prev and st not in trans:
            trans[str(st)] = int(h.get("update", 0)) - 1  # end-of-update promotion index
        prev = st
    mod = [h for h in hist if h.get("stage") == "wave_moderate"]
    mix = [h for h in hist if h.get("stage") == "wave_mixed"]
    d20_80 = [
        float(h["terminal_dist_m"])
        for h in hist
        if 20 <= int(h.get("update", 0)) <= 80 and h.get("terminal_dist_m") is not None
    ]
    return {
        "updates": len(hist),
        "elapsed_min": round(float(d.get("elapsed_s", 0.0)) / 60.0, 2),
        "final_stage": d.get("final_stage"),
        "u_wm": trans.get("wave_mild"),
        "u_md": trans.get("wave_moderate"),
        "u_mx": trans.get("wave_mixed"),
        "d20_80_med": round(float(np.median(d20_80)), 3) if d20_80 else None,
        "mod_kl_pct": round(sum(1 for h in mod if h.get("kl_stopped")) / len(mod) * 100.0, 1) if mod else None,
        "mod_ep_med": round(float(np.median([float(h.get("epochs_run", 0)) for h in mod])), 1) if mod else None,
        "mix_kl_pct": round(sum(1 for h in mix if h.get("kl_stopped")) / len(mix) * 100.0, 1) if mix else None,
        "mix_ep_med": round(float(np.median([float(h.get("epochs_run", 0)) for h in mix])), 1) if mix else None,
        "last_val56_pct": round(float(val_hist[-1]["val_success_rate"]) * 100.0, 2) if val_hist else None,
        "last_val56_n": int(round(float(val_hist[-1]["val_success_rate"]) * int(val_hist[-1]["val_episodes"]))) if val_hist else None,
        "end_std": round(float(hist[-1].get("action_std", 0.0)), 3) if hist else None,
    }


def _summarize_method(rep: dict[str, Any], key: str, scen_keys: list[str]) -> dict[str, Any]:
    agg = rep["aggregates"][key]
    evs: Counter[str] = Counter()
    f_over_180_all = 0
    f_over_180_succ = 0
    focus3_safe = 0
    focus3_n = 0
    per_scen: dict[str, dict[str, Any]] = {}
    for sk in scen_keys:
        m = rep["metrics"][key][sk]
        eps = m["episodes"]
        sc_evs = Counter(str(e["event"]) for e in eps)
        evs.update(sc_evs)
        fo_all = sum(1 for e in eps if float(e["peak_fender_n"]) > 180.0)
        fo_succ = sum(1 for e in eps if e["success"] and float(e["peak_fender_n"]) > 180.0)
        f_over_180_all += fo_all
        f_over_180_succ += fo_succ
        if sk in ("rough_dr", "wet80_moderate", "ood_degraded_plant"):
            focus3_safe += int(m["safe_contact_count"])
            focus3_n += int(m["n_episodes"])
        per_scen[sk] = {
            "sr": round(float(m["success_rate"]) * 100.0, 1),
            "safe": round(float(m["safe_contact_rate"]) * 100.0, 1),
            "dock_c": int(sc_evs.get("dock_crash", 0)),
            "fend_c": int(sc_evs.get("fender_crash", 0)),
            "tout": int(sc_evs.get("timeout", 0)),
            "f180": int(fo_all),
        }
    return {
        "id5_sr": round(float(agg["in_distribution"]["success_rate"]) * 100.0, 2),
        "id5_safe": round(float(agg["in_distribution"]["safe_contact_rate"]) * 100.0, 2),
        "ood2_sr": round(float(agg["ood"]["success_rate"]) * 100.0, 2),
        "all7_sr": round(float(agg["overall"]["success_rate"]) * 100.0, 2),
        "all7_safe": round(float(agg["overall"]["safe_contact_rate"]) * 100.0, 2),
        "all7_crash": round(float(agg["overall"]["crash_rate"]) * 100.0, 2),
        "p95_force_n": round(float(agg["overall"]["p95_peak_force_n"]), 1),
        "dock_c": int(evs.get("dock_crash", 0)),
        "fend_c": int(evs.get("fender_crash", 0)),
        "capsize": int(evs.get("capsize", 0)),
        "oob": int(evs.get("out_of_bounds", 0)),
        "timeout": int(evs.get("timeout", 0)),
        "f180_all": int(f_over_180_all),
        "f180_succ": int(f_over_180_succ),
        "focus3_safe_cnt": int(focus3_safe),
        "focus3_n": int(focus3_n),
        "per_scen": per_scen,
    }


def _paired_timeout_rescue(rep: dict[str, Any], base_key: str, cand_key: str, scen_keys: list[str]) -> tuple[int, int]:
    """Return (old_timeouts_turned_safe_success, old_safe_success_lost_to_timeout)."""
    rescued = 0
    regressed = 0
    for sk in scen_keys:
        eb = {int(e["seed"]): e for e in rep["metrics"][base_key][sk]["episodes"]}
        ec = {int(e["seed"]): e for e in rep["metrics"][cand_key][sk]["episodes"]}
        for sd in sorted(set(eb) & set(ec)):
            if eb[sd]["timeout"] and ec[sd]["safe_contact"]:
                rescued += 1
            if eb[sd]["safe_contact"] and ec[sd]["timeout"]:
                regressed += 1
    return rescued, regressed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate reward-screening candidate actors on paired scenarios.")
    p.add_argument(
        "--cand",
        action="append",
        required=True,
        help="Candidate spec name=model_dir (expects last_actor.pt inside model_dir, or explicit .pt path).",
    )
    p.add_argument("--baseline", type=str, default="", help="Baseline candidate name for paired deltas.")
    p.add_argument("--n-episodes", type=int, default=30, help="Episodes per scenario (7 scenarios total).")
    p.add_argument("--seed-shift", type=int, default=100000, help="Added to DEFAULT_MODULE4_SCENARIOS seed_offset.")
    p.add_argument("--ckpt-name", type=str, default="last_actor.pt", choices=("last_actor.pt", "best_actor.pt"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-json", type=str, required=True, help="Output JSON report path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    specs: list[MethodSpec] = []
    model_dirs: dict[str, Path] = {}
    for raw in args.cand:
        if "=" not in raw:
            raise ValueError(f"Expected --cand name=path, got {raw!r}")
        name, path_s = raw.split("=", 1)
        name = name.strip()
        p = Path(path_s.strip())
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.is_dir():
            model_dir = p
            actor_p = p / args.ckpt_name
        else:
            model_dir = p.parent
            actor_p = p
        if not actor_p.exists():
            raise FileNotFoundError(f"Missing checkpoint for {name}: {actor_p}")
        model_dirs[name] = model_dir
        specs.append(
            MethodSpec(
                key=name,
                label=name,
                short=name,
                kind="rl",
                actor_path=str(actor_p),
                color=PUB_COLORS["primary"],
                linestyle="-",
                linewidth=2.0,
                allow_oracle=False,
            )
        )

    scenarios = [
        dataclasses.replace(s, seed_offset=int(s.seed_offset) + int(args.seed_shift))
        for s in DEFAULT_MODULE4_SCENARIOS
    ]
    scen_keys = [s.key for s in scenarios]

    t0 = time.perf_counter()
    rep = run_module4_benchmark(
        methods=specs,
        scenarios=scenarios,
        n_episodes=int(args.n_episodes),
        max_workers=int(args.workers),
        verbose=False,
    )
    for k, chk in rep["decoupled_checks"].items():
        if chk.get("zero_privileged_verified") is not True:
            raise RuntimeError(f"Zero-privileged check FAILED for {k}: {chk}")

    summaries: dict[str, Any] = {}
    train_health: dict[str, Any] = {}
    for sp in specs:
        summaries[sp.key] = _summarize_method(rep, sp.key, scen_keys)
        train_health[sp.key] = _extract_train_health(model_dirs[sp.key])

    base_key = args.baseline.strip() if args.baseline.strip() else specs[0].key
    if base_key not in summaries:
        raise ValueError(f"Unknown --baseline '{base_key}'. Available candidates: {list(summaries.keys())}")
    paired_deltas: dict[str, Any] = {}
    if base_key in summaries:
        bs = summaries[base_key]
        for sp in specs:
            if sp.key == base_key:
                continue
            cs = summaries[sp.key]
            t_resc, t_regr = _paired_timeout_rescue(rep, base_key, sp.key, scen_keys)
            paired_deltas[sp.key] = {
                "d_id5_sr": round(cs["id5_sr"] - bs["id5_sr"], 2),
                "d_ood2_sr": round(cs["ood2_sr"] - bs["ood2_sr"], 2),
                "d_all7_sr": round(cs["all7_sr"] - bs["all7_sr"], 2),
                "d_all7_safe": round(cs["all7_safe"] - bs["all7_safe"], 2),
                "d_dock_c": cs["dock_c"] - bs["dock_c"],
                "d_fend_c": cs["fend_c"] - bs["fend_c"],
                "d_timeout": cs["timeout"] - bs["timeout"],
                "d_f180_all": cs["f180_all"] - bs["f180_all"],
                "d_focus3_safe_cnt": cs["focus3_safe_cnt"] - bs["focus3_safe_cnt"],
                "timeout_to_safe_rescued": t_resc,
                "safe_to_timeout_lost": t_regr,
            }

    out_path = Path(args.out_json)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_episodes_per_scenario": int(args.n_episodes),
        "seed_shift": int(args.seed_shift),
        "ckpt_name": args.ckpt_name,
        "elapsed_eval_s": round(time.perf_counter() - t0, 2),
        "baseline": base_key,
        "train_health": train_health,
        "summaries": summaries,
        "paired_deltas": paired_deltas,
        "benchmark_report": rep,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact scoreboard printout
    print(f"\n=== SCREENING SCOREBOARD (N={args.n_episodes}x7={args.n_episodes*7} eps, shift={args.seed_shift}, {payload['elapsed_eval_s']:.1f}s) ===")
    hdr = (
        f"{'Cand':20s} | {'Uc/Um/Ux':11s} | {'Val56':6s} | {'ID5%':6s} | {'OOD2%':6s} | "
        f"{'All7%':6s} | {'Safe7%':6s} | {'D/F/C/O/T':13s} | {'F>180':5s} | {'Foc3S':5s} | {'p95F':6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for sp in specs:
        k = sp.key
        th = train_health[k]
        s = summaries[k]
        prom = "/".join(
            "-" if th.get(pk) is None else str(th[pk])
            for pk in ("u_wm", "u_md", "u_mx")
        )
        v56 = f"{th['last_val56_pct']:.1f}%" if th.get("last_val56_pct") is not None else "NA"
        ev_s = f"{s['dock_c']}/{s['fend_c']}/{s['capsize']}/{s['oob']}/{s['timeout']}"
        print(
            f"{k:20s} | {prom:11s} | {v56:6s} | {s['id5_sr']:6.1f} | {s['ood2_sr']:6.1f} | "
            f"{s['all7_sr']:6.1f} | {s['all7_safe']:6.1f} | {ev_s:13s} | {s['f180_all']:5d} | "
            f"{s['focus3_safe_cnt']:5d} | {s['p95_force_n']:6.1f}"
        )
    if paired_deltas:
        print(f"\n--- Paired Deltas vs {base_key} ---")
        for k, d in paired_deltas.items():
            print(
                f"  {k:20s}: ID5={d['d_id5_sr']:+5.1f}pp | OOD2={d['d_ood2_sr']:+5.1f}pp | "
                f"All7={d['d_all7_sr']:+5.1f}pp | Safe7={d['d_all7_safe']:+5.1f}pp | "
                f"dD={d['d_dock_c']:+d} dF={d['d_fend_c']:+d} dT={d['d_timeout']:+d} dF180={d['d_f180_all']:+d} "
                f"dFoc3S={d['d_focus3_safe_cnt']:+d} T->Safe={d['timeout_to_safe_rescued']}"
            )
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
