"""Zero-privileged multi-seed N=100 paired CRN benchmark & statistical aggregation script.

Supports two modes:
  1. --compare-existing-42-43 : Instantly aggregates and prints the verified seed=42 + seed=43
     comparison scoreboard (Mean +- SD) and exact two-sided McNemar p-values from existing reports.
  2. Full multi-seed benchmark: Evaluates runs/<models-root>/seed<S>/<method>/{last,best}_actor.pt
     across all 7 canonical scenarios (zero-privileged verified), saves per-seed reports, and
     exports pooled multi-seed Mean +- SD + exact McNemar statistics.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from marine_visdock.eval import (
    DEFAULT_MODULE4_METHODS,
    DEFAULT_MODULE4_SCENARIOS,
    MethodSpec,
    run_module4_benchmark,
)
from marine_visdock.viz import PUB_COLORS

EXTRA_METHOD_STYLES: dict[str, tuple[str, str, str]] = {
    "ap_ppo_aux_decay0": ("AP-PPO (Aux->0)", PUB_COLORS["primary"], "-"),
    "ap_ppo_wo_aux_wo_dr": ("AP-PPO (w/o Aux,DR)", PUB_COLORS["plum"], ":"),
    "ap_ppo_wo_aux_wo_hist": ("AP-PPO (w/o Aux,Hist)", PUB_COLORS["ochre"], "-."),
}


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)


def paired_mcnemar(
    reports: list[dict[str, Any]],
    key_a: str,
    key_b: str,
    scen_keys: list[str],
    field: str = "success",
) -> dict[str, Any]:
    b = c = a_ok = b_ok = n = 0
    for rep in reports:
        for sk in scen_keys:
            ea = {int(e["seed"]): bool(e[field]) for e in rep["metrics"][key_a][sk]["episodes"]}
            eb = {int(e["seed"]): bool(e[field]) for e in rep["metrics"][key_b][sk]["episodes"]}
            for sd in sorted(set(ea) & set(eb)):
                va, vb = ea[sd], eb[sd]
                n += 1
                a_ok += int(va)
                b_ok += int(vb)
                if va and not vb:
                    b += 1
                elif vb and not va:
                    c += 1
    return {
        "n": n,
        "a_pct": round(a_ok / n * 100.0, 2) if n else 0.0,
        "b_pct": round(b_ok / n * 100.0, 2) if n else 0.0,
        "diff_pp": round((a_ok - b_ok) / n * 100.0, 2) if n else 0.0,
        "b_win": b,
        "c_win": c,
        "p_value": exact_mcnemar_p(b, c),
    }


def _extract_seed_metrics(rep: dict[str, Any], mk: str, scen_keys: list[str]) -> dict[str, Any]:
    agg = rep["aggregates"][mk]
    return {
        "per_scen_sr": {sk: round(rep["metrics"][mk][sk]["success_rate"] * 100.0, 1) for sk in scen_keys},
        "id5_sr": round(agg["in_distribution"]["success_rate"] * 100.0, 2),
        "ood2_sr": round(agg["ood"]["success_rate"] * 100.0, 2),
        "all7_sr": round(agg["overall"]["success_rate"] * 100.0, 2),
        "all7_safe": round(agg["overall"]["safe_contact_rate"] * 100.0, 2),
        "all7_crash": round(agg["overall"]["crash_rate"] * 100.0, 2),
        "all7_force_n": round(agg["overall"]["mean_peak_force_n"], 1),
    }


def aggregate_reports(
    seed_reports: dict[int, dict[str, Any]],
    methods: list[str],
    primary_key: str,
) -> dict[str, Any]:
    scen_keys = [s.key for s in DEFAULT_MODULE4_SCENARIOS]
    id_keys = [s.key for s in DEFAULT_MODULE4_SCENARIOS if not s.is_ood]
    ood_keys = [s.key for s in DEFAULT_MODULE4_SCENARIOS if s.is_ood]
    ordered_seeds = sorted(seed_reports.keys())
    reports_list = [seed_reports[s] for s in ordered_seeds]

    per_seed: dict[str, dict[str, Any]] = {}
    for sd in ordered_seeds:
        per_seed[f"seed{sd}"] = {mk: _extract_seed_metrics(seed_reports[sd], mk, scen_keys) for mk in methods}

    mean_sd: dict[str, dict[str, Any]] = {}
    for mk in methods:
        ms = [per_seed[f"seed{sd}"][mk] for sd in ordered_seeds]
        mean_sd[mk] = {
            "per_scen_mean": {sk: round(float(np.mean([m["per_scen_sr"][sk] for m in ms])), 2) for sk in scen_keys},
            "per_scen_sd": {sk: round(float(np.std([m["per_scen_sr"][sk] for m in ms], ddof=1 if len(ms) > 1 else 0)), 2) for sk in scen_keys},
            **{
                f"{fld}_mean": round(float(np.mean([m[fld] for m in ms])), 2)
                for fld in ("id5_sr", "ood2_sr", "all7_sr", "all7_safe", "all7_crash", "all7_force_n")
            },
            **{
                f"{fld}_sd": round(float(np.std([m[fld] for m in ms], ddof=1 if len(ms) > 1 else 0)), 2)
                for fld in ("id5_sr", "ood2_sr", "all7_sr", "all7_safe", "all7_crash", "all7_force_n")
            },
        }

    scopes = {
        "all7": scen_keys,
        "id5": id_keys,
        "ood2": ood_keys,
        "ood90kg": ["ood_degraded_plant"],
        "ood4wave": ["extreme_ood"],
    }
    mcnemar: dict[str, Any] = {}
    if primary_key in methods:
        for comp in methods:
            if comp == primary_key:
                continue
            mcnemar[f"{primary_key}_vs_{comp}"] = {
                sc: paired_mcnemar(reports_list, primary_key, comp, sks, "success")
                for sc, sks in scopes.items()
            }
            mcnemar[f"{primary_key}_vs_{comp}"]["safe_all7"] = paired_mcnemar(
                reports_list, primary_key, comp, scen_keys, "safe_contact"
            )

    return {
        "seeds": ordered_seeds,
        "methods": methods,
        "primary_key": primary_key,
        "per_seed": per_seed,
        "mean_sd": mean_sd,
        "mcnemar_pooled": mcnemar,
    }


def print_scoreboard(summary: dict[str, Any]) -> None:
    seeds = summary["seeds"]
    methods = summary["methods"]
    print(f"\n================ MULTI-SEED SCOREBOARD (seeds={seeds}, N=100/scenario) ================")
    header = f"{'Method':20s} | {'ID-5 (%)':14s} | {'OOD-2 (%)':14s} | {'All-7 (%)':14s} | {'Safe7 (%)':14s} | {'Crash7 (%)':14s}"
    print(header)
    print("-" * len(header))
    for mk in methods:
        ms = summary["mean_sd"][mk]
        print(
            f"{mk:20s} | "
            f"{ms['id5_sr_mean']:5.2f} +- {ms['id5_sr_sd']:4.2f} | "
            f"{ms['ood2_sr_mean']:5.2f} +- {ms['ood2_sr_sd']:4.2f} | "
            f"{ms['all7_sr_mean']:5.2f} +- {ms['all7_sr_sd']:4.2f} | "
            f"{ms['all7_safe_mean']:5.2f} +- {ms['all7_safe_sd']:4.2f} | "
            f"{ms['all7_crash_mean']:5.2f} +- {ms['all7_crash_sd']:4.2f}"
        )

    if summary["mcnemar_pooled"]:
        print(f"\n================ POOLED PAIRED McNEMAR ({summary['primary_key']} vs others) ================")
        for pair_name, scopes in summary["mcnemar_pooled"].items():
            print(f"\n[{pair_name}]")
            for sc, r in scopes.items():
                print(
                    f"  {sc:10s} (N={r['n']:4d}): A={r['a_pct']:5.2f}% vs B={r['b_pct']:5.2f}% | "
                    f"diff={r['diff_pp']:+6.2f} pp | wins(A/B)={r['b_win']}/{r['c_win']} | p={r['p_value']:.4g}"
                )


def _build_method_spec(mk: str, actor_path: Path) -> MethodSpec:
    default_map = {m.key: m for m in DEFAULT_MODULE4_METHODS}
    if mk in default_map:
        base = default_map[mk]
        return MethodSpec(
            key=mk,
            label=base.label,
            short=base.short,
            kind="rl",
            actor_path=str(actor_path),
            color=base.color,
            linestyle=base.linestyle,
            linewidth=base.linewidth,
            allow_oracle=False,
        )
    lbl, col, ls = EXTRA_METHOD_STYLES.get(mk, (mk, PUB_COLORS["slate"], "--"))
    return MethodSpec(
        key=mk,
        label=lbl,
        short=lbl,
        kind="rl",
        actor_path=str(actor_path),
        color=col,
        linestyle=ls,
        linewidth=2.0,
        allow_oracle=False,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-seed zero-privileged paired benchmark & McNemar aggregator.")
    p.add_argument("--compare-existing-42-43", action="store_true", help="Aggregate existing seed=42 & seed=43 reports.")
    p.add_argument("--models-root", type=str, default="runs/retrain_gcp")
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--methods", type=str, default="ppo_standard,ap_ppo_wo_aux,ap_ppo_aux_decay0")
    p.add_argument("--primary", type=str, default="ap_ppo_wo_aux", help="Primary method key for McNemar comparisons.")
    p.add_argument("--ckpt-name", type=str, default="last_actor.pt", choices=("last_actor.pt", "best_actor.pt"))
    p.add_argument("--n-episodes", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", type=str, default="runs/benchmarks/retrain_gcp_n100")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.compare_existing_42_43:
        r42_path = PROJECT_ROOT / "runs" / "benchmarks" / "seed42_n100" / "module4_benchmark_report.json"
        r43_path = PROJECT_ROOT / "runs" / "benchmarks" / "seed43_n100" / "module4_benchmark_report.json"
        for p in (r42_path, r43_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing existing report: {p}")
        seed_reports = {
            42: json.loads(r42_path.read_text(encoding="utf-8")),
            43: json.loads(r43_path.read_text(encoding="utf-8")),
        }
        methods = ["ppo_standard", "ap_ppo_wo_aux", "ap_ppo", "ap_ppo_wo_dr"]
        summary = aggregate_reports(seed_reports, methods, primary_key=args.primary)
        print_scoreboard(summary)
        return

    models_root = Path(args.models_root)
    if not models_root.is_absolute():
        models_root = PROJECT_ROOT / models_root
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seed_reports: dict[int, dict[str, Any]] = {}

    for sd in seeds:
        rep_path = out_dir / f"seed{sd}_benchmark_report.json"
        if rep_path.exists():
            print(f"[REUSE] Loading existing seed={sd} report: {rep_path}", flush=True)
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
        else:
            specs: list[MethodSpec] = []
            for mk in methods:
                actor_p = models_root / f"seed{sd}" / mk / args.ckpt_name
                if not actor_p.exists():
                    raise FileNotFoundError(f"Missing checkpoint for seed={sd}, method={mk}: {actor_p}")
                specs.append(_build_method_spec(mk, actor_p))
            print(f"[EVAL] seed={sd}: {len(specs)} methods x 7 scenarios x N={args.n_episodes}...", flush=True)
            t0 = time.perf_counter()
            rep = run_module4_benchmark(
                methods=specs,
                scenarios=DEFAULT_MODULE4_SCENARIOS,
                n_episodes=args.n_episodes,
                max_workers=args.workers,
                verbose=True,
            )
            for k, chk in rep["decoupled_checks"].items():
                assert chk.get("zero_privileged_verified") is True, f"Zero-priv check failed for {k}: {chk}"
            rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[OK] Saved {rep_path} in {(time.perf_counter() - t0) / 60:.1f} min.", flush=True)
        seed_reports[sd] = rep

    summary = aggregate_reports(seed_reports, methods, primary_key=args.primary)
    summary_path = out_dir / "multiseed_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print_scoreboard(summary)
    print(f"\n[SAVED] Multi-seed summary -> {summary_path}")


if __name__ == "__main__":
    main()
