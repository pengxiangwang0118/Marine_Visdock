"""Cross-platform parallel multi-seed training runner (Linux GCP & Windows local).

Features:
  - Clean named presets (baseline4, cloud_ab_aux, short_diag_fix, full_paper6) + custom --methods/--seeds;
  - True parallel execution via ThreadPoolExecutor over isolated subprocesses (--max-parallel N);
  - Automatic OMP/MKL/OPENBLAS/TORCH_NUM_THREADS=1 under parallel mode to eliminate CPU oversubscription;
  - Resumable: automatically skips runs with existing train_summary.json + last_actor.pt;
  - Built-in NaN/Inf early abort, live JSON ledger (status.json), and accurate health cards;
  - --dry-run validates EVERY generated CLI command against scripts/train_ppo.py's argparse parser.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train_ppo.py"

# Exact canonical seed=42 base hyperparameters (4,915,200 steps = 800 updates x 12 envs x 512 steps)
COMMON_BASE: list[str] = [
    "--num-steps", "512",
    "--num-minibatches", "16",
    "--update-epochs", "10",
    "--stages", "calm_easy,wave_mild,wave_moderate,wave_mixed",
    "--promote-sr", "0.75",
    "--promote-min-eps", "40",
    "--sensor-noise",
    "--lr", "3e-4",
    "--min-lr", "3e-5",
    "--lr-decay-after-final-stage",
    "--critic-lr-ratio", "1.0",
    "--gamma", "0.995",
    "--ent-coef", "0.001",
    "--ent-coef-end", "0.0",
    "--target-kl", "0.025",
    "--action-mean-bound-coef", "0.005",
    "--hidden-dims", "256,256",
    "--critic-hidden-dims", "512,256,128",
    "--activation", "tanh",
    "--huber-vloss",
    "--huber-beta", "1.0",
    "--normalize-returns",
    "--init-log-std", "-0.55",
    "--val-interval", "40",
    "--val-min-progress", "0.50",
]

DR_FLAGS: list[str] = [
    "--domain-rand",
    "--stage-dr-scales", "0.50,0.75,1.0,1.0",
]

RES_CRITIC_FLAGS: list[str] = [
    "--privileged-critic",
    "--privileged-obs-mode", "v2",
    "--critic-arch", "residual",
    "--priv-warmup-stage", "wave_moderate",
    "--priv-warmup-updates", "20",
]

AUX_PURE6_CONST: list[str] = [
    "--aux-mode", "implicit",
    "--aux-target-mode", "pure6",
    "--aux-est-coef", "0.05",
    "--aux-sync-priv-gate",
]

AUX_PURE6_DECAY0: list[str] = [
    *AUX_PURE6_CONST,
    "--aux-decay-end-scale", "0.0",
]

# Canonical method registry (keys match docs/PAPER_STYLE_GUIDE.md + cloud A/B candidates)
METHOD_REGISTRY: dict[str, tuple[str, list[str]]] = {
    "ppo_standard": (
        "PPO (Standard)",
        ["--history-len", "8", *DR_FLAGS],
    ),
    "ap_ppo": (
        "AP-PPO",
        ["--history-len", "8", *DR_FLAGS, *RES_CRITIC_FLAGS, *AUX_PURE6_CONST],
    ),
    "ap_ppo_aux_decay0": (
        "AP-PPO (Aux Cosine->0)",
        ["--history-len", "8", *DR_FLAGS, *RES_CRITIC_FLAGS, *AUX_PURE6_DECAY0],
    ),
    "ap_ppo_wo_aux": (
        "AP-PPO (w/o Aux)",
        ["--history-len", "8", *DR_FLAGS, *RES_CRITIC_FLAGS],
    ),
    "ap_ppo_wo_hist": (
        "AP-PPO (w/o Hist.)",
        ["--history-len", "1", *DR_FLAGS, *RES_CRITIC_FLAGS, *AUX_PURE6_CONST],
    ),
    "ap_ppo_wo_dr": (
        "AP-PPO (w/o DR)",
        ["--history-len", "8", *RES_CRITIC_FLAGS, *AUX_PURE6_CONST],
    ),
    "ap_ppo_wo_aux_wo_dr": (
        "AP-PPO (w/o Aux, w/o DR)",
        ["--history-len", "8", *RES_CRITIC_FLAGS],
    ),
    "ap_ppo_wo_aux_wo_hist": (
        "AP-PPO (w/o Aux, w/o Hist.)",
        ["--history-len", "1", *DR_FLAGS, *RES_CRITIC_FLAGS],
    ),
}

PRESETS: dict[str, dict[str, Any]] = {
    "baseline4": {
        "methods": ["ap_ppo", "ppo_standard", "ap_ppo_wo_aux", "ap_ppo_wo_dr"],
        "default_timesteps": 4_915_200,
        "description": "4 core methods matching seed=42/43 suite.",
    },
    "cloud_ab_aux": {
        "methods": ["ppo_standard", "ap_ppo_wo_aux", "ap_ppo_aux_decay0"],
        "default_timesteps": 4_915_200,
        "description": "Fast cloud A/B arbitration: Standard vs Pure Residual vs Cosine-Decaying Aux.",
    },
    "pure_residual4": {
        "methods": ["ppo_standard", "ap_ppo_wo_aux", "ap_ppo_wo_aux_wo_hist", "ap_ppo_wo_aux_wo_dr"],
        "default_timesteps": 4_915_200,
        "description": "Plan A suite: clean Residual Asymmetric Privileged PPO (no aux head) + full ablations.",
    },
    "short_diag_fix": {
        "methods": ["ap_ppo_wo_aux", "ppo_standard"],
        "default_timesteps": 1_536_000,  # 250 updates (~15-20 min) to verify stalled seeds pass into wave_mixed
        "description": "250-update short diagnostic probe on stalled seeds (e.g. --seeds 41,44).",
    },
    "full_paper6": {
        "methods": ["ppo_standard", "ap_ppo", "ap_ppo_wo_aux", "ap_ppo_wo_hist", "ap_ppo_wo_dr"],
        "default_timesteps": 4_915_200,
        "description": "All 5 wave/ablation RL methods.",
    },
}

RE_UPD = re.compile(
    r"\[Upd\s+(\d+)/(\d+)\s*\|\s*step\s+(\d+)\s*\|\s*(\S+)\s*\].*?"
    r"vloss=\s*([0-9eE.+\-]+).*?ev=\s*([0-9eE.+\-]+).*?ep=\s*(\d+)\)"
)
RE_NAN = re.compile(r"(?:=|\s)(?:nan|[-+]?inf)(?:\b|\s|$|,|\))", re.IGNORECASE)
MILESTONE_UPDS = {1, 25, 50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 800}

_PRINT_LOCK = threading.Lock()
_STATUS_LOCK = threading.Lock()


def _safe_print(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def _extract_health_card(summary_path: Path, run_id: str, label: str) -> dict[str, Any]:
    if not summary_path.exists():
        return {"run_id": run_id, "label": label, "status": "missing_summary"}
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    hist = data.get("history", [])
    val_hist = data.get("val_history", [])
    trans: list[str] = []
    prev_stage = None
    for h in hist:
        st = h.get("stage")
        if prev_stage is not None and st != prev_stage:
            step_val = int(h.get("global_step", h.get("step", 0)))
            trans.append(f"{st}@u{h.get('update')}({step_val // 1000}k)")
        prev_stage = st
    mixed = [h for h in hist if h.get("stage") == "wave_mixed"]
    moderate = [h for h in hist if h.get("stage") == "wave_moderate"]
    tail = hist[-100:] if len(hist) >= 100 else hist
    kl_stop_rate = (
        sum(1 for h in mixed if h.get("kl_stopped")) / len(mixed) * 100.0 if mixed else None
    )
    mean_ep = (
        sum(float(h.get("epochs_run", 0)) for h in mixed) / len(mixed) if mixed else None
    )
    mod_kl_rate = (
        sum(1 for h in moderate if h.get("kl_stopped")) / len(moderate) * 100.0 if moderate else None
    )
    mod_mean_ep = (
        sum(float(h.get("epochs_run", 0)) for h in moderate) / len(moderate) if moderate else None
    )
    all_kl_rate = (
        sum(1 for h in hist if h.get("kl_stopped")) / len(hist) * 100.0 if hist else 0.0
    )
    all_mean_ep = (
        sum(float(h.get("epochs_run", 0)) for h in hist) / len(hist) if hist else 0.0
    )
    u20_80_dists = [
        float(h["terminal_dist_m"])
        for h in hist
        if 20 <= int(h.get("update", 0)) <= 80 and h.get("terminal_dist_m") is not None
    ]
    u20_80_med_dist = float(statistics.median(u20_80_dists)) if u20_80_dists else None
    mean_vloss = sum(float(h.get("v_loss", 0)) for h in tail) / len(tail) if tail else 0.0
    mean_ev = sum(float(h.get("explained_var", 0)) for h in tail) / len(tail) if tail else 0.0
    end_std = float(hist[-1].get("action_std", 0.0)) if hist else 0.0
    best_vals = [h for h in val_hist if h.get("is_best")]
    best_val_sr = float(best_vals[-1].get("val_success_rate", 0.0)) * 100.0 if best_vals else None
    best_val_upd = int(best_vals[-1].get("update", 0)) if best_vals else None
    last_val_sr = float(val_hist[-1].get("val_success_rate", 0.0)) * 100.0 if val_hist else None
    elapsed_m = float(data.get("elapsed_s", 0.0)) / 60.0

    return {
        "run_id": run_id,
        "label": label,
        "elapsed_min": round(elapsed_m, 2),
        "final_stage": data.get("final_stage"),
        "final_train_sr_pct": round(float(data.get("final_success_rate", 0.0)) * 100.0, 2),
        "transitions": trans,
        "wave_mixed_upds": len(mixed),
        "kl_stopped_pct": round(kl_stop_rate, 1) if kl_stop_rate is not None else None,
        "mean_epochs": round(mean_ep, 2) if mean_ep is not None else None,
        "moderate_kl_stopped_pct": round(mod_kl_rate, 1) if mod_kl_rate is not None else None,
        "moderate_mean_epochs": round(mod_mean_ep, 2) if mod_mean_ep is not None else None,
        "all_kl_stopped_pct": round(all_kl_rate, 1),
        "all_mean_epochs": round(all_mean_ep, 2),
        "u20_80_median_dist_m": round(u20_80_med_dist, 3) if u20_80_med_dist is not None else None,
        "tail100_vloss": round(mean_vloss, 4),
        "tail100_ev": round(mean_ev, 3),
        "end_action_std": round(end_std, 3),
        "best_val56_pct": round(best_val_sr, 1) if best_val_sr is not None else None,
        "best_val56_upd": best_val_upd,
        "last_val56_pct": round(last_val_sr, 1) if last_val_sr is not None else None,
    }


def _save_status(status_path: Path, status: dict[str, Any]) -> None:
    with _STATUS_LOCK:
        status["updated_at"] = datetime.now().isoformat(timespec="seconds")
        status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(status_path)


def _build_cmd(
    *,
    python_exe: str,
    run_id: str,
    save_dir: Path,
    seed: int,
    method_flags: list[str],
    total_timesteps: int,
    num_envs: int,
    device: str,
    extra_args: list[str],
) -> list[str]:
    return [
        python_exe,
        "-u",
        str(TRAIN_SCRIPT),
        "--exp-name", run_id,
        "--save-dir", str(save_dir),
        "--seed", str(seed),
        "--device", device,
        "--num-envs", str(num_envs),
        "--total-timesteps", str(total_timesteps),
        *COMMON_BASE,
        *method_flags,
        *extra_args,
    ]


def _validate_cmds_with_parser(jobs: list[dict[str, Any]]) -> None:
    """Validate every generated command strictly against train_ppo CLI, reward allowlist, and PPOConfig."""
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    import train_ppo  # type: ignore
    from marine_visdock.algos import PPOConfig
    from marine_visdock.envs.berthing_env import parse_reward_overrides

    orig_argv = list(sys.argv)
    try:
        for job in jobs:
            argv = job["cmd"][3:]  # drop [python, -u, train_ppo.py]
            sys.argv = ["train_ppo.py", *argv]
            args = train_ppo.parse_args()
            assert args.seed == job["seed"]
            assert args.total_timesteps == job["total_timesteps"]
            # Also validate reward allowlist & PPOConfig bounds so --dry-run catches invalid params upfront
            parse_reward_overrides(profiles=args.reward_profile, params=args.reward_param)
            stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
            stage_dr_scales = tuple(
                float(s.strip()) for s in args.stage_dr_scales.split(",") if s.strip()
            )
            PPOConfig(
                exp_name=args.exp_name,
                seed=args.seed,
                device=args.device,
                total_timesteps=args.total_timesteps,
                num_envs=args.num_envs,
                num_steps=args.num_steps,
                num_minibatches=args.num_minibatches,
                update_epochs=args.update_epochs,
                use_privileged_critic=args.privileged_critic or args.oracle_actor,
                oracle_actor=args.oracle_actor,
                priv_warmup_stage=args.priv_warmup_stage.strip(),
                priv_warmup_updates=args.priv_warmup_updates,
                priv_static_noise_std=args.priv_static_noise_std,
                priv_static_dropout=args.priv_static_dropout,
                aux_est_coef=args.aux_est_coef,
                aux_mode=args.aux_mode,
                est_lr_ratio=args.est_lr_ratio,
                aux_est_warmup_stage=args.aux_est_warmup_stage.strip(),
                aux_est_warmup_scale=args.aux_est_warmup_scale,
                aux_sync_priv_gate=args.aux_sync_priv_gate,
                aux_decay_end_scale=args.aux_decay_end_scale,
                curriculum_stages=stages,
                stage_dr_scales=stage_dr_scales,
                promote_success_rate=args.promote_sr,
                promote_min_episodes=args.promote_min_eps,
                val_interval_updates=args.val_interval,
                val_min_progress=args.val_min_progress,
                learning_rate=args.lr,
                min_learning_rate=args.min_lr,
                lr_decay_after_final_stage=args.lr_decay_after_final_stage,
                critic_lr_ratio=args.critic_lr_ratio,
                gamma=args.gamma,
                ent_coef=args.ent_coef,
                ent_coef_end=args.ent_coef_end,
                target_kl=None if args.target_kl <= 0.0 else float(args.target_kl),
                action_mean_bound_coef=args.action_mean_bound_coef,
                critic_arch=args.critic_arch,
                activation=args.activation,
                use_layer_norm=args.layer_norm,
                use_obs_norm=args.obs_norm,
                use_huber_vloss=args.huber_vloss,
                huber_beta=args.huber_beta,
                normalize_returns=args.normalize_returns,
                init_log_std=args.init_log_std,
                pre_final_min_std=args.pre_final_min_std,
                timeout_credit_mode=args.timeout_credit_mode,
                skip_val_ineligible=bool(args.skip_val_ineligible),
            )
    finally:
        sys.argv = orig_argv


def _run_job(
    job: dict[str, Any],
    *,
    status_path: Path,
    status: dict[str, Any],
    pin_single_thread: bool,
) -> tuple[str, bool]:
    run_id = job["run_id"]
    label = job["label"]
    save_dir: Path = job["save_dir"]
    summary_path = save_dir / "train_summary.json"
    actor_path = save_dir / "last_actor.pt"

    if summary_path.exists() and actor_path.exists():
        card = _extract_health_card(summary_path, run_id, label)
        _safe_print(f"[SKIP] {run_id} ({label}): already completed (stage={card.get('final_stage')}).")
        with _STATUS_LOCK:
            status["runs"][run_id] = {"status": "completed_skipped", "seed": job["seed"], "method": job["method"], "health": card}
        _save_status(status_path, status)
        return run_id, True

    save_dir.mkdir(parents=True, exist_ok=True)
    log_path = save_dir / "train.log"

    env = os.environ.copy()
    if pin_single_thread:
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["TORCH_NUM_THREADS"] = "1"
    if sys.platform.startswith("linux") and not env.get("DISPLAY"):
        env.setdefault("MUJOCO_GL", "osmesa")

    _safe_print(f"[START] {run_id} ({label}, seed={job['seed']}) -> {save_dir}")
    with _STATUS_LOCK:
        status["runs"][run_id] = {
            "status": "running",
            "seed": job["seed"],
            "method": job["method"],
            "label": label,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "log_path": str(log_path),
        }
    _save_status(status_path, status)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        job["cmd"],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None

    abort_reason: str | None = None
    warned_slow = False

    with log_path.open("w", encoding="utf-8") as lf:
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            line_s = line.rstrip("\r\n")

            if RE_NAN.search(line_s):
                abort_reason = f"NaN/Inf detected: {line_s}"
                _safe_print(f"[ABORT] {run_id}: {abort_reason}")
                proc.terminate()
                break

            m = RE_UPD.search(line_s)
            if m:
                upd = int(m.group(1))
                stage = m.group(4)
                if upd in MILESTONE_UPDS:
                    _safe_print(f"[{run_id}] {line_s}")
                if (not warned_slow) and upd >= 250 and stage != "wave_mixed":
                    _safe_print(f"[WARN] {run_id}: still at stage '{stage}' at Upd {upd}")
                    warned_slow = True
            elif (
                "Curriculum promoted" in line_s
                or "Curriculum Promoted" in line_s
                or "[Val@" in line_s
                or "[DONE]" in line_s
                or "Traceback" in line_s
            ):
                _safe_print(f"[{run_id}] {line_s}")

    try:
        rc = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = proc.wait()

    dt_min = (time.perf_counter() - t0) / 60.0
    if abort_reason is not None or rc != 0 or not actor_path.exists():
        err = abort_reason or f"exit_code={rc}, actor_exists={actor_path.exists()}"
        _safe_print(f"[FAILED] {run_id} ({dt_min:.1f} min): {err}")
        with _STATUS_LOCK:
            status["runs"][run_id].update(
                {
                    "status": "failed",
                    "error": err,
                    "elapsed_min": round(dt_min, 2),
                    "finished_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
        _save_status(status_path, status)
        return run_id, False

    card = _extract_health_card(summary_path, run_id, label)
    _safe_print(
        f"[DONE] {run_id} ({dt_min:.1f} min) | stage={card['final_stage']} | "
        f"val56 best={card['best_val56_pct']}% last={card['last_val56_pct']}% | "
        f"vloss={card['tail100_vloss']} EV={card['tail100_ev']} | trans={card['transitions']}"
    )
    with _STATUS_LOCK:
        status["runs"][run_id].update(
            {
                "status": "completed",
                "elapsed_min": round(dt_min, 2),
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "health": card,
            }
        )
    _save_status(status_path, status)
    return run_id, True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Parallel multi-seed trainer for Marine_Visdock (GCP / local).")
    p.add_argument("--preset", type=str, default="cloud_ab_aux", choices=sorted(PRESETS.keys()))
    p.add_argument("--methods", type=str, default="", help="Optional comma-separated override of preset methods.")
    p.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated random seeds.")
    p.add_argument("--max-parallel", type=int, default=1, help="Concurrent training jobs (set ~vCPUs/14 on GCP).")
    p.add_argument("--num-envs", type=int, default=12, help="AsyncVectorEnv workers per training job.")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--total-timesteps", type=int, default=0, help="0 = use preset default.")
    p.add_argument("--out-root", type=str, default="runs/retrain_gcp", help="Output root directory.")
    p.add_argument("--extra-args", type=str, default="", help="Optional extra flags forwarded to train_ppo.py.")
    p.add_argument("--dry-run", action="store_true", help="Validate all CLI commands and print plan without running.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    preset = PRESETS[args.preset]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()] if args.methods.strip() else list(preset["methods"])
    unknown = [m for m in methods if m not in METHOD_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown methods {unknown}. Valid choices: {sorted(METHOD_REGISTRY.keys())}")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    total_ts = int(args.total_timesteps) if args.total_timesteps > 0 else int(preset["default_timesteps"])
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = PROJECT_ROOT / out_root
    extra_args = shlex.split(args.extra_args) if args.extra_args.strip() else []
    python_exe = sys.executable

    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        for mk in methods:
            label, mflags = METHOD_REGISTRY[mk]
            run_id = f"seed{seed}_{mk}"
            save_dir = out_root / f"seed{seed}" / mk
            cmd = _build_cmd(
                python_exe=python_exe,
                run_id=run_id,
                save_dir=save_dir,
                seed=seed,
                method_flags=mflags,
                total_timesteps=total_ts,
                num_envs=args.num_envs,
                device=args.device,
                extra_args=extra_args,
            )
            jobs.append(
                {
                    "run_id": run_id,
                    "seed": seed,
                    "method": mk,
                    "label": label,
                    "save_dir": save_dir,
                    "total_timesteps": total_ts,
                    "cmd": cmd,
                }
            )

    _validate_cmds_with_parser(jobs)
    _safe_print(
        f"[PLAN] Preset={args.preset} ({preset['description']})\n"
        f"  Jobs        : {len(jobs)} ({len(seeds)} seeds x {len(methods)} methods)\n"
        f"  Timesteps   : {total_ts:,} | num_envs={args.num_envs} | device={args.device} | max_parallel={args.max_parallel}\n"
        f"  Output root : {out_root}"
    )
    if extra_args:
        _safe_print(f"  Extra args  : {' '.join(extra_args)}")

    if args.dry_run:
        for i, job in enumerate(jobs, start=1):
            _safe_print(f"  [{i:02d}/{len(jobs):02d}] {job['run_id']:28s} -> {job['save_dir']}")
        _safe_print(f"[DRY-RUN OK] All {len(jobs)} commands passed train_ppo.py CLI validation.")
        return

    status_path = out_root / "status.json"
    status: dict[str, Any] = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "preset": args.preset,
        "seeds": seeds,
        "methods": methods,
        "total_timesteps": total_ts,
        "max_parallel": args.max_parallel,
        "device": args.device,
        "total_jobs": len(jobs),
        "runs": {},
    }
    _save_status(status_path, status)

    t_all = time.perf_counter()
    pin_single = args.max_parallel > 1 or args.device == "cpu"
    failures: list[str] = []

    with ThreadPoolExecutor(max_workers=max(1, args.max_parallel)) as pool:
        futs = [
            pool.submit(_run_job, job, status_path=status_path, status=status, pin_single_thread=pin_single)
            for job in jobs
        ]
        for fut in as_completed(futs):
            run_id, ok = fut.result()
            if not ok:
                failures.append(run_id)

    elapsed_h = (time.perf_counter() - t_all) / 3600.0
    with _STATUS_LOCK:
        status["finished_at"] = datetime.now().isoformat(timespec="seconds")
        status["total_elapsed_hours"] = round(elapsed_h, 2)
        status["failures"] = sorted(failures)
    _save_status(status_path, status)

    if failures:
        _safe_print(f"\n[FINISHED WITH FAILURES] Failed ({len(failures)}/{len(jobs)}): {sorted(failures)} | Elapsed: {elapsed_h:.2f} h")
        raise SystemExit(1)
    _safe_print(f"\n[ALL {len(jobs)} JOBS COMPLETED] Total elapsed: {elapsed_h:.2f} h | Status: {status_path}")


if __name__ == "__main__":
    main()
