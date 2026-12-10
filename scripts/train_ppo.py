"""6-DOF 无人船自主靠泊 PPO 训练启动脚本（支持静水基线与后续特权波浪训练）。"""

from __future__ import annotations

import argparse
from pathlib import Path
from marine_visdock.algos import PPOConfig, train_ppo
from marine_visdock.envs import USVBerthingEnv


class BerthingEnvFactory:
    """顶层可序列化环境构造器（适配 Windows spawn 多进程 AsyncVectorEnv）。"""

    def __init__(self, history_len: int = 1, domain_rand: bool = False) -> None:
        self.history_len = int(history_len)
        self.domain_rand = bool(domain_rand)

    def __call__(self, rank: int, stage: str) -> USVBerthingEnv:
        del rank
        return USVBerthingEnv(
            curriculum_stage=stage,
            history_len=self.history_len,
            domain_randomization=self.domain_rand,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 6-DOF USV autonomous berthing PPO policy.")
    p.add_argument("--exp-name", type=str, default="calm_ppo_baseline")
    p.add_argument("--save-dir", type=str, default="runs/calm_ppo_baseline")
    p.add_argument("--total-timesteps", type=int, default=491_520)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--stages", type=str, default="calm_easy,calm_std")
    p.add_argument("--promote-sr", type=float, default=0.80)
    p.add_argument("--history-len", type=int, default=1)
    p.add_argument("--domain-rand", action="store_true")
    p.add_argument("--privileged-critic", action="store_true")
    p.add_argument("--sync-vec", action="store_true")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--resume-from", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    cfg = PPOConfig(
        exp_name=args.exp_name,
        seed=args.seed,
        device=args.device,
        total_timesteps=args.total_timesteps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        use_privileged_critic=args.privileged_critic,
        curriculum_stages=stages,
        promote_success_rate=args.promote_sr,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        resume_from=args.resume_from,
        save_dir=str(Path(args.save_dir)),
    )

    factory = BerthingEnvFactory(
        history_len=args.history_len,
        domain_rand=args.domain_rand,
    )

    summary = train_ppo(factory, cfg, use_async_vec=not args.sync_vec, verbose=True)
    print(
        f"[DONE] elapsed={summary['elapsed_s']:.1f}s | final_stage={summary['final_stage']} | "
        f"final_sr={summary['final_success_rate']*100:.1f}% | best_actor={summary['best_actor_path']}"
    )


if __name__ == "__main__":
    main()
