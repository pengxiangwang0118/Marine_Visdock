"""6-DOF 无人船自主靠泊 PPO 训练启动脚本（支持静水基线、多海况波浪与非对称特权训练）。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any
from marine_visdock.envs import USVBerthingEnv
from marine_visdock.envs.berthing_env import VALID_REWARD_PROFILES, parse_reward_overrides


class BerthingEnvFactory:
    """顶层可序列化环境构造器（适配 Windows spawn 多进程 AsyncVectorEnv）。"""

    def __init__(
        self,
        history_len: int = 1,
        history_lags: tuple[int, ...] | None = None,
        domain_rand: bool = False,
        sensor_noise: bool = False,
        sea_state: str | None = None,
        env_cfg_path: str | None = None,
        privileged_obs_mode: str = "v1",
        aux_target_mode: str = "default",
        reward_overrides: dict[str, Any] | None = None,
    ) -> None:
        self.history_len = int(history_len)
        self.history_lags = tuple(int(x) for x in history_lags) if history_lags is not None else None
        self.domain_rand = bool(domain_rand)
        self.sensor_noise = bool(sensor_noise)
        self.sea_state = sea_state
        self.env_cfg_path = env_cfg_path
        self.privileged_obs_mode = str(privileged_obs_mode)
        self.aux_target_mode = str(aux_target_mode)
        self.reward_overrides = dict(reward_overrides) if reward_overrides is not None else None

    def __call__(self, rank: int, stage: str) -> USVBerthingEnv:
        del rank
        return USVBerthingEnv(
            curriculum_stage=stage,
            env_cfg_path=Path(self.env_cfg_path) if self.env_cfg_path else None,
            sea_state=self.sea_state,
            history_len=None if self.history_lags is not None else self.history_len,
            history_lags=self.history_lags,
            domain_randomization=self.domain_rand,
            sensor_noise=self.sensor_noise,
            privileged_obs_mode=self.privileged_obs_mode,
            aux_target_mode=self.aux_target_mode,
            reward_overrides=self.reward_overrides,
        )


def _parse_int_tuple(spec: str) -> tuple[int, ...]:
    return tuple(int(s.strip()) for s in spec.split(",") if s.strip())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 6-DOF USV autonomous berthing PPO policy.")
    p.add_argument("--exp-name", type=str, default="calm_ppo_baseline")
    p.add_argument("--save-dir", type=str, default="runs/models/exp_run")
    p.add_argument("--total-timesteps", type=int, default=491_520)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=512)
    p.add_argument("--num-minibatches", type=int, default=16)
    p.add_argument("--update-epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--stages", type=str, default="calm_easy,calm_std")
    p.add_argument("--sea-state", type=str, default="", help="可选：强制覆写所有阶段海况")
    p.add_argument("--promote-sr", type=float, default=0.80)
    p.add_argument("--promote-min-eps", type=int, default=40)
    p.add_argument("--history-len", type=int, default=1)
    p.add_argument(
        "--history-lags",
        type=str,
        default="",
        help="可选：多尺度非均匀帧延迟列表，如 0,1,2,5,10,20,40,70（默认按 history-len 连续采样）",
    )
    p.add_argument("--domain-rand", action="store_true")
    p.add_argument("--stage-dr-scales", type=str, default="", help="可选：与 --stages 一一对应的 DR 强度列表，如 0.25,0.55,0.85,1.0")
    p.add_argument("--sensor-noise", action="store_true")
    p.add_argument("--privileged-critic", action="store_true")
    p.add_argument(
        "--privileged-obs-mode",
        type=str,
        default="v1",
        choices=("v1", "v2"),
        help="特权底牌版本：v1=旧12D，v2=重构35D船体系无跳变纯净真值",
    )
    p.add_argument("--oracle-actor", action="store_true", help="内部上界探针：Actor 与 Critic 均读取特权真值（不可部署）")
    p.add_argument("--priv-warmup-stage", type=str, default="", help="可选：进入该课程阶段前对 Critic 屏蔽特权通道，进入后平滑放开")
    p.add_argument("--priv-warmup-updates", type=int, default=0, help="可选：进入 priv-warmup-stage 后从 0 线性放开到 1 的更新轮数")
    p.add_argument("--priv-static-noise-std", type=float, default=0.0, help="可选：训练期对 Critic 静态船体底牌注入的高斯抖动标准差")
    p.add_argument("--priv-static-dropout", type=float, default=0.0, help="可选：训练期对 Critic 静态船体底牌的随机通道遮罩比例")
    p.add_argument("--aux-est-coef", type=float, default=0.0, help="可选：训练期 Actor 辅助物理估计权重（0 关闭；implicit 导出剥离，explicit 导出纯常规观测估计子网）")
    p.add_argument(
        "--aux-mode",
        type=str,
        default="implicit",
        choices=("implicit", "explicit"),
        help="物理估计形态：implicit=挂在末层隐特征且部署剥离；explicit=独立纯常规观测估计子网并 stop_grad 拼给策略（零特权部署）",
    )
    p.add_argument(
        "--aux-target-mode",
        type=str,
        default="default",
        choices=("default", "pure6", "pure9"),
        help="物理估计监督目标集：default=原6维，pure6=净化6维(海流+质量+推力增益+左右真实推力)，pure9=pure6+去噪速度(u,v,r)",
    )
    p.add_argument("--est-lr-ratio", type=float, default=0.5, help="explicit 显式常规观测估计子网相对 Actor LR 的学习率倍率")
    p.add_argument("--aux-est-warmup-stage", type=str, default="", help="可选：辅助物理估计头开始低权重热身的课程阶段（默认空字符串表示全程全权重，与 PPOConfig 一致）")
    p.add_argument("--aux-est-warmup-scale", type=float, default=0.25, help="可选：热身阶段内辅助估计头权重倍率（进入下一阶段后恢复 1.0）")
    p.add_argument(
        "--aux-sync-priv-gate",
        action="store_true",
        help="可选：令辅助物理估计头权重倍率与 Critic priv_gate 完全同步（静水/微浪为 0，进中浪后平滑线性爬坡到 1）",
    )
    p.add_argument(
        "--aux-decay-end-scale",
        type=float,
        default=1.0,
        help="可选：implicit 辅助损失在最终阶段随训练进度平滑余弦退火的终值倍率（1.0 不退火，如 0.15 表示末期退火至 15%）",
    )
    p.add_argument("--sync-vec", action="store_true")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--lr-decay-after-final-stage", action="store_true", help="进入最终阶段后再线性衰减 LR 与熵系数")
    p.add_argument("--critic-lr-ratio", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--ent-coef-end", type=float, default=None, help="可选：熵系数线性退火终值（如 0.0）")
    p.add_argument("--target-kl", type=float, default=0.03, help="整轮 epoch 均值 KL 早停阈值（<=0 关闭）")
    p.add_argument("--action-mean-bound-coef", type=float, default=0.0, help="轻量动作均值超 [-1,1] 二次正则系数")
    p.add_argument("--hidden-dims", type=str, default="256,256")
    p.add_argument("--critic-hidden-dims", type=str, default="", help="可选：独立 Critic 隐层宽度，如 512,256,128")
    p.add_argument(
        "--critic-arch",
        type=str,
        default="concat",
        choices=("concat", "dual", "residual"),
        help="Critic 结构：concat=直接拼接，dual=双路独立编码融合，residual=对称主路+零初始化特权残差",
    )
    p.add_argument("--activation", type=str, default="tanh", choices=("tanh", "silu", "elu"))
    p.add_argument("--layer-norm", action="store_true")
    p.add_argument("--obs-norm", action="store_true")
    p.add_argument("--huber-vloss", action="store_true")
    p.add_argument("--huber-beta", type=float, default=1.0)
    p.add_argument("--normalize-returns", action="store_true")
    p.add_argument("--init-log-std", type=float, default=-0.55)
    p.add_argument(
        "--pre-final-min-std",
        type=float,
        default=0.0,
        help="可选：进入最终课程阶段前的动作探索标准差下界（0 关闭；建议 0.25，防前期探索过早收窄触发 KL 刹车瘫痪）",
    )
    p.add_argument(
        "--reward-profile",
        action="append",
        choices=VALID_REWARD_PROFILES,
        default=None,
        help="可选（可重复）：启用默认关闭的奖励塑形开关 R1/R2/R3/R4/R6（仅作用于训练环境，不影响物理/判据/基线验证）",
    )
    p.add_argument(
        "--reward-param",
        action="append",
        default=None,
        help="可选（可重复）：覆写白名单奖励塑形参数，格式 key=value（如 r1.k=1.0）",
    )
    p.add_argument(
        "--timeout-credit-mode",
        type=str,
        default="bootstrap",
        choices=("bootstrap", "finite"),
        help="35s 硬截止超时信用模式：bootstrap=原自举（默认），finite=R5有限期截止不自举",
    )
    p.add_argument(
        "--skip-val-ineligible",
        action="store_true",
        help="可选：跳过无选模资格的早期 warmup Val56（保留全部有资格验证点与末轮验证，零 RNG 影响）",
    )
    p.add_argument("--val-interval", type=int, default=0, help="可选：固定多海况验证集评估间隔（updates，0 表示沿用训练滑窗）")
    p.add_argument("--val-min-progress", type=float, default=0.50, help="固定验证集允许锁定 best_actor.pt 的最小训练进度比例（默认 0.50）")
    p.add_argument("--val-counts", type=str, default="", help="可选：自定义固定验证集各海况局数，如 calm:6,mild:10,moderate:20,rough:20")
    p.add_argument("--env-cfg", type=str, default="", help="可选：自定义环境 YAML 配置路径（默认 configs/berthing_env.yaml）")
    p.add_argument("--resume-from", type=str, default="")
    return p.parse_args()


def main() -> None:
    torch_threads_raw = os.environ.get("TORCH_NUM_THREADS", "").strip()
    if torch_threads_raw:
        try:
            n_threads = int(torch_threads_raw)
        except ValueError:
            n_threads = 0
        if n_threads > 0:
            import torch

            torch.set_num_threads(n_threads)
            try:
                torch.set_num_interop_threads(1 if n_threads == 1 else min(n_threads, 4))
            except RuntimeError:
                pass

    from marine_visdock.algos import PPOConfig, train_ppo

    args = parse_args()
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    stage_dr_scales = tuple(
        float(s.strip()) for s in args.stage_dr_scales.split(",") if s.strip()
    )
    history_lags = _parse_int_tuple(args.history_lags) if args.history_lags.strip() else None
    hidden_dims = _parse_int_tuple(args.hidden_dims)
    critic_hidden_dims = (
        _parse_int_tuple(args.critic_hidden_dims) if args.critic_hidden_dims.strip() else None
    )
    target_kl = None if args.target_kl <= 0.0 else float(args.target_kl)
    val_seed_base = 90000
    val_sea_state_counts: tuple[tuple[str, int], ...] | None = None
    if args.val_counts.strip():
        parsed_counts: list[tuple[str, int]] = []
        for item in args.val_counts.split(","):
            item = item.strip()
            if not item:
                continue
            sea_k, cnt_s = item.split(":", 1)
            parsed_counts.append((sea_k.strip(), int(cnt_s.strip())))
        val_sea_state_counts = tuple(parsed_counts)

    cfg_kwargs: dict[str, object] = {}
    if val_sea_state_counts is not None:
        cfg_kwargs["val_sea_state_counts"] = val_sea_state_counts

    reward_overrides = parse_reward_overrides(
        profiles=args.reward_profile,
        params=args.reward_param,
    )
    # 若启用了 R1 且用户未显式覆写 r1.gamma，则自动对齐训练的 --gamma 以保证 PBRS 与 R5 严格一致
    if reward_overrides is not None and reward_overrides.get("r1.enabled"):
        has_explicit_r1_gamma = any(
            str(item).split("=", 1)[0].strip() == "r1.gamma"
            for item in (args.reward_param or ())
        )
        if not has_explicit_r1_gamma:
            reward_overrides["r1.gamma"] = float(args.gamma)
    active_reward_profiles = (
        [p for p in VALID_REWARD_PROFILES if reward_overrides.get(f"{p.lower()}.enabled")]
        if reward_overrides is not None
        else []
    )

    cfg = PPOConfig(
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
        val_seed_base=val_seed_base,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        lr_decay_after_final_stage=args.lr_decay_after_final_stage,
        critic_lr_ratio=args.critic_lr_ratio,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        ent_coef_end=args.ent_coef_end,
        target_kl=target_kl,
        action_mean_bound_coef=args.action_mean_bound_coef,
        hidden_dims=hidden_dims,
        critic_hidden_dims=critic_hidden_dims,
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
        resume_from=args.resume_from,
        save_dir=str(Path(args.save_dir)),
        **cfg_kwargs,
        extra_meta={
            "history_len": len(history_lags) if history_lags is not None else int(args.history_len),
            "history_lags": (
                list(history_lags) if history_lags is not None else list(range(int(args.history_len)))
            ),
            "single_obs_dim": 17,
            "include_ideal_thrust_obs": False,
            "domain_randomization": bool(args.domain_rand),
            "stage_dr_scales": list(stage_dr_scales),
            "sensor_noise": bool(args.sensor_noise),
            "sea_state_override": args.sea_state if args.sea_state else None,
            "gamma": float(args.gamma),
            "ent_coef": float(args.ent_coef),
            "ent_coef_end": args.ent_coef_end,
            "critic_lr_ratio": float(args.critic_lr_ratio),
            "target_kl": target_kl,
            "action_mean_bound_coef": float(args.action_mean_bound_coef),
            "lr_decay_after_final_stage": bool(args.lr_decay_after_final_stage),
            "stages": list(stages),
            "seed": int(args.seed),
            "val_interval_updates": int(args.val_interval),
            "val_min_progress": float(args.val_min_progress),
            "val_seed_base": int(val_seed_base),
            "env_cfg": args.env_cfg if args.env_cfg else "configs/berthing_env.yaml",
            "priv_warmup_stage": args.priv_warmup_stage.strip() or None,
            "priv_warmup_updates": int(args.priv_warmup_updates),
            "priv_static_noise_std": float(args.priv_static_noise_std),
            "priv_static_dropout": float(args.priv_static_dropout),
            "privileged_obs_mode": args.privileged_obs_mode,
            "critic_arch": args.critic_arch,
            "aux_est_coef": float(args.aux_est_coef),
            "aux_mode": args.aux_mode,
            "aux_target_mode": args.aux_target_mode,
            "est_lr_ratio": float(args.est_lr_ratio),
            "aux_est_warmup_stage": (
                args.aux_est_warmup_stage.strip()
                if (args.aux_est_coef > 0.0 and args.aux_mode == "implicit" and not args.aux_sync_priv_gate)
                else None
            ),
            "aux_est_warmup_scale": float(args.aux_est_warmup_scale),
            "aux_sync_priv_gate": bool(args.aux_sync_priv_gate),
            "aux_decay_end_scale": float(args.aux_decay_end_scale),
            "pre_final_min_std": float(args.pre_final_min_std),
            "reward_profiles": active_reward_profiles,
            "reward_overrides": reward_overrides,
            "timeout_credit_mode": str(args.timeout_credit_mode),
            "skip_val_ineligible": bool(args.skip_val_ineligible),
        },
    )

    factory = BerthingEnvFactory(
        history_len=args.history_len,
        history_lags=history_lags,
        domain_rand=args.domain_rand,
        sensor_noise=args.sensor_noise,
        sea_state=args.sea_state if args.sea_state else None,
        env_cfg_path=args.env_cfg if args.env_cfg else None,
        privileged_obs_mode=args.privileged_obs_mode,
        aux_target_mode=args.aux_target_mode,
        reward_overrides=reward_overrides,
    )
    # Val56 始终使用同观测/DR/噪声的基线奖励环境，确保跨候选 val_return 与 val_score 同标度可比
    val_factory = (
        BerthingEnvFactory(
            history_len=args.history_len,
            history_lags=history_lags,
            domain_rand=args.domain_rand,
            sensor_noise=args.sensor_noise,
            sea_state=args.sea_state if args.sea_state else None,
            env_cfg_path=args.env_cfg if args.env_cfg else None,
            privileged_obs_mode=args.privileged_obs_mode,
            aux_target_mode=args.aux_target_mode,
            reward_overrides=None,
        )
        if reward_overrides is not None
        else None
    )

    summary = train_ppo(
        factory,
        cfg,
        use_async_vec=not args.sync_vec,
        verbose=True,
        val_env_factory=val_factory,
    )
    print(
        f"[DONE] elapsed={summary['elapsed_s']:.1f}s | final_stage={summary['final_stage']} | "
        f"final_sr={summary['final_success_rate']*100:.1f}% | best_actor={summary['best_actor_path']}"
    )


if __name__ == "__main__":
    main()
