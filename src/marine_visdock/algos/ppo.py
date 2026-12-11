"""CleanRL 风格透明 PyTorch PPO 算法（原生支持对称基线与非对称特权 Critic）。

架构设计（严格对齐课题规划第 3.3 节）：
  1. Actor 策略网络（学员）：全程只读取常规船载传感器观测 `obs`（支持历史帧滑窗），
     输出双桨归一化推力指令分布；训练结束后可独立导出 `actor_only` 轻量权重部署；
  2. Critic 价值网络（教练）：
     - 对称基线模式（`privileged_dim == 0`）：只读取 `obs`；
     - 非对称特权模式（`privileged_dim > 0`）：同时读取 `[obs, privileged_obs]`，
       借助真实波浪载荷、海流与质量/阻尼偏移大幅降低估值方差；
  3. 完整支持 Gymnasium 1.x `SAME_STEP` 自动重置下的超时截断自举（truncation bootstrapping）
     与按成功率触发的课程阶段自动晋级。
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    """CleanRL 标准正交初始化，显著改善连续控制 PPO 早期稳定性。"""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int, out_std: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(layer_init(nn.Linear(prev, h), std=float(np.sqrt(2.0))))
        layers.append(nn.Tanh())
        prev = h
    layers.append(layer_init(nn.Linear(prev, out_dim), std=out_std))
    return nn.Sequential(*layers)


class StandaloneActor(nn.Module):
    """部署态独立 Actor 策略网络：不含任何 Critic 与特权通道，仅依赖常规传感器观测。"""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: tuple[int, ...] = (256, 256),
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.mean_net = _build_mlp(self.obs_dim, self.hidden_dims, self.act_dim, out_std=0.01)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean_net(obs)

    @torch.no_grad()
    def act_deterministic(self, obs_np: np.ndarray, device: torch.device | str = "cpu") -> np.ndarray:
        """实船/评估推理接口：输入单帧或批量 numpy 观测，返回裁剪至 [-1, 1] 的确定性推力指令。"""
        arr = np.asarray(obs_np, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        t = torch.as_tensor(arr, dtype=torch.float32, device=device)
        mean = torch.clamp(self.mean_net(t), -1.0, 1.0).cpu().numpy()
        return mean[0] if single else mean


class ActorCritic(nn.Module):
    """训练态 Actor-Critic 联合网络，支持对称与非对称特权两种模式。"""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        privileged_dim: int = 0,
        hidden_dims: tuple[int, ...] = (256, 256),
        init_log_std: float = -0.55,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.privileged_dim = int(privileged_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)

        self.actor = StandaloneActor(self.obs_dim, self.act_dim, self.hidden_dims)
        self.actor_logstd = nn.Parameter(
            torch.full((1, self.act_dim), float(init_log_std), dtype=torch.float32)
        )
        critic_in_dim = self.obs_dim + self.privileged_dim
        self.critic = _build_mlp(critic_in_dim, self.hidden_dims, 1, out_std=1.0)

    def _critic_input(
        self, obs: torch.Tensor, privileged_obs: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.privileged_dim <= 0:
            return obs
        if privileged_obs is None:
            raise ValueError("Asymmetric Critic requires privileged_obs when privileged_dim > 0.")
        return torch.cat([obs, privileged_obs], dim=-1)

    def get_value(
        self, obs: torch.Tensor, privileged_obs: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.critic(self._critic_input(obs, privileged_obs)).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        privileged_obs: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean = self.actor(obs)
        clamped_logstd = torch.clamp(self.actor_logstd, -2.5, 0.5)
        action_std = torch.exp(clamped_logstd).expand_as(action_mean)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        log_prob = probs.log_prob(action).sum(dim=-1)
        entropy = probs.entropy().sum(dim=-1)
        value = self.get_value(obs, privileged_obs)
        return action, log_prob, entropy, value

    def actor_checkpoint_payload(self, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """打包纯部署态 Actor 权重（彻底剥离 Critic 与特权维度）。"""
        payload: dict[str, Any] = {
            "format": "marine_visdock_actor_only_v1",
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden_dims": list(self.hidden_dims),
            "actor_state_dict": self.actor.state_dict(),
        }
        if extra_meta:
            payload["meta"] = extra_meta
        return payload


def load_standalone_actor(
    checkpoint_path: Path | str, device: torch.device | str = "cpu"
) -> tuple[StandaloneActor, dict[str, Any]]:
    """从纯 Actor 权重或完整训练权重中加载独立部署态 Actor 模型。"""
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    actor = StandaloneActor(
        obs_dim=int(ckpt["obs_dim"]),
        act_dim=int(ckpt["act_dim"]),
        hidden_dims=tuple(ckpt["hidden_dims"]),
    ).to(device)
    if "actor_state_dict" in ckpt:
        actor.load_state_dict(ckpt["actor_state_dict"])
    else:
        # 兼容从完整 ActorCritic 权重提取
        prefix = "actor."
        actor_sd = {
            k[len(prefix) :]: v
            for k, v in ckpt["model_state_dict"].items()
            if k.startswith(prefix)
        }
        actor.load_state_dict(actor_sd)
    actor.eval()
    return actor, ckpt.get("meta", {})


@dataclass
class PPOConfig:
    """PPO 训练超参数总表。"""

    exp_name: str = "calm_ppo_baseline"
    seed: int = 42
    device: str = "auto"
    total_timesteps: int = 409_600
    num_envs: int = 8
    num_steps: int = 512
    num_minibatches: int = 16
    update_epochs: int = 10
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = False
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    hidden_dims: tuple[int, ...] = (256, 256)
    init_log_std: float = -0.55
    use_privileged_critic: bool = False
    curriculum_stages: tuple[str, ...] = ("calm_easy", "calm_std")
    stage_dr_scales: tuple[float, ...] = ()
    promote_success_rate: float = 0.78
    promote_window_episodes: int = 40
    promote_min_episodes: int = 40
    val_interval_updates: int = 0
    val_sea_state_counts: tuple[tuple[str, int], ...] = (
        ("calm", 4),
        ("mild", 6),
        ("moderate", 7),
        ("rough", 7),
    )
    val_seed_base: int = 90000
    log_interval_updates: int = 5
    save_dir: str = "runs/calm_ppo_baseline"
    resume_from: str = ""
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_ppo_config(self)


def _validate_ppo_config(cfg: PPOConfig) -> None:
    """校验课程阶段、渐进域随机化比例与验证集配置合法性。"""
    if not cfg.curriculum_stages:
        raise ValueError("curriculum_stages must not be empty.")
    if cfg.stage_dr_scales:
        if len(cfg.stage_dr_scales) != len(cfg.curriculum_stages):
            raise ValueError(
                f"stage_dr_scales length ({len(cfg.stage_dr_scales)}) must match "
                f"curriculum_stages length ({len(cfg.curriculum_stages)})."
            )
        for s in cfg.stage_dr_scales:
            if not (0.0 <= float(s) <= 1.0):
                raise ValueError(f"All stage_dr_scales must be within [0.0, 1.0], got {s}.")
    if cfg.val_interval_updates < 0:
        raise ValueError(f"val_interval_updates must be >= 0, got {cfg.val_interval_updates}.")


def _save_best_checkpoints(
    save_root: Path,
    agent: ActorCritic,
    obs_dim: int,
    act_dim: int,
    priv_dim: int,
    hidden_dims: tuple[int, ...],
    meta: dict[str, Any],
) -> None:
    """持久化保存当前最佳纯部署态 Actor 权重及完整训练态权重。"""
    torch.save(agent.actor_checkpoint_payload(meta), save_root / "best_actor.pt")
    torch.save(
        {
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "privileged_dim": priv_dim,
            "hidden_dims": list(hidden_dims),
            "model_state_dict": agent.state_dict(),
            "meta": meta,
        },
        save_root / "best_full.pt",
    )


def _evaluate_fixed_val(
    val_env: gym.Env,
    agent: ActorCritic,
    device: torch.device,
    sea_state_counts: tuple[tuple[str, int], ...],
    val_seed_base: int,
) -> dict[str, float | int]:
    """在隔离固定海况种子集上执行确定性验证评估（用于稳定挑选 best_actor.pt）。"""
    was_training = agent.training
    agent.eval()
    succs: list[float] = []
    crashes: list[float] = []
    rets: list[float] = []
    dists: list[float] = []
    max_fenders: list[float] = []
    try:
        for s_idx, (sea_name, n_eps) in enumerate(sea_state_counts):
            for ep_idx in range(int(n_eps)):
                ep_seed = int(val_seed_base) + s_idx * 100 + ep_idx
                obs, info = val_env.reset(
                    seed=ep_seed,
                    options={"sea_state": str(sea_name), "dr_scale": 1.0},
                )
                ep_ret = 0.0
                done = False
                last_info = info
                while not done:
                    act = agent.actor.act_deterministic(obs, device=device)
                    obs, r, term, trunc, last_info = val_env.step(act)
                    ep_ret += float(r)
                    done = bool(term or trunc)
                ev = str(last_info.get("event", "unknown"))
                succs.append(1.0 if bool(last_info.get("is_success", False)) else 0.0)
                crashes.append(1.0 if ev in ("dock_crash", "fender_crash", "capsize") else 0.0)
                rets.append(ep_ret)
                dists.append(float(last_info.get("dist_m", 0.0)))
                max_fenders.append(float(last_info.get("max_fender_force_ep_n", 0.0)))
    finally:
        if was_training:
            agent.train()

    return {
        "val_episodes": len(succs),
        "val_success_rate": float(np.mean(succs)) if succs else 0.0,
        "val_crash_rate": float(np.mean(crashes)) if crashes else 0.0,
        "val_mean_return": float(np.mean(rets)) if rets else 0.0,
        "val_terminal_dist_m": float(np.mean(dists)) if dists else 0.0,
        "val_max_fender_force_n": float(np.mean(max_fenders)) if max_fenders else 0.0,
    }


def resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


class _IndexedEnvThunk:
    """顶层可序列化环境工厂包装器（兼容 Windows AsyncVectorEnv spawn 多进程）。"""

    def __init__(self, env_factory: Callable[[int, str], gym.Env], rank: int, stage: str) -> None:
        self.env_factory = env_factory
        self.rank = int(rank)
        self.stage = str(stage)

    def __call__(self) -> gym.Env:
        return self.env_factory(self.rank, self.stage)


def train_ppo(
    env_factory: Callable[[int, str], gym.Env],
    cfg: PPOConfig,
    use_async_vec: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """执行完整 PPO 训练闭环，返回训练摘要与最佳权重路径。"""
    _validate_ppo_config(cfg)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = resolve_device(cfg.device)
    save_root = Path(cfg.save_dir)
    save_root.mkdir(parents=True, exist_ok=True)
    tb_dir = save_root / "tb"
    writer = SummaryWriter(log_dir=str(tb_dir))

    stage_idx = 0
    current_stage = cfg.curriculum_stages[stage_idx]

    env_fns = [_IndexedEnvThunk(env_factory, i, current_stage) for i in range(cfg.num_envs)]
    if use_async_vec and cfg.num_envs > 1:
        envs: gym.vector.VectorEnv = gym.vector.AsyncVectorEnv(
            env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
        )
    else:
        envs = gym.vector.SyncVectorEnv(
            env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
        )

    val_env: gym.Env | None = None
    try:
        if cfg.stage_dr_scales:
            cur_dr_scale = float(cfg.stage_dr_scales[stage_idx])
            envs.call("set_dr_scale", cur_dr_scale)
        else:
            cur_dr_scale = 1.0

        if cfg.val_interval_updates > 0:
            val_env = env_factory(999, cfg.curriculum_stages[-1])
            if hasattr(val_env, "set_dr_scale"):
                val_env.set_dr_scale(1.0)

        obs_dim = int(np.prod(envs.single_observation_space.shape))
        act_dim = int(np.prod(envs.single_action_space.shape))

        obs_np, infos = envs.reset(seed=cfg.seed)
        priv_np = np.asarray(infos["privileged_obs"], dtype=np.float32)
        priv_dim = int(priv_np.shape[-1]) if cfg.use_privileged_critic else 0

        agent = ActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            privileged_dim=priv_dim,
            hidden_dims=cfg.hidden_dims,
            init_log_std=cfg.init_log_std,
        ).to(device)
        if cfg.resume_from:
            ckpt = torch.load(Path(cfg.resume_from), map_location=device, weights_only=False)
            agent.load_state_dict(ckpt["model_state_dict"])
            if verbose:
                print(f"[PPO] Resumed weights from: {cfg.resume_from}", flush=True)
        # Actor 与 Critic 采用独立优化器与独立梯度裁剪，彻底避免 Critic 价值误差峰碾压 Actor 梯度
        actor_params = list(agent.actor.parameters()) + [agent.actor_logstd]
        critic_params = list(agent.critic.parameters())
        actor_optimizer = torch.optim.Adam(actor_params, lr=cfg.learning_rate, eps=1e-5)
        critic_optimizer = torch.optim.Adam(critic_params, lr=cfg.learning_rate * 2.0, eps=1e-5)

        batch_size = cfg.num_envs * cfg.num_steps
        minibatch_size = max(1, batch_size // cfg.num_minibatches)
        num_updates = max(1, cfg.total_timesteps // batch_size)

        # 预分配 Rollout 缓冲区
        obs_buf = torch.zeros((cfg.num_steps, cfg.num_envs, obs_dim), dtype=torch.float32, device=device)
        priv_buf = (
            torch.zeros((cfg.num_steps, cfg.num_envs, priv_dim), dtype=torch.float32, device=device)
            if priv_dim > 0
            else None
        )
        actions_buf = torch.zeros((cfg.num_steps, cfg.num_envs, act_dim), dtype=torch.float32, device=device)
        logprobs_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
        rewards_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
        dones_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
        values_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)

        next_obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
        next_priv = (
            torch.as_tensor(priv_np, dtype=torch.float32, device=device)
            if priv_dim > 0
            else None
        )
        next_done = torch.zeros(cfg.num_envs, dtype=torch.float32, device=device)

        # 回合统计追踪器
        ep_returns_running = np.zeros(cfg.num_envs, dtype=np.float64)
        ep_lengths_running = np.zeros(cfg.num_envs, dtype=np.int64)
        recent_returns: deque[float] = deque(maxlen=cfg.promote_window_episodes)
        recent_success: deque[float] = deque(maxlen=cfg.promote_window_episodes)
        recent_crash: deque[float] = deque(maxlen=cfg.promote_window_episodes)
        recent_dist: deque[float] = deque(maxlen=cfg.promote_window_episodes)
        recent_yaw_err: deque[float] = deque(maxlen=cfg.promote_window_episodes)
        recent_max_fender: deque[float] = deque(maxlen=cfg.promote_window_episodes)
        episodes_in_stage = 0
        total_episodes = 0

        best_score = -1e9
        best_stage_idx = -1
        best_val_score = -float("inf")
        history: list[dict[str, Any]] = []
        val_history: list[dict[str, Any]] = []
        global_step = 0
        t_start = time.perf_counter()

        if verbose:
            print(
                f"[PPO] Start '{cfg.exp_name}' | device={device} | envs={cfg.num_envs} | "
                f"updates={num_updates} ({num_updates * batch_size:,} steps) | "
                f"privileged_critic={cfg.use_privileged_critic} | stages={list(cfg.curriculum_stages)}",
                flush=True,
            )

        for update in range(1, num_updates + 1):
            if cfg.anneal_lr:
                frac = 1.0 - (update - 1.0) / max(num_updates, 1)
                lr_now = cfg.min_learning_rate + frac * (cfg.learning_rate - cfg.min_learning_rate)
                actor_optimizer.param_groups[0]["lr"] = lr_now
                critic_optimizer.param_groups[0]["lr"] = lr_now * 2.0

            # ---------- 1. 收集 Rollout 轨迹 ----------
            for step in range(cfg.num_steps):
                global_step += cfg.num_envs
                obs_buf[step] = next_obs
                if priv_buf is not None and next_priv is not None:
                    priv_buf[step] = next_priv
                dones_buf[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(next_obs, next_priv)
                    values_buf[step] = value
                actions_buf[step] = action
                logprobs_buf[step] = logprob

                act_env = np.clip(action.cpu().numpy(), -1.0, 1.0).astype(np.float32)
                next_obs_np, reward_np, term_np, trunc_np, infos = envs.step(act_env)
                done_np = np.logical_or(term_np, trunc_np)

                ep_returns_running += reward_np
                ep_lengths_running += 1

                # 超时截断自举：对 truncated 且未 terminated 的环境加上 gamma * V(final_obs)
                reward_boot = np.asarray(reward_np, dtype=np.float32).copy()
                if "final_obs" in infos and "_final_obs" in infos:
                    final_mask = np.asarray(infos["_final_obs"], dtype=bool)
                    final_info = infos.get("final_info", {})
                    for i in range(cfg.num_envs):
                        if not done_np[i]:
                            continue
                        if trunc_np[i] and not term_np[i] and final_mask[i]:
                            f_obs_t = torch.as_tensor(
                                infos["final_obs"][i], dtype=torch.float32, device=device
                            ).unsqueeze(0)
                            f_priv_t = None
                            if priv_dim > 0 and "privileged_obs" in final_info:
                                f_priv_t = torch.as_tensor(
                                    final_info["privileged_obs"][i],
                                    dtype=torch.float32,
                                    device=device,
                                ).unsqueeze(0)
                            with torch.no_grad():
                                v_boot = float(agent.get_value(f_obs_t, f_priv_t).item())
                            reward_boot[i] += cfg.gamma * v_boot

                        # 记录完整回合指标
                        ev = str(final_info["event"][i]) if "event" in final_info else "unknown"
                        succ = 1.0 if bool(final_info.get("is_success", [False] * cfg.num_envs)[i]) else 0.0
                        crashed = 1.0 if ev in ("dock_crash", "fender_crash", "capsize") else 0.0
                        recent_returns.append(float(ep_returns_running[i]))
                        recent_success.append(succ)
                        recent_crash.append(crashed)
                        if "dist_m" in final_info:
                            recent_dist.append(float(final_info["dist_m"][i]))
                        if "yaw_err_deg" in final_info:
                            recent_yaw_err.append(float(final_info["yaw_err_deg"][i]))
                        if "max_fender_force_ep_n" in final_info:
                            recent_max_fender.append(float(final_info["max_fender_force_ep_n"][i]))

                        ep_returns_running[i] = 0.0
                        ep_lengths_running[i] = 0
                        episodes_in_stage += 1
                        total_episodes += 1

                rewards_buf[step] = torch.as_tensor(reward_boot, dtype=torch.float32, device=device)
                next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
                if priv_dim > 0:
                    next_priv = torch.as_tensor(
                        np.asarray(infos["privileged_obs"], dtype=np.float32),
                        dtype=torch.float32,
                        device=device,
                    )
                next_done = torch.as_tensor(done_np, dtype=torch.float32, device=device)

            # ---------- 2. 计算 GAE 优势与目标回报 ----------
            with torch.no_grad():
                next_value = agent.get_value(next_obs, next_priv)
                advantages = torch.zeros_like(rewards_buf, device=device)
                lastgaelam = torch.zeros(cfg.num_envs, dtype=torch.float32, device=device)
                for t in reversed(range(cfg.num_steps)):
                    if t == cfg.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones_buf[t + 1]
                        nextvalues = values_buf[t + 1]
                    delta = rewards_buf[t] + cfg.gamma * nextvalues * nextnonterminal - values_buf[t]
                    lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
                    advantages[t] = lastgaelam
                returns = advantages + values_buf

            # ---------- 3. PPO Clipped Surrogate 梯度更新 ----------
            b_obs = obs_buf.reshape((-1, obs_dim))
            b_priv = priv_buf.reshape((-1, priv_dim)) if priv_buf is not None else None
            b_logprobs = logprobs_buf.reshape(-1)
            b_actions = actions_buf.reshape((-1, act_dim))
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values_buf.reshape(-1)

            b_inds = np.arange(batch_size)
            last_pg_loss = 0.0
            last_v_loss = 0.0
            last_ent = 0.0
            last_approx_kl = 0.0

            for _ in range(cfg.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = b_inds[start : start + minibatch_size]
                    mb_priv = b_priv[mb_inds] if b_priv is not None else None
                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                        b_obs[mb_inds], mb_priv, b_actions[mb_inds]
                    )
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                        last_approx_kl = approx_kl

                    mb_adv = b_advantages[mb_inds]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    if cfg.clip_vloss:
                        v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                        v_clipped = b_values[mb_inds] + torch.clamp(
                            newvalue - b_values[mb_inds], -cfg.clip_coef, cfg.clip_coef
                        )
                        v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                        v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                    else:
                        v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                    entropy_loss = entropy.mean()
                    actor_loss = pg_loss - cfg.ent_coef * entropy_loss
                    critic_loss = cfg.vf_coef * v_loss

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
                    actor_optimizer.step()

                    critic_optimizer.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm)
                    critic_optimizer.step()

                    last_pg_loss = float(pg_loss.item())
                    last_v_loss = float(v_loss.item())
                    last_ent = float(entropy_loss.item())

                if cfg.target_kl is not None and last_approx_kl > cfg.target_kl:
                    break

            # ---------- 4. 课程学习晋级检查与日志记录 ----------
            y_pred_np = b_values.detach().cpu().numpy()
            y_true_np = b_returns.detach().cpu().numpy()
            var_y = float(np.var(y_true_np))
            explained_var = (
                0.0 if var_y < 1e-8 else float(1.0 - np.var(y_true_np - y_pred_np) / var_y)
            )

            mean_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
            succ_rate = float(np.mean(recent_success)) if recent_success else 0.0
            crash_rate = float(np.mean(recent_crash)) if recent_crash else 0.0
            mean_dist = float(np.mean(recent_dist)) if recent_dist else 0.0
            mean_yaw = float(np.mean(recent_yaw_err)) if recent_yaw_err else 0.0
            mean_fender = float(np.mean(recent_max_fender)) if recent_max_fender else 0.0
            sps = int(global_step / max(time.perf_counter() - t_start, 1e-6))

            writer.add_scalar("charts/mean_return", mean_ret, global_step)
            writer.add_scalar("charts/success_rate", succ_rate, global_step)
            writer.add_scalar("charts/crash_rate", crash_rate, global_step)
            writer.add_scalar("charts/terminal_dist_m", mean_dist, global_step)
            writer.add_scalar("charts/terminal_yaw_err_deg", mean_yaw, global_step)
            writer.add_scalar("charts/max_fender_force_n", mean_fender, global_step)
            writer.add_scalar("charts/stage_idx", stage_idx, global_step)
            writer.add_scalar("charts/dr_scale", cur_dr_scale, global_step)
            writer.add_scalar("charts/sps", sps, global_step)
            writer.add_scalar("losses/policy_loss", last_pg_loss, global_step)
            writer.add_scalar("losses/value_loss", last_v_loss, global_step)
            writer.add_scalar("losses/explained_variance", explained_var, global_step)
            writer.add_scalar("losses/entropy", last_ent, global_step)
            writer.add_scalar("losses/approx_kl", last_approx_kl, global_step)

            record = {
                "update": update,
                "global_step": global_step,
                "stage": current_stage,
                "stage_idx": stage_idx,
                "dr_scale": cur_dr_scale,
                "episodes": total_episodes,
                "mean_return": mean_ret,
                "success_rate": succ_rate,
                "crash_rate": crash_rate,
                "terminal_dist_m": mean_dist,
                "terminal_yaw_err_deg": mean_yaw,
                "max_fender_force_n": mean_fender,
                "pg_loss": last_pg_loss,
                "v_loss": last_v_loss,
                "explained_var": explained_var,
                "entropy": last_ent,
                "approx_kl": last_approx_kl,
                "sps": sps,
            }
            history.append(record)

            if cfg.val_interval_updates <= 0:
                # 优先保存最高课程阶段中的最佳模型（需攒满完整统计窗防早期偶然尖峰误判）
                score = succ_rate * 1000.0 + mean_ret
                min_best_eps = max(10, int(cfg.promote_window_episodes))
                if len(recent_returns) >= min_best_eps and (
                    stage_idx > best_stage_idx or (stage_idx == best_stage_idx and score > best_score)
                ):
                    best_stage_idx = stage_idx
                    best_score = score
                    meta = {
                        **cfg.extra_meta,
                        "exp_name": cfg.exp_name,
                        "stage": current_stage,
                        "global_step": global_step,
                        "success_rate": succ_rate,
                        "mean_return": mean_ret,
                        "explained_var": explained_var,
                        "use_privileged_critic": cfg.use_privileged_critic,
                        "privileged_dim": priv_dim,
                    }
                    _save_best_checkpoints(
                        save_root, agent, obs_dim, act_dim, priv_dim, cfg.hidden_dims, meta
                    )

            if verbose and (update == 1 or update % cfg.log_interval_updates == 0 or update == num_updates):
                cur_std = float(torch.exp(torch.clamp(agent.actor_logstd, -2.5, 0.5)).mean().item())
                print(
                    f"[Upd {update:3d}/{num_updates} | step {global_step:7d} | {current_stage:13s}] "
                    f"ret={mean_ret:6.2f} | succ={succ_rate*100:5.1f}% | crash={crash_rate*100:4.1f}% | "
                    f"dist={mean_dist:4.2f}m | yaw={mean_yaw:4.1f}deg | vloss={last_v_loss:5.2f} | "
                    f"ev={explained_var:5.2f} | std={cur_std:.2f} | kl={last_approx_kl:.4f} | sps={sps}",
                    flush=True,
                )

            if val_env is not None and (
                update % cfg.val_interval_updates == 0 or update == num_updates
            ):
                val_stats = _evaluate_fixed_val(
                    val_env=val_env,
                    agent=agent,
                    device=device,
                    sea_state_counts=cfg.val_sea_state_counts,
                    val_seed_base=cfg.val_seed_base,
                )
                val_sr = float(val_stats["val_success_rate"])
                val_crash = float(val_stats["val_crash_rate"])
                val_ret = float(val_stats["val_mean_return"])
                val_dist = float(val_stats["val_terminal_dist_m"])
                val_max_fender = float(val_stats["val_max_fender_force_n"])
                val_episodes = int(val_stats["val_episodes"])
                val_score = val_sr * 1000.0 + val_ret - 20.0 * val_crash

                writer.add_scalar("val/success_rate", val_sr, global_step)
                writer.add_scalar("val/crash_rate", val_crash, global_step)
                writer.add_scalar("val/mean_return", val_ret, global_step)
                writer.add_scalar("val/terminal_dist_m", val_dist, global_step)

                is_best = val_score > best_val_score
                if is_best:
                    best_val_score = val_score
                    meta = {
                        **cfg.extra_meta,
                        "exp_name": cfg.exp_name,
                        "stage": current_stage,
                        "global_step": global_step,
                        "success_rate": succ_rate,
                        "mean_return": mean_ret,
                        "explained_var": explained_var,
                        "use_privileged_critic": cfg.use_privileged_critic,
                        "privileged_dim": priv_dim,
                        "selection": "fixed_val",
                        "val_success_rate": val_sr,
                        "val_crash_rate": val_crash,
                        "val_mean_return": val_ret,
                        "val_terminal_dist_m": val_dist,
                        "val_max_fender_force_n": val_max_fender,
                        "val_episodes": val_episodes,
                    }
                    _save_best_checkpoints(
                        save_root, agent, obs_dim, act_dim, priv_dim, cfg.hidden_dims, meta
                    )

                val_history.append(
                    {
                        "update": update,
                        "global_step": global_step,
                        "stage": current_stage,
                        "dr_scale": cur_dr_scale,
                        "val_success_rate": val_sr,
                        "val_crash_rate": val_crash,
                        "val_mean_return": val_ret,
                        "val_terminal_dist_m": val_dist,
                        "val_max_fender_force_n": val_max_fender,
                        "val_episodes": val_episodes,
                        "val_score": val_score,
                        "is_best": is_best,
                    }
                )
                if verbose:
                    best_tag = " | BEST*" if is_best else ""
                    print(
                        f"  [Val  Upd {update:3d}/{num_updates} | step {global_step:7d}] "
                        f"sr={val_sr*100:5.1f}% | crash={val_crash*100:4.1f}% | "
                        f"ret={val_ret:6.2f} | dist={val_dist:4.2f}m{best_tag}",
                        flush=True,
                    )

            # 满足晋级阈值 -> 自动切入下一课程阶段并清空当前阶段统计窗
            if (
                stage_idx + 1 < len(cfg.curriculum_stages)
                and episodes_in_stage >= cfg.promote_min_episodes
                and succ_rate >= cfg.promote_success_rate
            ):
                stage_idx += 1
                current_stage = cfg.curriculum_stages[stage_idx]
                envs.call("set_curriculum_stage", current_stage)
                if cfg.stage_dr_scales:
                    cur_dr_scale = float(cfg.stage_dr_scales[stage_idx])
                    envs.call("set_dr_scale", cur_dr_scale)
                recent_returns.clear()
                recent_success.clear()
                recent_crash.clear()
                recent_dist.clear()
                recent_yaw_err.clear()
                recent_max_fender.clear()
                episodes_in_stage = 0
                if verbose:
                    dr_info = f" (dr_scale={cur_dr_scale:.2f})" if cfg.stage_dr_scales else ""
                    print(
                        f"  >>> [Curriculum Promoted] step={global_step} -> stage='{current_stage}'{dr_info}",
                        flush=True,
                    )

        # 保存最终权重与完整训练曲线历史
        final_meta = {
            **cfg.extra_meta,
            "exp_name": cfg.exp_name,
            "stage": current_stage,
            "global_step": global_step,
            "success_rate": float(np.mean(recent_success)) if recent_success else 0.0,
            "mean_return": float(np.mean(recent_returns)) if recent_returns else 0.0,
            "use_privileged_critic": cfg.use_privileged_critic,
            "privileged_dim": priv_dim,
        }
        torch.save(agent.actor_checkpoint_payload(final_meta), save_root / "last_actor.pt")
        torch.save(
            {
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "privileged_dim": priv_dim,
                "hidden_dims": list(cfg.hidden_dims),
                "model_state_dict": agent.state_dict(),
                "meta": final_meta,
            },
            save_root / "last_full.pt",
        )
        if not (save_root / "best_actor.pt").exists():
            torch.save(agent.actor_checkpoint_payload(final_meta), save_root / "best_actor.pt")

        elapsed_s = time.perf_counter() - t_start
        summary = {
            "config": asdict(cfg),
            "device": str(device),
            "elapsed_s": elapsed_s,
            "total_steps": global_step,
            "total_episodes": total_episodes,
            "final_stage": current_stage,
            "final_success_rate": final_meta["success_rate"],
            "final_mean_return": final_meta["mean_return"],
            "best_actor_path": str((save_root / "best_actor.pt").resolve()),
            "history": history,
            "val_history": val_history,
        }
        with (save_root / "train_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        return summary
    finally:
        if val_env is not None:
            val_env.close()
        writer.close()
        envs.close()
