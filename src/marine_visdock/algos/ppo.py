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
import torch.nn.functional as F
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter

ACTOR_ONLY_FORMAT = "marine_visdock_actor_only_v1"
ORACLE_TEACHER_FORMAT = "marine_visdock_oracle_teacher_v1"
OBS_NORM_VAR_FLOOR = 1e-4
OBS_NORM_CLIP = 10.0


class RunningMeanStd:
    """数值稳定的双精度在线均值/方差统计器（用于常规观测归一化与回报尺度缩放）。"""

    def __init__(self, shape: tuple[int, ...] = ()) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count: float = 0.0

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.size == 0:
            return
        if self.mean.ndim == 0:
            arr = arr.reshape(-1)
            batch_count = float(arr.shape[0])
            batch_mean: Any = float(np.mean(arr))
            batch_var: Any = float(np.var(arr))
        else:
            batch_count = float(arr.shape[0])
            batch_mean = np.mean(arr, axis=0)
            batch_var = np.var(arr, axis=0)
        if self.count <= 0.0:
            self.mean = (
                np.array(batch_mean, dtype=np.float64)
                if self.mean.ndim > 0
                else np.float64(batch_mean)
            )
            self.var = (
                np.array(batch_var, dtype=np.float64)
                if self.mean.ndim > 0
                else np.float64(batch_var)
            )
            self.count = batch_count
            return
        tot_count = self.count + batch_count
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    """CleanRL 标准正交初始化，显著改善连续控制 PPO 早期稳定性。"""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _make_activation(name: str) -> nn.Module:
    key = str(name).lower()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    if key == "elu":
        return nn.ELU()
    raise ValueError(f"Unsupported activation '{name}'. Choose from ('tanh', 'silu', 'elu').")


def _build_mlp(
    in_dim: int,
    hidden_dims: tuple[int, ...],
    out_dim: int,
    out_std: float,
    activation: str = "tanh",
    use_layer_norm: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(layer_init(nn.Linear(prev, h), std=float(np.sqrt(2.0))))
        if use_layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(_make_activation(activation))
        prev = h
    layers.append(layer_init(nn.Linear(prev, out_dim), std=out_std))
    return nn.Sequential(*layers)


def _build_encoder(
    in_dim: int,
    layer_dims: tuple[int, ...],
    activation: str = "tanh",
    use_layer_norm: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in layer_dims:
        layers.append(layer_init(nn.Linear(prev, h), std=float(np.sqrt(2.0))))
        if use_layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(_make_activation(activation))
        prev = h
    return nn.Sequential(*layers)


class DualBranchCritic(nn.Module):
    """双路融合 Critic：常规观测与特权底牌独立提取表征后再融合打分，门控为 0 时特权分支严格零注入。"""

    def __init__(
        self,
        obs_dim: int,
        privileged_dim: int,
        critic_hidden_dims: tuple[int, ...] = (512, 256, 128),
        activation: str = "tanh",
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        h_first = int(critic_hidden_dims[0]) if critic_hidden_dims else 256
        h_last = int(critic_hidden_dims[-1]) if critic_hidden_dims else 128
        obs_h1 = min(256, max(32, h_first))
        obs_out = min(128, max(32, h_last))
        priv_h1 = min(128, max(32, h_first // 4))
        priv_out = min(64, max(16, obs_out // 2))
        fusion_dims = (
            tuple(int(h) for h in critic_hidden_dims[1:])
            if len(critic_hidden_dims) >= 2
            else (obs_out,)
        )

        self.obs_out_dim = obs_out
        self.priv_out_dim = priv_out
        self.obs_encoder = _build_encoder(
            obs_dim, (obs_h1, obs_out), activation=activation, use_layer_norm=use_layer_norm
        )
        self.priv_encoder = _build_encoder(
            privileged_dim, (priv_h1, priv_out), activation=activation, use_layer_norm=use_layer_norm
        )
        self.fusion_head = _build_mlp(
            obs_out + priv_out,
            fusion_dims,
            1,
            out_std=1.0,
            activation=activation,
            use_layer_norm=use_layer_norm,
        )

    def forward(
        self, obs: torch.Tensor, priv: torch.Tensor, *, priv_gate: float = 1.0
    ) -> torch.Tensor:
        obs_feat = self.obs_encoder(obs)
        if priv_gate <= 0.0:
            priv_feat = obs_feat.new_zeros((obs_feat.shape[0], self.priv_out_dim))
        else:
            priv_feat = self.priv_encoder(priv)
            if priv_gate < 1.0:
                priv_feat = priv_feat * float(priv_gate)
        return self.fusion_head(torch.cat([obs_feat, priv_feat], dim=-1))


class ResidualCritic(nn.Module):
    """残差特权 Critic：V(obs, priv) = V_obs(obs) + priv_gate * delta_V(sg(obs_feat), priv_feat)。

    主路 obs_critic 与对称 Critic 结构/初始化完全一致，priv_gate == 0 时数学与梯度逐比特等价；
    残差支路在独立 RNG 作用域构建且末层零初始化，开启特权后平滑修正不可观测物理引起的价值残差。
    """

    def __init__(
        self,
        obs_dim: int,
        privileged_dim: int,
        critic_hidden_dims: tuple[int, ...] = (512, 256, 128),
        activation: str = "tanh",
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.obs_critic = _build_mlp(
            obs_dim,
            critic_hidden_dims,
            1,
            out_std=1.0,
            activation=activation,
            use_layer_norm=use_layer_norm,
        )
        h_first = int(critic_hidden_dims[0]) if critic_hidden_dims else 256
        obs_feat_dim = int(critic_hidden_dims[-1]) if critic_hidden_dims else int(obs_dim)
        priv_h1 = min(128, max(32, h_first // 4))
        priv_out = min(64, max(16, obs_feat_dim // 2))
        res_hidden = min(128, max(32, obs_feat_dim))

        self.obs_feat_dim = obs_feat_dim
        self.priv_out_dim = priv_out
        with torch.random.fork_rng(devices=[]):
            self.priv_encoder = _build_encoder(
                privileged_dim,
                (priv_h1, priv_out),
                activation=activation,
                use_layer_norm=use_layer_norm,
            )
            self.res_head = _build_mlp(
                obs_feat_dim + priv_out,
                (res_hidden,),
                1,
                out_std=1.0,
                activation=activation,
                use_layer_norm=use_layer_norm,
            )
            last_lin = self.res_head[-1]
            assert isinstance(last_lin, nn.Linear)
            nn.init.zeros_(last_lin.weight)
            nn.init.zeros_(last_lin.bias)

    def forward(
        self, obs: torch.Tensor, priv: torch.Tensor, *, priv_gate: float = 1.0
    ) -> torch.Tensor:
        obs_feat = obs
        for layer in self.obs_critic[:-1]:
            obs_feat = layer(obs_feat)
        base_val = self.obs_critic[-1](obs_feat)
        if priv_gate <= 0.0:
            return base_val
        priv_feat = self.priv_encoder(priv)
        delta_val = self.res_head(torch.cat([obs_feat.detach(), priv_feat], dim=-1))
        return base_val + float(priv_gate) * delta_val


class StandaloneActor(nn.Module):
    """部署态独立 Actor 策略网络：不含任何 Critic 与特权通道，仅依赖常规传感器观测（可选内置纯常规观测显式物理估计子网）。"""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: tuple[int, ...] = (256, 256),
        activation: str = "tanh",
        use_layer_norm: bool = False,
        use_obs_norm: bool = False,
        obs_norm_dim: int = 17,
        oracle_priv_dim: int = 0,
        est_out_dim: int = 0,
        est_hidden_dims: tuple[int, ...] = (128, 64),
        est_clip: float = 3.0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.activation = str(activation).lower()
        self.use_layer_norm = bool(use_layer_norm)
        self.use_obs_norm = bool(use_obs_norm)
        self.obs_norm_dim = int(obs_norm_dim)
        self.oracle_priv_dim = int(oracle_priv_dim)
        self.est_out_dim = int(est_out_dim)
        self.est_hidden_dims = tuple(int(h) for h in est_hidden_dims)
        self.est_clip = float(est_clip)
        if self.est_out_dim < 0:
            raise ValueError(f"est_out_dim must be >= 0, got {self.est_out_dim}.")
        if self.est_out_dim > 0 and self.oracle_priv_dim > 0:
            raise ValueError("Explicit obs_estimator cannot be combined with oracle_priv_dim > 0.")

        policy_in_dim = self.obs_dim + self.est_out_dim
        self.mean_net = _build_mlp(
            policy_in_dim,
            self.hidden_dims,
            self.act_dim,
            out_std=0.01,
            activation=self.activation,
            use_layer_norm=self.use_layer_norm,
        )
        if self.est_out_dim > 0:
            first_lin = self.mean_net[0]
            assert isinstance(first_lin, nn.Linear)
            first_std = float(np.sqrt(2.0)) if self.hidden_dims else 0.01
            with torch.no_grad():
                nn.init.orthogonal_(first_lin.weight[:, : self.obs_dim], first_std)
                nn.init.zeros_(first_lin.weight[:, self.obs_dim :])
                nn.init.zeros_(first_lin.bias)
            with torch.random.fork_rng(devices=[]):
                self.obs_estimator: nn.Module | None = _build_mlp(
                    self.obs_dim,
                    self.est_hidden_dims,
                    self.est_out_dim,
                    out_std=0.05,
                    activation=self.activation,
                    use_layer_norm=self.use_layer_norm,
                )
        else:
            self.obs_estimator = None
        if self.use_obs_norm:
            self.register_buffer("obs_mean", torch.zeros(self.obs_norm_dim, dtype=torch.float32))
            self.register_buffer("obs_var", torch.ones(self.obs_norm_dim, dtype=torch.float32))
            self.register_buffer("obs_count", torch.zeros((), dtype=torch.int64))

    def normalize_regular_obs(self, reg_obs: torch.Tensor) -> torch.Tensor:
        """对常规传感器观测做通道级标准化（多帧共享单帧统计量），评估期自动冻结。"""
        if not self.use_obs_norm:
            return reg_obs
        d = int(reg_obs.shape[-1])
        inv_std = torch.rsqrt(self.obs_var.clamp_min(OBS_NORM_VAR_FLOOR))
        if d == self.obs_norm_dim:
            return ((reg_obs - self.obs_mean) * inv_std).clamp(-OBS_NORM_CLIP, OBS_NORM_CLIP)
        if d % self.obs_norm_dim == 0:
            frames = reg_obs.reshape(*reg_obs.shape[:-1], d // self.obs_norm_dim, self.obs_norm_dim)
            normed = ((frames - self.obs_mean) * inv_std).clamp(-OBS_NORM_CLIP, OBS_NORM_CLIP)
            return normed.reshape_as(reg_obs)
        raise ValueError(
            f"Regular obs dim {d} is not divisible by obs_norm_dim {self.obs_norm_dim}."
        )

    @torch.no_grad()
    def set_obs_norm(self, mean: np.ndarray, var: np.ndarray, count: float | int) -> None:
        if not self.use_obs_norm:
            return
        self.obs_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.obs_mean.device))
        self.obs_var.copy_(
            torch.as_tensor(np.maximum(var, 0.0), dtype=torch.float32, device=self.obs_var.device)
        )
        self.obs_count.fill_(int(count))

    def _prepare_input(self, obs: torch.Tensor) -> torch.Tensor:
        if self.oracle_priv_dim > 0:
            reg = self.normalize_regular_obs(obs[..., : -self.oracle_priv_dim])
            return torch.cat([reg, obs[..., -self.oracle_priv_dim :]], dim=-1)
        return self.normalize_regular_obs(obs)

    def _build_policy_input(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self._prepare_input(obs)
        est_pred: torch.Tensor | None = None
        if self.obs_estimator is not None:
            est_pred = self.obs_estimator(x)
            est_in = torch.clamp(est_pred.detach(), -self.est_clip, self.est_clip)
            x = torch.cat([x, est_in], dim=-1)
        return x, est_pred

    def encode_features(self, obs: torch.Tensor) -> torch.Tensor:
        """提取 Actor 末层隐表示（训练期可供隐式辅助物理估计头复用，不增加任何部署权重）。"""
        x, _ = self._build_policy_input(obs)
        for layer in self.mean_net[:-1]:
            x = layer(x)
        return x

    def forward_with_features_and_est(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x, est_pred = self._build_policy_input(obs)
        for layer in self.mean_net[:-1]:
            x = layer(x)
        return self.mean_net[-1](x), x, est_pred

    def forward_with_features(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, feat, _ = self.forward_with_features_and_est(obs)
        return mean, feat

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _, _ = self.forward_with_features_and_est(obs)
        return mean

    @torch.no_grad()
    def act_deterministic(self, obs_np: np.ndarray, device: torch.device | str = "cpu") -> np.ndarray:
        """实船/评估推理接口：输入单帧或批量 numpy 观测，返回裁剪至 [-1, 1] 的确定性推力指令。"""
        arr = np.asarray(obs_np, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        t = torch.as_tensor(arr, dtype=torch.float32, device=device)
        mean = torch.clamp(self.forward(t), -1.0, 1.0).cpu().numpy()
        return mean[0] if single else mean


class ActorCritic(nn.Module):
    """训练态 Actor-Critic 联合网络，支持对称、非对称特权 Critic 与内部全知 Oracle 探针模式。"""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        privileged_dim: int = 0,
        hidden_dims: tuple[int, ...] = (256, 256),
        init_log_std: float = -0.55,
        *,
        critic_hidden_dims: tuple[int, ...] | None = None,
        critic_arch: str = "concat",
        activation: str = "tanh",
        use_layer_norm: bool = False,
        use_obs_norm: bool = False,
        obs_norm_dim: int = 17,
        oracle_actor: bool = False,
        priv_static_slice: tuple[int, int] = (0, 5),
        priv_static_noise_std: float = 0.0,
        priv_static_dropout: float = 0.0,
        aux_out_dim: int = 0,
        aux_hidden_dim: int = 64,
        aux_mode: str = "implicit",
        est_hidden_dims: tuple[int, ...] = (128, 64),
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.privileged_dim = int(privileged_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.critic_hidden_dims = (
            tuple(int(h) for h in critic_hidden_dims)
            if critic_hidden_dims is not None
            else self.hidden_dims
        )
        self.critic_arch = str(critic_arch).lower().strip()
        if self.critic_arch not in ("concat", "dual", "residual"):
            raise ValueError(
                f"Unsupported critic_arch '{critic_arch}'. Choose from ('concat', 'dual', 'residual')."
            )
        if self.critic_arch in ("dual", "residual") and self.privileged_dim <= 0:
            raise ValueError(f"critic_arch='{self.critic_arch}' requires privileged_dim > 0.")
        self.activation = str(activation).lower()
        self.use_layer_norm = bool(use_layer_norm)
        self.use_obs_norm = bool(use_obs_norm)
        self.obs_norm_dim = int(obs_norm_dim)
        self.oracle_actor = bool(oracle_actor)
        s0, s1 = int(priv_static_slice[0]), int(priv_static_slice[1])
        self.priv_static_slice = (max(0, s0), max(0, min(s1, self.privileged_dim)))
        self.priv_static_noise_std = float(priv_static_noise_std)
        self.priv_static_dropout = float(priv_static_dropout)
        self._priv_gate: float = 1.0
        self._min_log_std: float = -2.5
        if self.oracle_actor and self.privileged_dim <= 0:
            raise ValueError("oracle_actor=True requires privileged_dim > 0.")
        self.actor_priv_dim = self.privileged_dim if self.oracle_actor else 0
        self.aux_out_dim = int(aux_out_dim)
        self.aux_hidden_dim = int(aux_hidden_dim)
        self.aux_mode = str(aux_mode).lower().strip()
        if self.aux_mode not in ("implicit", "explicit"):
            raise ValueError(
                f"Unsupported aux_mode '{aux_mode}'. Choose from ('implicit', 'explicit')."
            )
        if self.aux_out_dim < 0:
            raise ValueError(f"aux_out_dim must be >= 0, got {self.aux_out_dim}.")
        if self.aux_out_dim > 0:
            if self.privileged_dim <= 0:
                raise ValueError("aux_out_dim > 0 requires privileged_dim > 0.")
            if self.oracle_actor:
                raise ValueError("aux_out_dim > 0 cannot be combined with oracle_actor=True.")
        explicit_est_dim = self.aux_out_dim if (self.aux_out_dim > 0 and self.aux_mode == "explicit") else 0

        self.actor = StandaloneActor(
            obs_dim=self.obs_dim + self.actor_priv_dim,
            act_dim=self.act_dim,
            hidden_dims=self.hidden_dims,
            activation=self.activation,
            use_layer_norm=self.use_layer_norm,
            use_obs_norm=self.use_obs_norm,
            obs_norm_dim=self.obs_norm_dim,
            oracle_priv_dim=self.actor_priv_dim,
            est_out_dim=explicit_est_dim,
            est_hidden_dims=est_hidden_dims,
        )
        self.actor_logstd = nn.Parameter(
            torch.full((1, self.act_dim), float(init_log_std), dtype=torch.float32)
        )
        if self.critic_arch == "dual":
            self.critic: nn.Module = DualBranchCritic(
                obs_dim=self.obs_dim,
                privileged_dim=self.privileged_dim,
                critic_hidden_dims=self.critic_hidden_dims,
                activation=self.activation,
                use_layer_norm=self.use_layer_norm,
            )
        elif self.critic_arch == "residual":
            self.critic = ResidualCritic(
                obs_dim=self.obs_dim,
                privileged_dim=self.privileged_dim,
                critic_hidden_dims=self.critic_hidden_dims,
                activation=self.activation,
                use_layer_norm=self.use_layer_norm,
            )
        else:
            critic_in_dim = self.obs_dim + self.privileged_dim
            self.critic = _build_mlp(
                critic_in_dim,
                self.critic_hidden_dims,
                1,
                out_std=1.0,
                activation=self.activation,
                use_layer_norm=self.use_layer_norm,
            )
        # 在独立 RNG 作用域内构建隐式 aux_head，保证对照实验中 actor/critic 初始权重与后续采样随机流严格对齐
        if self.aux_out_dim > 0 and self.aux_mode == "implicit":
            feat_dim = self.hidden_dims[-1] if self.hidden_dims else self.actor.obs_dim
            with torch.random.fork_rng(devices=[]):
                self.aux_head: nn.Module | None = _build_mlp(
                    feat_dim,
                    (self.aux_hidden_dim,),
                    self.aux_out_dim,
                    out_std=0.1,
                    activation=self.activation,
                    use_layer_norm=self.use_layer_norm,
                )
        else:
            self.aux_head = None

    def _actor_input(
        self, obs: torch.Tensor, privileged_obs: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.actor_priv_dim <= 0:
            return obs
        if privileged_obs is None:
            raise ValueError("Oracle Actor requires privileged_obs when oracle_actor=True.")
        return torch.cat([obs, privileged_obs], dim=-1)

    def set_priv_gate(self, gate: float) -> None:
        """设置 Critic 特权通道门控系数 gate ∈ [0, 1]（0 表示完全屏蔽特权底牌）。"""
        self._priv_gate = float(np.clip(gate, 0.0, 1.0))

    def set_min_log_std(self, min_log_std: float) -> None:
        """设置策略探索标准差的对数下界（用于进入最终课程阶段前防探索过早坍缩）。"""
        self._min_log_std = float(np.clip(min_log_std, -2.5, 0.5))

    def clamp_actor_logstd_(self) -> None:
        """将 actor_logstd 参数本体同步钳位到当前合法区间，避免解除下界时发生断崖跳变。"""
        with torch.no_grad():
            self.actor_logstd.clamp_(self._min_log_std, 0.5)

    def _regularize_critic_priv(
        self, privileged_obs: torch.Tensor, *, apply_priv_reg: bool = False
    ) -> torch.Tensor:
        p = privileged_obs
        s0, s1 = self.priv_static_slice
        if (
            apply_priv_reg
            and s1 > s0
            and (self.priv_static_noise_std > 0.0 or self.priv_static_dropout > 0.0)
        ):
            p = p.clone()
            static_part = p[..., s0:s1]
            if self.priv_static_noise_std > 0.0:
                static_part = static_part + torch.randn_like(static_part) * self.priv_static_noise_std
            if self.priv_static_dropout > 0.0:
                keep_prob = 1.0 - self.priv_static_dropout
                mask = (torch.rand_like(static_part) < keep_prob).to(static_part.dtype) / keep_prob
                static_part = static_part * mask
            p[..., s0:s1] = static_part
        return p

    def _transform_critic_priv(
        self, privileged_obs: torch.Tensor, *, apply_priv_reg: bool = False
    ) -> torch.Tensor:
        if self._priv_gate <= 0.0:
            return torch.zeros_like(privileged_obs)
        p = self._regularize_critic_priv(privileged_obs, apply_priv_reg=apply_priv_reg)
        if self._priv_gate < 1.0:
            p = p * self._priv_gate
        return p

    def _critic_input(
        self,
        obs: torch.Tensor,
        privileged_obs: torch.Tensor | None = None,
        *,
        apply_priv_reg: bool = False,
    ) -> torch.Tensor:
        norm_obs = self.actor.normalize_regular_obs(obs)
        if self.privileged_dim <= 0:
            return norm_obs
        if privileged_obs is None:
            raise ValueError("Asymmetric Critic requires privileged_obs when privileged_dim > 0.")
        priv_eff = self._transform_critic_priv(privileged_obs, apply_priv_reg=apply_priv_reg)
        return torch.cat([norm_obs, priv_eff], dim=-1)

    def get_value(
        self,
        obs: torch.Tensor,
        privileged_obs: torch.Tensor | None = None,
        *,
        apply_priv_reg: bool = False,
    ) -> torch.Tensor:
        if self.critic_arch in ("dual", "residual"):
            if privileged_obs is None:
                raise ValueError(
                    f"critic_arch='{self.critic_arch}' requires privileged_obs when privileged_dim > 0."
                )
            norm_obs = self.actor.normalize_regular_obs(obs)
            priv_reg = (
                self._regularize_critic_priv(privileged_obs, apply_priv_reg=apply_priv_reg)
                if self._priv_gate > 0.0
                else privileged_obs
            )
            return self.critic(norm_obs, priv_reg, priv_gate=self._priv_gate).squeeze(-1)
        return self.critic(
            self._critic_input(obs, privileged_obs, apply_priv_reg=apply_priv_reg)
        ).squeeze(-1)

    def get_distribution_value_and_aux(
        self,
        obs: torch.Tensor,
        privileged_obs: torch.Tensor | None = None,
        *,
        apply_priv_reg: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Normal, torch.Tensor, torch.Tensor | None]:
        action_mean, actor_feat, est_pred = self.actor.forward_with_features_and_est(
            self._actor_input(obs, privileged_obs)
        )
        clamped_logstd = torch.clamp(self.actor_logstd, self._min_log_std, 0.5)
        action_std = torch.exp(clamped_logstd).expand_as(action_mean)
        probs = Normal(action_mean, action_std)
        value = self.get_value(obs, privileged_obs, apply_priv_reg=apply_priv_reg)
        if self.aux_head is not None:
            aux_pred = self.aux_head(actor_feat)
        else:
            aux_pred = est_pred
        return action_mean, action_std, probs, value, aux_pred

    def get_distribution_and_value(
        self,
        obs: torch.Tensor,
        privileged_obs: torch.Tensor | None = None,
        *,
        apply_priv_reg: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Normal, torch.Tensor]:
        action_mean, action_std, probs, value, _ = self.get_distribution_value_and_aux(
            obs, privileged_obs, apply_priv_reg=apply_priv_reg
        )
        return action_mean, action_std, probs, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        privileged_obs: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, probs, value = self.get_distribution_and_value(obs, privileged_obs)
        if action is None:
            action = probs.sample()
        log_prob = probs.log_prob(action).sum(dim=-1)
        entropy = probs.entropy().sum(dim=-1)
        return action, log_prob, entropy, value

    def actor_checkpoint_payload(self, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """打包独立 Actor 权重（部署态严格零特权；内部 Oracle 探针打上独立不可部署格式标记）。"""
        payload: dict[str, Any] = {
            "format": ORACLE_TEACHER_FORMAT if self.oracle_actor else ACTOR_ONLY_FORMAT,
            "obs_dim": self.actor.obs_dim,
            "act_dim": self.act_dim,
            "hidden_dims": list(self.hidden_dims),
            "activation": self.actor.activation,
            "use_layer_norm": self.actor.use_layer_norm,
            "use_obs_norm": self.actor.use_obs_norm,
            "obs_norm_dim": self.actor.obs_norm_dim,
            "actor_state_dict": self.actor.state_dict(),
        }
        if self.oracle_actor:
            payload["oracle_priv_dim"] = self.actor_priv_dim
        if self.actor.est_out_dim > 0:
            payload["est_out_dim"] = self.actor.est_out_dim
            payload["est_hidden_dims"] = list(self.actor.est_hidden_dims)
            payload["est_clip"] = float(self.actor.est_clip)
        if extra_meta:
            payload["meta"] = extra_meta
        return payload


def load_standalone_actor(
    checkpoint_path: Path | str,
    device: torch.device | str = "cpu",
    *,
    allow_oracle: bool = False,
) -> tuple[StandaloneActor, dict[str, Any]]:
    """从纯 Actor 权重或完整训练权重中加载独立 Actor 模型（向后兼容旧版无归一化 Tanh 权重）。"""
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    ckpt_fmt = str(ckpt.get("format", ""))
    oracle_priv_dim = int(ckpt.get("oracle_priv_dim", 0))
    if (ckpt_fmt == ORACLE_TEACHER_FORMAT or oracle_priv_dim > 0) and not allow_oracle:
        raise ValueError(
            f"Oracle teacher checkpoint cannot be loaded as a deployment actor without allow_oracle=True: {checkpoint_path}"
        )

    if "actor_state_dict" in ckpt:
        actor_sd = ckpt["actor_state_dict"]
    else:
        prefix = "actor."
        actor_sd = {
            k[len(prefix) :]: v
            for k, v in ckpt["model_state_dict"].items()
            if k.startswith(prefix)
        }

    use_obs_norm = bool(ckpt.get("use_obs_norm", "obs_mean" in actor_sd))
    obs_norm_dim = int(
        ckpt.get(
            "obs_norm_dim",
            int(actor_sd["obs_mean"].shape[0]) if "obs_mean" in actor_sd else 17,
        )
    )
    obs_dim = int(ckpt["obs_dim"])
    if "actor_state_dict" not in ckpt and oracle_priv_dim > 0 and obs_dim == int(ckpt["obs_dim"]):
        # 完整权重中 obs_dim 为常规观测维数，若为 oracle 模式则 actor 输入维数为 obs_dim + oracle_priv_dim
        obs_dim = obs_dim + oracle_priv_dim

    est_out_dim = int(ckpt.get("est_out_dim", 0))
    est_hidden_dims = tuple(int(h) for h in ckpt.get("est_hidden_dims", (128, 64)))
    est_clip = float(ckpt.get("est_clip", 3.0))

    actor = StandaloneActor(
        obs_dim=obs_dim,
        act_dim=int(ckpt["act_dim"]),
        hidden_dims=tuple(ckpt["hidden_dims"]),
        activation=str(ckpt.get("activation", "tanh")),
        use_layer_norm=bool(ckpt.get("use_layer_norm", False)),
        use_obs_norm=use_obs_norm,
        obs_norm_dim=obs_norm_dim,
        oracle_priv_dim=oracle_priv_dim,
        est_out_dim=est_out_dim,
        est_hidden_dims=est_hidden_dims,
        est_clip=est_clip,
    ).to(device)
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
    lr_decay_after_final_stage: bool = False
    critic_lr_ratio: float = 1.0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = False
    use_huber_vloss: bool = False
    huber_beta: float = 1.0
    normalize_returns: bool = False
    ent_coef: float = 0.0
    ent_coef_end: float | None = None
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    action_mean_bound_coef: float = 0.0
    hidden_dims: tuple[int, ...] = (256, 256)
    critic_hidden_dims: tuple[int, ...] | None = None
    critic_arch: str = "concat"
    activation: str = "tanh"
    use_layer_norm: bool = False
    use_obs_norm: bool = False
    init_log_std: float = -0.55
    pre_final_min_std: float = 0.0
    timeout_credit_mode: str = "bootstrap"
    skip_val_ineligible: bool = False
    use_privileged_critic: bool = False
    oracle_actor: bool = False
    priv_warmup_stage: str = ""
    priv_warmup_updates: int = 0
    priv_static_noise_std: float = 0.0
    priv_static_dropout: float = 0.0
    aux_est_coef: float = 0.0
    aux_mode: str = "implicit"
    est_lr_ratio: float = 0.5
    aux_est_warmup_stage: str = ""
    aux_est_warmup_scale: float = 0.25
    aux_sync_priv_gate: bool = False
    aux_decay_end_scale: float = 1.0
    curriculum_stages: tuple[str, ...] = ("calm_easy", "calm_std")
    stage_dr_scales: tuple[float, ...] = ()
    promote_success_rate: float = 0.78
    promote_window_episodes: int = 40
    promote_min_episodes: int = 40
    val_interval_updates: int = 0
    val_sea_state_counts: tuple[tuple[str, int], ...] = (
        ("calm", 6),
        ("mild", 10),
        ("moderate", 20),
        ("rough", 20),
    )
    val_min_progress: float = 0.50
    val_seed_base: int = 90000
    log_interval_updates: int = 5
    save_dir: str = "runs/models/exp_run"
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
    if not (0.0 <= float(cfg.val_min_progress) <= 1.0):
        raise ValueError(f"val_min_progress must be within [0.0, 1.0], got {cfg.val_min_progress}.")
    if str(cfg.activation).lower() not in ("tanh", "silu", "elu"):
        raise ValueError(f"Unsupported activation '{cfg.activation}'.")
    if str(cfg.critic_arch).lower() not in ("concat", "dual", "residual"):
        raise ValueError(f"Unsupported critic_arch '{cfg.critic_arch}'.")
    if str(cfg.critic_arch).lower() in ("dual", "residual") and not cfg.use_privileged_critic:
        raise ValueError(f"critic_arch='{cfg.critic_arch}' requires use_privileged_critic=True.")
    if float(cfg.critic_lr_ratio) <= 0.0:
        raise ValueError(f"critic_lr_ratio must be > 0, got {cfg.critic_lr_ratio}.")
    if float(cfg.huber_beta) <= 0.0:
        raise ValueError(f"huber_beta must be > 0, got {cfg.huber_beta}.")
    if float(cfg.action_mean_bound_coef) < 0.0:
        raise ValueError(
            f"action_mean_bound_coef must be >= 0, got {cfg.action_mean_bound_coef}."
        )
    if cfg.ent_coef_end is not None and float(cfg.ent_coef_end) < 0.0:
        raise ValueError(f"ent_coef_end must be >= 0, got {cfg.ent_coef_end}.")
    if not (0.0 <= float(cfg.pre_final_min_std) <= 1.0):
        raise ValueError(
            f"pre_final_min_std must be within [0.0, 1.0], got {cfg.pre_final_min_std}."
        )
    if str(cfg.timeout_credit_mode).lower().strip() not in ("bootstrap", "finite"):
        raise ValueError(
            f"timeout_credit_mode must be 'bootstrap' or 'finite', got {cfg.timeout_credit_mode!r}."
        )
    if cfg.oracle_actor and not cfg.use_privileged_critic:
        raise ValueError("oracle_actor=True requires use_privileged_critic=True.")
    if cfg.priv_warmup_stage and cfg.priv_warmup_stage not in cfg.curriculum_stages:
        raise ValueError(
            f"priv_warmup_stage '{cfg.priv_warmup_stage}' must be in curriculum_stages {cfg.curriculum_stages}."
        )
    if int(cfg.priv_warmup_updates) < 0:
        raise ValueError(f"priv_warmup_updates must be >= 0, got {cfg.priv_warmup_updates}.")
    if float(cfg.priv_static_noise_std) < 0.0:
        raise ValueError(f"priv_static_noise_std must be >= 0, got {cfg.priv_static_noise_std}.")
    if not (0.0 <= float(cfg.priv_static_dropout) < 1.0):
        raise ValueError(
            f"priv_static_dropout must be within [0.0, 1.0), got {cfg.priv_static_dropout}."
        )
    if float(cfg.aux_est_coef) < 0.0:
        raise ValueError(f"aux_est_coef must be >= 0, got {cfg.aux_est_coef}.")
    if str(cfg.aux_mode).lower().strip() not in ("implicit", "explicit"):
        raise ValueError(f"Unsupported aux_mode '{cfg.aux_mode}'.")
    if float(cfg.est_lr_ratio) <= 0.0:
        raise ValueError(f"est_lr_ratio must be > 0, got {cfg.est_lr_ratio}.")
    if not (0.0 <= float(cfg.aux_est_warmup_scale) <= 1.0):
        raise ValueError(
            f"aux_est_warmup_scale must be within [0.0, 1.0], got {cfg.aux_est_warmup_scale}."
        )
    if not (0.0 <= float(cfg.aux_decay_end_scale) <= 1.0):
        raise ValueError(
            f"aux_decay_end_scale must be within [0.0, 1.0], got {cfg.aux_decay_end_scale}."
        )
    if str(cfg.aux_mode).lower().strip() == "explicit":
        if float(cfg.aux_est_coef) <= 0.0:
            raise ValueError("aux_mode='explicit' requires aux_est_coef > 0.")
        if cfg.aux_sync_priv_gate or cfg.aux_est_warmup_stage or float(cfg.aux_decay_end_scale) < 1.0:
            raise ValueError(
                "aux_mode='explicit' trains an isolated obs-only estimator from update 1 "
                "(no grad into policy); do not combine with aux_sync_priv_gate, aux_est_warmup_stage, "
                "or aux_decay_end_scale < 1.0."
            )
    if cfg.aux_sync_priv_gate:
        if float(cfg.aux_est_coef) <= 0.0:
            raise ValueError("aux_sync_priv_gate=True requires aux_est_coef > 0.")
        if not cfg.priv_warmup_stage:
            raise ValueError(
                "aux_sync_priv_gate=True requires a non-empty priv_warmup_stage "
                "so aux_scale synchronizes with a real Critic priv_gate ramp."
            )
    if float(cfg.aux_est_coef) > 0.0:
        if not cfg.use_privileged_critic:
            raise ValueError("aux_est_coef > 0 requires use_privileged_critic=True.")
        if cfg.oracle_actor:
            raise ValueError("aux_est_coef > 0 cannot be combined with oracle_actor=True.")
        if (
            not cfg.aux_sync_priv_gate
            and cfg.aux_est_warmup_stage
            and cfg.aux_est_warmup_stage not in cfg.curriculum_stages
        ):
            raise ValueError(
                f"aux_est_warmup_stage '{cfg.aux_est_warmup_stage}' must be in curriculum_stages {cfg.curriculum_stages}."
            )


def _full_checkpoint_payload(agent: ActorCritic, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "format": "marine_visdock_training_full_v1",
        "obs_dim": agent.obs_dim,
        "act_dim": agent.act_dim,
        "privileged_dim": agent.privileged_dim,
        "hidden_dims": list(agent.hidden_dims),
        "critic_hidden_dims": list(agent.critic_hidden_dims),
        "critic_arch": agent.critic_arch,
        "activation": agent.activation,
        "use_layer_norm": agent.use_layer_norm,
        "use_obs_norm": agent.use_obs_norm,
        "obs_norm_dim": agent.obs_norm_dim,
        "oracle_priv_dim": agent.actor_priv_dim,
        "aux_out_dim": agent.aux_out_dim,
        "aux_hidden_dim": agent.aux_hidden_dim,
        "aux_mode": agent.aux_mode,
        "est_out_dim": agent.actor.est_out_dim,
        "est_hidden_dims": list(agent.actor.est_hidden_dims),
        "est_clip": float(agent.actor.est_clip),
        "model_state_dict": agent.state_dict(),
        "meta": meta,
    }


def _save_best_checkpoints(
    save_root: Path,
    agent: ActorCritic,
    meta: dict[str, Any],
) -> None:
    """持久化保存当前最佳独立 Actor 权重及完整训练态权重。"""
    torch.save(agent.actor_checkpoint_payload(meta), save_root / "best_actor.pt")
    torch.save(_full_checkpoint_payload(agent, meta), save_root / "best_full.pt")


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
                    if agent.actor_priv_dim > 0:
                        actor_obs = np.concatenate(
                            [obs, np.asarray(last_info["privileged_obs"], dtype=np.float32)], axis=0
                        )
                    else:
                        actor_obs = obs
                    act = agent.actor.act_deterministic(actor_obs, device=device)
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
    val_env_factory: Callable[[int, str], gym.Env] | None = None,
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
            val_env = (val_env_factory or env_factory)(999, cfg.curriculum_stages[-1])
            if hasattr(val_env, "set_dr_scale"):
                val_env.set_dr_scale(1.0)

        obs_dim = int(np.prod(envs.single_observation_space.shape))
        act_dim = int(np.prod(envs.single_action_space.shape))
        try:
            env_single_obs_dim = int(envs.get_attr("single_obs_dim")[0])
        except Exception:
            env_single_obs_dim = obs_dim
        try:
            env_history_lags = [int(x) for x in envs.get_attr("history_lags")[0]]
        except Exception:
            h_est = max(1, obs_dim // max(1, env_single_obs_dim))
            env_history_lags = list(range(h_est))

        obs_np, infos = envs.reset(seed=cfg.seed)
        priv_np = np.asarray(infos["privileged_obs"], dtype=np.float32)
        priv_dim = int(priv_np.shape[-1]) if cfg.use_privileged_critic else 0
        try:
            raw_static_slice = envs.get_attr("privileged_static_slice")[0]
            priv_static_slice = (int(raw_static_slice[0]), int(raw_static_slice[1]))
        except Exception:
            priv_static_slice = (0, min(5, priv_dim))
        try:
            env_priv_mode = str(envs.get_attr("privileged_obs_mode")[0])
        except Exception:
            env_priv_mode = "v1"
        try:
            env_aux_target_mode = str(envs.get_attr("aux_target_mode")[0])
        except Exception:
            env_aux_target_mode = "default"

        aux_target_indices: tuple[int, ...] = ()
        aux_target_names: tuple[str, ...] = ()
        if cfg.aux_est_coef > 0.0 and priv_dim > 0:
            try:
                raw_aux_idx = envs.get_attr("aux_target_indices")[0]
                aux_target_indices = tuple(int(i) for i in raw_aux_idx)
            except Exception as exc:
                if env_priv_mode == "v2":
                    raise RuntimeError(
                        "Failed to read aux_target_indices from v2 privileged env; refusing unsafe 0..5 fallback."
                    ) from exc
                aux_target_indices = tuple(range(min(6, priv_dim)))
            try:
                raw_aux_names = envs.get_attr("aux_target_names")[0]
                aux_target_names = tuple(str(n) for n in raw_aux_names)
            except Exception:
                aux_target_names = tuple(f"aux_{i}" for i in range(len(aux_target_indices)))
            if len(aux_target_names) != len(aux_target_indices):
                aux_target_names = tuple(f"aux_{i}" for i in range(len(aux_target_indices)))
            if any(i < 0 or i >= priv_dim for i in aux_target_indices):
                raise ValueError(
                    f"aux_target_indices {aux_target_indices} out of bounds for priv_dim={priv_dim}."
                )
        aux_idx_tensor = (
            torch.as_tensor(aux_target_indices, dtype=torch.long, device=device)
            if aux_target_indices
            else None
        )

        agent = ActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            privileged_dim=priv_dim,
            hidden_dims=cfg.hidden_dims,
            init_log_std=cfg.init_log_std,
            critic_hidden_dims=cfg.critic_hidden_dims,
            critic_arch=cfg.critic_arch,
            activation=cfg.activation,
            use_layer_norm=cfg.use_layer_norm,
            use_obs_norm=cfg.use_obs_norm,
            obs_norm_dim=env_single_obs_dim,
            oracle_actor=cfg.oracle_actor,
            priv_static_slice=priv_static_slice,
            priv_static_noise_std=cfg.priv_static_noise_std,
            priv_static_dropout=cfg.priv_static_dropout,
            aux_out_dim=len(aux_target_indices),
            aux_mode=cfg.aux_mode,
        ).to(device)
        obs_rms = RunningMeanStd(shape=(env_single_obs_dim,)) if cfg.use_obs_norm else None
        return_rms = RunningMeanStd(shape=()) if cfg.normalize_returns else None
        if obs_rms is not None:
            obs_rms.update(obs_np[:, -env_single_obs_dim:])
            agent.actor.set_obs_norm(obs_rms.mean, obs_rms.var, obs_rms.count)
        if cfg.resume_from:
            ckpt = torch.load(Path(cfg.resume_from), map_location=device, weights_only=False)
            agent.load_state_dict(ckpt["model_state_dict"])
            if verbose:
                print(f"[PPO] Resumed weights from: {cfg.resume_from}", flush=True)
        # Actor / Critic / 显式 obs_estimator 各自采用独立优化器与独立梯度裁剪，彻底解耦梯度干扰
        if agent.actor.obs_estimator is not None:
            actor_params = list(agent.actor.mean_net.parameters()) + [agent.actor_logstd]
            est_params = list(agent.actor.obs_estimator.parameters())
            est_optimizer: torch.optim.Optimizer | None = torch.optim.Adam(
                est_params,
                lr=cfg.learning_rate * cfg.est_lr_ratio,
                eps=1e-5,
                weight_decay=1e-4,
            )
        else:
            actor_params = list(agent.actor.parameters()) + [agent.actor_logstd]
            if agent.aux_head is not None:
                actor_params = actor_params + list(agent.aux_head.parameters())
            est_params = []
            est_optimizer = None
        critic_params = list(agent.critic.parameters())
        actor_optimizer = torch.optim.Adam(actor_params, lr=cfg.learning_rate, eps=1e-5)
        critic_optimizer = torch.optim.Adam(
            critic_params, lr=cfg.learning_rate * cfg.critic_lr_ratio, eps=1e-5
        )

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
        final_stage_start_update: int | None = None
        priv_warmup_stage_idx: int | None = (
            cfg.curriculum_stages.index(cfg.priv_warmup_stage)
            if (priv_dim > 0 and cfg.priv_warmup_stage)
            else None
        )
        priv_warmup_start_update: int | None = None
        aux_warmup_stage_idx: int | None = (
            cfg.curriculum_stages.index(cfg.aux_est_warmup_stage)
            if (agent.aux_head is not None and not cfg.aux_sync_priv_gate and cfg.aux_est_warmup_stage)
            else None
        )

        if verbose:
            mode_tag = (
                "oracle"
                if cfg.oracle_actor
                else ("priv_critic" if cfg.use_privileged_critic else "sym")
            )
            aux_sync_suffix = ",sync" if cfg.aux_sync_priv_gate else ""
            aux_decay_suffix = (
                f",cos->{cfg.aux_decay_end_scale:g}"
                if float(cfg.aux_decay_end_scale) < 1.0
                else ""
            )
            if agent.actor.obs_estimator is not None:
                aux_tag = f" exp_est({len(aux_target_indices)}d/{env_aux_target_mode},lrx={cfg.est_lr_ratio:g})"
            elif agent.aux_head is not None:
                aux_tag = f" aux={cfg.aux_est_coef:g}({len(aux_target_indices)}d/{env_aux_target_mode}{aux_sync_suffix}{aux_decay_suffix})"
            else:
                aux_tag = ""
            pre_std_tag = (
                f" | pre_min_std={cfg.pre_final_min_std:g}"
                if float(cfg.pre_final_min_std) > 0.0
                else ""
            )
            timeout_tag = (
                f" | timeout={cfg.timeout_credit_mode}"
                if str(cfg.timeout_credit_mode).lower().strip() != "bootstrap"
                else ""
            )
            skip_val_tag = " | skip_val_ineligible=True" if cfg.skip_val_ineligible else ""
            print(
                f"[PPO] Start '{cfg.exp_name}' | mode={mode_tag} | device={device} | "
                f"envs={cfg.num_envs} | updates={num_updates} ({num_updates * batch_size:,} steps) | "
                f"actor={list(agent.hidden_dims)}{aux_tag} critic={list(agent.critic_hidden_dims)}({agent.critic_arch},p={priv_dim}/{env_priv_mode}) "
                f"act={agent.activation} ln={agent.use_layer_norm} obsnorm={agent.use_obs_norm}{pre_std_tag}{timeout_tag}{skip_val_tag} | "
                f"lags={env_history_lags} | stages={list(cfg.curriculum_stages)}",
                flush=True,
            )

        pre_final_min_log_std = (
            max(-2.5, float(np.log(cfg.pre_final_min_std)))
            if float(cfg.pre_final_min_std) > 0.0
            else -2.5
        )

        for update in range(1, num_updates + 1):
            in_final_stage_now = stage_idx + 1 >= len(cfg.curriculum_stages)
            if in_final_stage_now and final_stage_start_update is None:
                final_stage_start_update = update

            if pre_final_min_log_std > -2.5 and not in_final_stage_now:
                agent.set_min_log_std(pre_final_min_log_std)
                agent.clamp_actor_logstd_()
            else:
                agent.set_min_log_std(-2.5)

            if cfg.lr_decay_after_final_stage:
                if final_stage_start_update is None:
                    decay_progress = 0.0
                else:
                    span = max(1, num_updates - final_stage_start_update)
                    decay_progress = min(
                        1.0, max(0.0, float(update - final_stage_start_update) / float(span))
                    )
            else:
                decay_progress = (
                    float(update - 1) / float(max(num_updates, 1)) if num_updates > 1 else 0.0
                )

            if cfg.anneal_lr:
                lr_now = cfg.learning_rate + decay_progress * (
                    cfg.min_learning_rate - cfg.learning_rate
                )
            else:
                lr_now = cfg.learning_rate
            critic_lr_now = lr_now * cfg.critic_lr_ratio
            actor_optimizer.param_groups[0]["lr"] = lr_now
            critic_optimizer.param_groups[0]["lr"] = critic_lr_now
            if est_optimizer is not None:
                est_optimizer.param_groups[0]["lr"] = lr_now * cfg.est_lr_ratio

            if cfg.ent_coef_end is not None:
                ent_now = cfg.ent_coef + decay_progress * (cfg.ent_coef_end - cfg.ent_coef)
            else:
                ent_now = cfg.ent_coef

            if priv_warmup_stage_idx is not None:
                if stage_idx < priv_warmup_stage_idx:
                    priv_gate = 0.0
                else:
                    if priv_warmup_start_update is None:
                        priv_warmup_start_update = update
                    if cfg.priv_warmup_updates <= 0:
                        priv_gate = 1.0
                    else:
                        priv_gate = min(
                            1.0,
                            float(update - priv_warmup_start_update + 1)
                            / float(cfg.priv_warmup_updates),
                        )
            else:
                priv_gate = 1.0
            agent.set_priv_gate(priv_gate)

            if agent.actor.obs_estimator is not None:
                aux_scale = 1.0
            elif agent.aux_head is None:
                aux_scale = 0.0
            elif cfg.aux_sync_priv_gate:
                aux_scale = float(priv_gate)
            elif aux_warmup_stage_idx is None:
                aux_scale = 1.0
            elif stage_idx < aux_warmup_stage_idx:
                aux_scale = 0.0
            elif stage_idx == aux_warmup_stage_idx:
                aux_scale = float(cfg.aux_est_warmup_scale)
            else:
                aux_scale = 1.0

            if agent.aux_head is not None and float(cfg.aux_decay_end_scale) < 1.0 and decay_progress > 0.0:
                aux_end = float(cfg.aux_decay_end_scale)
                aux_cos = aux_end + (1.0 - aux_end) * 0.5 * (1.0 + float(np.cos(np.pi * decay_progress)))
                aux_scale *= aux_cos

            # ---------- 1. 收集 Rollout 轨迹 ----------
            rollout_obs_frames: list[np.ndarray] = []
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
                if obs_rms is not None:
                    rollout_obs_frames.append(next_obs_np[:, -env_single_obs_dim:].copy())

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
                        if obs_rms is not None and final_mask[i]:
                            rollout_obs_frames.append(
                                np.asarray(infos["final_obs"][i], dtype=np.float32)[
                                    -env_single_obs_dim:
                                ][None, :]
                            )
                        if trunc_np[i] and not term_np[i] and final_mask[i]:
                            ev_trunc = str(final_info["event"][i]) if "event" in final_info else "unknown"
                            is_finite_timeout = (
                                str(cfg.timeout_credit_mode).lower().strip() == "finite"
                                and ev_trunc == "timeout"
                            )
                            if is_finite_timeout:
                                # R5 有限期截止信用：35s 硬截止后无未来延续收益；若合用 R1 则精确扣回末态势能
                                if "r1_potential_next" in final_info:
                                    r1_pot_final = float(final_info["r1_potential_next"][i])
                                    if r1_pot_final != 0.0:
                                        reward_boot[i] -= cfg.gamma * r1_pot_final
                            else:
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

            if return_rms is not None:
                return_rms.update(b_returns.detach().cpu().numpy())
                ret_scale = max(0.5, float(np.sqrt(return_rms.var)))
            else:
                ret_scale = 1.0

            b_inds = np.arange(batch_size)
            sum_pg_loss = 0.0
            sum_v_loss = 0.0
            sum_v_mae_raw = 0.0
            sum_ent = 0.0
            sum_approx_kl = 0.0
            sum_clip_frac = 0.0
            sum_mean_out = 0.0
            sum_aux_loss = 0.0
            sum_aux_mae_vec = (
                torch.zeros(len(aux_target_indices), dtype=torch.float32, device=device)
                if aux_idx_tensor is not None
                else None
            )
            total_samples_seen = 0
            epochs_run = 0
            kl_stopped = False

            for _ in range(cfg.update_epochs):
                np.random.shuffle(b_inds)
                ep_kl_weighted = 0.0
                ep_samples = 0
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = b_inds[start : start + minibatch_size]
                    mb_n = len(mb_inds)
                    mb_priv = b_priv[mb_inds] if b_priv is not None else None
                    action_mean, _, probs, newvalue, aux_pred = (
                        agent.get_distribution_value_and_aux(
                            b_obs[mb_inds], mb_priv, apply_priv_reg=True
                        )
                    )
                    newlogprob = probs.log_prob(b_actions[mb_inds]).sum(dim=-1)
                    entropy = probs.entropy().sum(dim=-1)
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                        clip_frac = float(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())
                        mean_out_frac = float((action_mean.abs() > 1.0).float().mean().item())

                    mb_adv = b_advantages[mb_inds]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_err = newvalue - b_returns[mb_inds]
                    v_scaled = v_err / ret_scale
                    if cfg.use_huber_vloss:
                        v_loss = F.smooth_l1_loss(
                            v_scaled, torch.zeros_like(v_scaled), beta=cfg.huber_beta
                        )
                    elif cfg.clip_vloss:
                        v_loss_unclipped = v_scaled ** 2
                        v_clipped = b_values[mb_inds] + torch.clamp(
                            newvalue - b_values[mb_inds], -cfg.clip_coef, cfg.clip_coef
                        )
                        v_loss_clipped = ((v_clipped - b_returns[mb_inds]) / ret_scale) ** 2
                        v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                    else:
                        v_loss = 0.5 * (v_scaled ** 2).mean()

                    entropy_loss = entropy.mean()
                    if cfg.action_mean_bound_coef > 0.0:
                        bound_loss = (torch.relu(action_mean.abs() - 1.0) ** 2).mean()
                    else:
                        bound_loss = action_mean.new_tensor(0.0)
                    actor_loss = pg_loss - ent_now * entropy_loss + cfg.action_mean_bound_coef * bound_loss
                    est_loss_to_step: torch.Tensor | None = None
                    if (
                        aux_pred is not None
                        and mb_priv is not None
                        and aux_idx_tensor is not None
                        and sum_aux_mae_vec is not None
                    ):
                        aux_target = mb_priv[:, aux_idx_tensor]
                        if est_optimizer is not None:
                            est_loss_to_step = F.smooth_l1_loss(aux_pred, aux_target, beta=0.5)
                            aux_loss = est_loss_to_step
                        elif aux_scale > 0.0:
                            aux_loss = F.smooth_l1_loss(aux_pred, aux_target, beta=0.5)
                            actor_loss = actor_loss + (cfg.aux_est_coef * aux_scale) * aux_loss
                        else:
                            with torch.no_grad():
                                aux_loss = F.smooth_l1_loss(aux_pred, aux_target, beta=0.5)
                        with torch.no_grad():
                            sum_aux_loss += float(aux_loss.detach().item()) * mb_n
                            sum_aux_mae_vec += (aux_pred.detach() - aux_target).abs().sum(dim=0)
                    critic_loss = cfg.vf_coef * v_loss

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
                    actor_optimizer.step()
                    if agent._min_log_std > -2.5:
                        agent.clamp_actor_logstd_()

                    if est_optimizer is not None and est_loss_to_step is not None:
                        est_optimizer.zero_grad()
                        est_loss_to_step.backward()
                        nn.utils.clip_grad_norm_(est_params, cfg.max_grad_norm)
                        est_optimizer.step()

                    critic_optimizer.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm)
                    critic_optimizer.step()

                    ep_kl_weighted += approx_kl * mb_n
                    ep_samples += mb_n
                    sum_pg_loss += float(pg_loss.item()) * mb_n
                    sum_v_loss += float(v_loss.item()) * mb_n
                    sum_v_mae_raw += float(v_err.detach().abs().mean().item()) * mb_n
                    sum_ent += float(entropy_loss.item()) * mb_n
                    sum_approx_kl += approx_kl * mb_n
                    sum_clip_frac += clip_frac * mb_n
                    sum_mean_out += mean_out_frac * mb_n
                    total_samples_seen += mb_n

                epochs_run += 1
                epoch_mean_kl = ep_kl_weighted / max(1, ep_samples)
                if cfg.target_kl is not None and epoch_mean_kl > cfg.target_kl:
                    kl_stopped = True
                    break

            # 本轮 PPO 更新完全结束后再刷新观测归一化缓冲区，保证采样与更新阶段输入尺度严格一致
            if obs_rms is not None and rollout_obs_frames:
                obs_rms.update(np.concatenate(rollout_obs_frames, axis=0))
                agent.actor.set_obs_norm(obs_rms.mean, obs_rms.var, obs_rms.count)

            denom = float(max(1, total_samples_seen))
            last_pg_loss = sum_pg_loss / denom
            last_v_loss = sum_v_loss / denom
            last_v_mae_raw = sum_v_mae_raw / denom
            last_ent = sum_ent / denom
            last_approx_kl = sum_approx_kl / denom
            last_clip_frac = sum_clip_frac / denom
            last_mean_out = sum_mean_out / denom
            if sum_aux_mae_vec is not None:
                last_aux_loss = sum_aux_loss / denom
                aux_mae_arr = (sum_aux_mae_vec / denom).detach().cpu().numpy()
                last_aux_mae = float(np.mean(aux_mae_arr))
                last_aux_mae_by_dim = {
                    name: round(float(val), 4)
                    for name, val in zip(aux_target_names, aux_mae_arr)
                }
            else:
                last_aux_loss = 0.0
                last_aux_mae = 0.0
                last_aux_mae_by_dim = {}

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
            cur_std = float(
                torch.exp(torch.clamp(agent.actor_logstd, agent._min_log_std, 0.5)).mean().item()
            )
            cur_min_std = float(np.exp(agent._min_log_std))
            writer.add_scalar("losses/policy_loss", last_pg_loss, global_step)
            writer.add_scalar("losses/value_loss", last_v_loss, global_step)
            writer.add_scalar("losses/value_mae_raw", last_v_mae_raw, global_step)
            writer.add_scalar("losses/explained_variance", explained_var, global_step)
            writer.add_scalar("losses/entropy", last_ent, global_step)
            writer.add_scalar("losses/approx_kl", last_approx_kl, global_step)
            writer.add_scalar("losses/clip_frac", last_clip_frac, global_step)
            writer.add_scalar("charts/actor_lr", lr_now, global_step)
            writer.add_scalar("charts/critic_lr", critic_lr_now, global_step)
            writer.add_scalar("charts/ent_coef", ent_now, global_step)
            writer.add_scalar("charts/action_std", cur_std, global_step)
            writer.add_scalar("charts/mean_out_frac", last_mean_out, global_step)
            writer.add_scalar("charts/priv_gate", priv_gate, global_step)
            if sum_aux_mae_vec is not None:
                writer.add_scalar("losses/aux_loss", last_aux_loss, global_step)
                writer.add_scalar("charts/aux_mae", last_aux_mae, global_step)
                writer.add_scalar("charts/aux_scale", aux_scale, global_step)
                for aux_k, aux_v in last_aux_mae_by_dim.items():
                    writer.add_scalar(f"aux_mae/{aux_k}", aux_v, global_step)

            record = {
                "update": update,
                "global_step": global_step,
                "stage": current_stage,
                "stage_idx": stage_idx,
                "dr_scale": cur_dr_scale,
                "priv_gate": float(priv_gate),
                "episodes": total_episodes,
                "mean_return": mean_ret,
                "success_rate": succ_rate,
                "crash_rate": crash_rate,
                "terminal_dist_m": mean_dist,
                "terminal_yaw_err_deg": mean_yaw,
                "max_fender_force_n": mean_fender,
                "pg_loss": last_pg_loss,
                "v_loss": last_v_loss,
                "value_mae_raw": last_v_mae_raw,
                "return_scale": ret_scale,
                "explained_var": explained_var,
                "entropy": last_ent,
                "approx_kl": last_approx_kl,
                "clip_frac": last_clip_frac,
                "mean_out_frac": last_mean_out,
                "epochs_run": epochs_run,
                "kl_stopped": kl_stopped,
                "actor_lr": lr_now,
                "critic_lr": critic_lr_now,
                "ent_coef": ent_now,
                "action_std": cur_std,
                "min_action_std": cur_min_std,
                "sps": sps,
            }
            if sum_aux_mae_vec is not None:
                record["aux_scale"] = float(aux_scale)
                record["aux_loss"] = float(last_aux_loss)
                record["aux_mae"] = float(last_aux_mae)
                record["aux_mae_by_dim"] = last_aux_mae_by_dim
            history.append(record)

            base_env_meta = {
                "history_len": len(env_history_lags),
                "history_lags": list(env_history_lags),
                "single_obs_dim": env_single_obs_dim,
                "activation": agent.activation,
                "use_layer_norm": agent.use_layer_norm,
                "use_obs_norm": agent.use_obs_norm,
                "oracle_actor": cfg.oracle_actor,
                "privileged_obs_mode": env_priv_mode,
                "critic_arch": agent.critic_arch,
                "aux_est_coef": float(cfg.aux_est_coef),
                "aux_mode": agent.aux_mode,
                "aux_target_mode": env_aux_target_mode,
                "aux_target_names": list(aux_target_names),
                "explicit_est_dim": int(agent.actor.est_out_dim),
                "pre_final_min_std": float(cfg.pre_final_min_std),
                "timeout_credit_mode": str(cfg.timeout_credit_mode).lower().strip(),
                "skip_val_ineligible": bool(cfg.skip_val_ineligible),
            }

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
                        **base_env_meta,
                        "exp_name": cfg.exp_name,
                        "stage": current_stage,
                        "global_step": global_step,
                        "success_rate": succ_rate,
                        "mean_return": mean_ret,
                        "explained_var": explained_var,
                        "use_privileged_critic": cfg.use_privileged_critic,
                        "privileged_dim": priv_dim,
                    }
                    _save_best_checkpoints(save_root, agent, meta)

            if verbose and (update == 1 or update % cfg.log_interval_updates == 0 or update == num_updates):
                gate_info = f" | gate={priv_gate:.2f}" if priv_warmup_stage_idx is not None else ""
                aux_info = (
                    f" | aux={last_aux_mae:.3f}(s={aux_scale:.2f})"
                    if sum_aux_mae_vec is not None
                    else ""
                )
                print(
                    f"[Upd {update:3d}/{num_updates} | step {global_step:7d} | {current_stage:13s}] "
                    f"ret={mean_ret:6.2f} | succ={succ_rate*100:5.1f}% | crash={crash_rate*100:4.1f}% | "
                    f"dist={mean_dist:4.2f}m | vloss={last_v_loss:5.3f}(mae={last_v_mae_raw:4.2f}) | "
                    f"ev={explained_var:5.2f} | std={cur_std:.2f} | kl={last_approx_kl:.4f}(ep={epochs_run}) | "
                    f"lr={lr_now:.1e}{gate_info}{aux_info} | sps={sps}",
                    flush=True,
                )

            if val_env is not None and (
                update % cfg.val_interval_updates == 0 or update == num_updates
            ):
                progress_frac = float(update) / float(max(1, num_updates))
                in_final_stage = stage_idx + 1 >= len(cfg.curriculum_stages)
                eligible_for_best = (
                    progress_frac >= float(cfg.val_min_progress) and in_final_stage
                ) or (update == num_updates and best_val_score == -float("inf"))

                if cfg.skip_val_ineligible and (not eligible_for_best) and (update != num_updates):
                    val_stats = None
                else:
                    val_stats = _evaluate_fixed_val(
                        val_env=val_env,
                        agent=agent,
                        device=device,
                        sea_state_counts=cfg.val_sea_state_counts,
                        val_seed_base=cfg.val_seed_base,
                    )

                if val_stats is not None:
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

                    is_best = eligible_for_best and (val_score > best_val_score)
                    if is_best:
                        best_val_score = val_score
                        meta = {
                            **cfg.extra_meta,
                            **base_env_meta,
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
                            "val_min_progress": float(cfg.val_min_progress),
                        }
                        _save_best_checkpoints(save_root, agent, meta)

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
                            "eligible_for_best": eligible_for_best,
                            "is_best": is_best,
                        }
                    )
                    if verbose:
                        if is_best:
                            best_tag = " | BEST*"
                        elif not eligible_for_best:
                            best_tag = " | (warmup)"
                        else:
                            best_tag = ""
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
            "history_len": len(env_history_lags),
            "history_lags": list(env_history_lags),
            "single_obs_dim": env_single_obs_dim,
            "activation": agent.activation,
            "use_layer_norm": agent.use_layer_norm,
            "use_obs_norm": agent.use_obs_norm,
            "oracle_actor": cfg.oracle_actor,
            "privileged_obs_mode": env_priv_mode,
            "critic_arch": agent.critic_arch,
            "aux_est_coef": float(cfg.aux_est_coef),
            "aux_mode": agent.aux_mode,
            "aux_target_mode": env_aux_target_mode,
            "aux_target_names": list(aux_target_names),
            "explicit_est_dim": int(agent.actor.est_out_dim),
            "pre_final_min_std": float(cfg.pre_final_min_std),
            "timeout_credit_mode": str(cfg.timeout_credit_mode).lower().strip(),
            "skip_val_ineligible": bool(cfg.skip_val_ineligible),
            "exp_name": cfg.exp_name,
            "stage": current_stage,
            "global_step": global_step,
            "success_rate": float(np.mean(recent_success)) if recent_success else 0.0,
            "mean_return": float(np.mean(recent_returns)) if recent_returns else 0.0,
            "use_privileged_critic": cfg.use_privileged_critic,
            "privileged_dim": priv_dim,
        }
        torch.save(agent.actor_checkpoint_payload(final_meta), save_root / "last_actor.pt")
        torch.save(_full_checkpoint_payload(agent, final_meta), save_root / "last_full.pt")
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
