"""Configuration dataclasses and presets for 2048 neural network training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

from ..engine import DEFAULT_SIZE


@dataclass
class ModelConfig:
    """Architecture hyperparameters for Board2048Net."""

    size: int = DEFAULT_SIZE
    num_channels: int = 18
    channels: int = 128
    num_blocks: int = 4
    head_channels: int = 32
    head_hidden: int = 128
    norm_groups: int = 8
    use_line_context: bool = True

    def __post_init__(self) -> None:
        if self.size < 2:
            raise ValueError(f"size must be >= 2, got {self.size}.")
        if self.num_channels < 2:
            raise ValueError(f"num_channels must be >= 2, got {self.num_channels}.")
        if self.channels < 1:
            raise ValueError(f"channels must be >= 1, got {self.channels}.")
        if self.use_line_context and self.channels % 4 != 0:
            raise ValueError(
                f"channels ({self.channels}) must be divisible by 4 when use_line_context=True."
            )
        if self.norm_groups < 1 or self.channels % self.norm_groups != 0:
            raise ValueError(
                f"channels ({self.channels}) must be divisible by norm_groups ({self.norm_groups})."
            )
        if self.head_channels < 1 or self.head_channels % self.norm_groups != 0:
            raise ValueError(
                f"head_channels ({self.head_channels}) must be divisible by norm_groups ({self.norm_groups})."
            )
        if self.num_blocks < 0:
            raise ValueError(f"num_blocks must be >= 0, got {self.num_blocks}.")
        if self.head_hidden < 1:
            raise ValueError(f"head_hidden must be >= 1, got {self.head_hidden}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclass
class TrainConfig:
    """Hyperparameters for Afterstate Double-TD reinforcement learning."""

    num_envs: int = 16
    total_env_steps: int = 1_000_000
    warmup_steps: int = 10_000
    train_every_env_steps: int = 16
    updates_per_step: int = 4

    batch_size: int = 256
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    huber_beta: float = 1.0

    gamma: float = 0.99
    reward_scale: float = 1.0 / 2048.0
    double_td: bool = True
    target_tau: float = 0.005
    replay_capacity: int = 200_000
    augment_symmetry: bool = True

    eps_start: float = 0.12
    eps_end: float = 0.005
    eps_decay_steps: int = 150_000
    stratified_eps: bool = True
    use_amp: bool = True

    eval_every_steps: int = 25_000
    eval_episodes: int = 20
    eval_symmetry_avg: bool = False
    log_every_steps: int = 5_000

    save_dir: str = "checkpoints"
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {self.num_envs}.")
        if self.total_env_steps < 1:
            raise ValueError(f"total_env_steps must be >= 1, got {self.total_env_steps}.")
        if self.warmup_steps < 1:
            raise ValueError(f"warmup_steps must be >= 1, got {self.warmup_steps}.")
        if self.train_every_env_steps < 1:
            raise ValueError(
                f"train_every_env_steps must be >= 1, got {self.train_every_env_steps}."
            )
        if self.updates_per_step < 1:
            raise ValueError(f"updates_per_step must be >= 1, got {self.updates_per_step}.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.replay_capacity < self.batch_size:
            raise ValueError(
                f"replay_capacity ({self.replay_capacity}) must be >= batch_size ({self.batch_size})."
            )
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}.")
        if self.reward_scale <= 0.0:
            raise ValueError(f"reward_scale must be > 0, got {self.reward_scale}.")
        if not (0.0 < self.target_tau <= 1.0):
            raise ValueError(f"target_tau must be in (0, 1], got {self.target_tau}.")
        if not (0.0 <= self.eps_end <= self.eps_start <= 1.0):
            raise ValueError("Expected 0 <= eps_end <= eps_start <= 1.")
        if self.eps_decay_steps < 1:
            raise ValueError(f"eps_decay_steps must be >= 1, got {self.eps_decay_steps}.")
        if self.lr <= 0.0 or self.min_lr < 0.0 or self.min_lr > self.lr:
            raise ValueError("Expected 0 <= min_lr <= lr and lr > 0.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


PRESETS: dict[str, tuple[ModelConfig, TrainConfig]] = {
    "fast_cpu": (
        ModelConfig(
            channels=64,
            num_blocks=2,
            head_channels=16,
            head_hidden=64,
            norm_groups=8,
            use_line_context=True,
        ),
        TrainConfig(
            num_envs=8,
            total_env_steps=200_000,
            warmup_steps=4_000,
            train_every_env_steps=16,
            updates_per_step=2,
            batch_size=128,
            lr=5e-4,
            min_lr=5e-5,
            replay_capacity=50_000,
            eps_start=0.15,
            eps_end=0.01,
            eps_decay_steps=100_000,
            eval_every_steps=20_000,
            eval_episodes=16,
            log_every_steps=5_000,
            device="auto",
        ),
    ),
    "default_m4": (
        ModelConfig(
            channels=128,
            num_blocks=4,
            head_channels=32,
            head_hidden=128,
            norm_groups=8,
            use_line_context=True,
        ),
        TrainConfig(
            num_envs=32,
            total_env_steps=1_000_000,
            warmup_steps=10_000,
            train_every_env_steps=32,
            updates_per_step=2,
            batch_size=256,
            lr=3e-4,
            min_lr=3e-5,
            replay_capacity=200_000,
            eps_start=0.12,
            eps_end=0.005,
            eps_decay_steps=150_000,
            stratified_eps=True,
            use_amp=True,
            eval_every_steps=25_000,
            eval_episodes=20,
            log_every_steps=5_000,
            device="auto",
        ),
    ),
    "m4_2": (
        ModelConfig(
            channels=128,
            num_blocks=4,
            head_channels=32,
            head_hidden=128,
            norm_groups=8,
            use_line_context=True,
        ),
        TrainConfig(
            num_envs=32,
            total_env_steps=1_000_000,
            warmup_steps=10_000,
            train_every_env_steps=32,
            updates_per_step=2,
            batch_size=256,
            gamma=0.995,
            lr=3e-4,
            min_lr=3e-5,
            replay_capacity=200_000,
            eps_start=0.12,
            eps_end=0.005,
            eps_decay_steps=150_000,
            stratified_eps=True,
            use_amp=True,
            eval_every_steps=25_000,
            eval_episodes=20,
            log_every_steps=5_000,
            device="auto",
        ),
    ),
    "strong": (
        ModelConfig(
            channels=192,
            num_blocks=6,
            head_channels=32,
            head_hidden=256,
            norm_groups=8,
            use_line_context=True,
        ),
        TrainConfig(
            num_envs=32,
            total_env_steps=5_000_000,
            warmup_steps=25_000,
            train_every_env_steps=32,
            updates_per_step=2,
            batch_size=512,
            lr=2e-4,
            min_lr=1e-5,
            replay_capacity=500_000,
            gamma=0.995,
            eps_start=0.12,
            eps_end=0.002,
            eps_decay_steps=500_000,
            stratified_eps=True,
            use_amp=True,
            eval_every_steps=50_000,
            eval_episodes=40,
            eval_symmetry_avg=True,
            log_every_steps=10_000,
            device="auto",
        ),
    ),
}


def get_preset(name: str) -> tuple[ModelConfig, TrainConfig]:
    """Return fresh copies of (ModelConfig, TrainConfig) for the named preset."""
    if name not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset {name!r}; expected one of: {valid}.")
    model_cfg, train_cfg = PRESETS[name]
    return ModelConfig.from_dict(model_cfg.to_dict()), TrainConfig.from_dict(train_cfg.to_dict())
