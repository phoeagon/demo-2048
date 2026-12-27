"""Neural network and Afterstate Double-TD training package for 2048."""

from __future__ import annotations

from typing import Any

from .config import PRESETS, ModelConfig, TrainConfig, get_preset
from .symmetry import NUM_SYMMETRIES, transform_board_py

_TORCH_EXPORTS = {
    "AfterstateAgent": (".agent", "AfterstateAgent"),
    "Board2048Net": (".model", "Board2048Net"),
    "ReplayBuffer": (".replay", "ReplayBuffer"),
    "ResidualBlock2048": (".model", "ResidualBlock2048"),
    "Trainer": (".train", "Trainer"),
    "TransitionBatch": (".replay", "TransitionBatch"),
    "all_d4_symmetries_torch": (".symmetry", "all_d4_symmetries_torch"),
    "random_d4_augment_torch": (".symmetry", "random_d4_augment_torch"),
    "select_device": (".train", "select_device"),
    "transform_board_torch": (".symmetry", "transform_board_torch"),
}

__all__ = [
    "ModelConfig",
    "NUM_SYMMETRIES",
    "PRESETS",
    "TrainConfig",
    "get_preset",
    "transform_board_py",
    *_TORCH_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    target = _TORCH_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name, __name__)
    return getattr(module, attr_name)
