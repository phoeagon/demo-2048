"""PyTorch residual neural network with row/column line context for 2048."""

from __future__ import annotations

from typing import Any

from .config import ModelConfig

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised in stdlib-only envs
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch is required for game2048.nn. Install with: pip install -e '.[train]'"
        )


if _HAS_TORCH:

    class ResidualBlock2048(nn.Module):
        """Standard pre-activation-free 3x3 residual block using GroupNorm + SiLU."""

        def __init__(self, channels: int, norm_groups: int = 8) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.norm1 = nn.GroupNorm(norm_groups, channels)
            self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.norm2 = nn.GroupNorm(norm_groups, channels)
            self.act = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.act(self.norm1(self.conv1(x)))
            out = self.norm2(self.conv2(out))
            return self.act(x + out)


    class Board2048Net(nn.Module):
        """Afterstate value network V(s') tailored for 4x4 2048 boards.

        Inputs:
            - Integer exponent tensor of shape `(B, size, size)` or `(size, size)`,
              where 0 = empty cell and k = 2^k (converted internally to one-hot).
            - Or float one-hot tensor of shape `(B, num_channels, size, size)`.
        Outputs:
            - float32 scalar value tensor of shape `(B,)` (or `()` for 2D input).
        """

        def __init__(self, config: ModelConfig) -> None:
            super().__init__()
            self.config = config
            c = config.channels
            s = config.size
            in_ch = config.num_channels
            ng = config.norm_groups

            self.use_line_context = config.use_line_context
            if self.use_line_context:
                local_ch = c // 2
                line_ch = c // 4
                self.stem_local = nn.Conv2d(in_ch, local_ch, kernel_size=3, padding=1, bias=False)
                self.stem_row = nn.Conv2d(in_ch, line_ch, kernel_size=(1, s), bias=False)
                self.stem_col = nn.Conv2d(in_ch, line_ch, kernel_size=(s, 1), bias=False)
            else:
                self.stem_local = nn.Conv2d(in_ch, c, kernel_size=3, padding=1, bias=False)
                self.stem_row = None
                self.stem_col = None

            self.stem_norm = nn.GroupNorm(ng, c)
            self.act = nn.SiLU()

            self.blocks = nn.ModuleList(
                [ResidualBlock2048(c, norm_groups=ng) for _ in range(config.num_blocks)]
            )

            self.head_conv = nn.Conv2d(c, config.head_channels, kernel_size=1, bias=False)
            self.head_norm = nn.GroupNorm(ng, config.head_channels)
            self.head_fc1 = nn.Linear(config.head_channels * s * s, config.head_hidden)
            self.head_fc2 = nn.Linear(config.head_hidden, 1)

            self._init_weights()

        def _init_weights(self) -> None:
            for mod in self.modules():
                if isinstance(mod, nn.Conv2d):
                    nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
                elif isinstance(mod, nn.Linear):
                    nn.init.kaiming_normal_(mod.weight, mode="fan_in", nonlinearity="relu")
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
                elif isinstance(mod, nn.GroupNorm):
                    nn.init.ones_(mod.weight)
                    nn.init.zeros_(mod.bias)

            # Small final layer init keeps initial value estimates centered near 0
            nn.init.orthogonal_(self.head_fc2.weight, gain=0.01)
            nn.init.zeros_(self.head_fc2.bias)

        def _encode_input(self, x: torch.Tensor) -> tuple[torch.Tensor, bool]:
            unbatched = False
            if x.ndim == 2:
                unbatched = True
                x = x.unsqueeze(0)

            if x.ndim == 3:
                idx = x.to(dtype=torch.long).clamp(0, self.config.num_channels - 1)
                one_hot = F.one_hot(idx, num_classes=self.config.num_channels)
                return one_hot.permute(0, 3, 1, 2).to(dtype=torch.float32), unbatched

            if x.ndim == 4:
                if x.shape[1] != self.config.num_channels:
                    raise ValueError(
                        f"Expected {self.config.num_channels} input channels, got {x.shape[1]}."
                    )
                return x.to(dtype=torch.float32), False

            raise ValueError(
                f"Expected input tensor with 2, 3, or 4 dims, got shape {tuple(x.shape)}."
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, unbatched = self._encode_input(x)
            s = self.config.size

            if self.use_line_context:
                assert self.stem_row is not None and self.stem_col is not None
                local_feat = self.stem_local(h)
                row_feat = self.stem_row(h).expand(-1, -1, -1, s)
                col_feat = self.stem_col(h).expand(-1, -1, s, -1)
                out = torch.cat([local_feat, row_feat, col_feat], dim=1)
            else:
                out = self.stem_local(h)

            out = self.act(self.stem_norm(out))
            for block in self.blocks:
                out = block(out)

            out = self.act(self.head_norm(self.head_conv(out)))
            out = out.flatten(start_dim=1)
            out = self.act(self.head_fc1(out))
            val = self.head_fc2(out).squeeze(-1)
            return val.squeeze(0) if unbatched else val

        def count_parameters(self) -> int:
            """Return the total number of trainable parameters."""
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

else:

    class ResidualBlock2048:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()


    class Board2048Net:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()
