from __future__ import annotations
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F

class SelectiveStateSpace(nn.Module):
    """纯 PyTorch Mamba 选择性状态空间混合器，适用于短流量窗口。"""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ) -> None:
        super().__init__()
        if min(d_model, d_state, d_conv, expand) <= 0:
            raise ValueError("Mamba 维度参数必须为正整数")

        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        self.dt_rank = max(1, math.ceil(d_model / 16))

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.depthwise_conv = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )
        self.parameter_proj = nn.Linear(
            self.d_inner,
            self.dt_rank + 2 * d_state,
            bias=False,
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        state_indices = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.a_log = nn.Parameter(state_indices.log().repeat(self.d_inner, 1))
        self.skip = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self._initialize_delta()

    def _initialize_delta(self) -> None:
        nn.init.uniform_(self.dt_proj.weight, -0.1, 0.1)
        initial_delta = 0.1
        inverse_softplus = math.log(math.expm1(initial_delta))
        nn.init.constant_(self.dt_proj.bias, inverse_softplus)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] != self.d_model:
            raise ValueError(
                f"Mamba 输入应为 (batch, length, {self.d_model})"
            )

        batch, length, _ = inputs.shape
        projected = self.in_proj(inputs)
        x, gate = projected.chunk(2, dim=-1)

        x = self.depthwise_conv(x.transpose(1, 2))[..., :length].transpose(1, 2)
        x = F.silu(x)
        parameters = self.parameter_proj(x)
        dt_raw, b, c = torch.split(
            parameters,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1,
        )
        delta = F.softplus(self.dt_proj(dt_raw))
        y = self._selective_scan(x, delta, b, c)
        y = y * F.silu(gate)
        return self.out_proj(y)

    def _selective_scan(
        self,
        x: Tensor,
        delta: Tensor,
        b: Tensor,
        c: Tensor,
    ) -> Tensor:
        """执行输入相关的离散状态空间递推；内部使用 float32 保持稳定。"""
        batch, length, _ = x.shape
        x_float = x.float()
        delta_float = delta.float()
        b_float = b.float()
        c_float = c.float()
        a = -self.a_log.float().exp()
        skip = self.skip.float()
        state = torch.zeros(
            batch,
            self.d_inner,
            self.d_state,
            dtype=torch.float32,
            device=x.device,
        )
        outputs: list[Tensor] = []

        for time_index in range(length):
            delta_t = delta_float[:, time_index]
            x_t = x_float[:, time_index]
            transition = torch.exp(delta_t.unsqueeze(-1) * a)
            input_effect = (
                delta_t.unsqueeze(-1)
                * b_float[:, time_index].unsqueeze(1)
                * x_t.unsqueeze(-1)
            )
            state = transition * state + input_effect
            output_t = (
                state * c_float[:, time_index].unsqueeze(1)
            ).sum(dim=-1) + skip * x_t
            outputs.append(output_t)

        return torch.stack(outputs, dim=1).to(dtype=x.dtype)

class MambaResidualBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dropout: float,
        use_state_threshold: bool = False,
        state_threshold_max_ratio: float = 0.5,
        state_threshold_initial_ratio: float = 0.1,
        state_threshold_initial_gate: float = 0.05,
        state_threshold_sensitive_only: bool = False,
        state_threshold_sensitivity_temperature: float = 1.0,
        state_threshold_kind: str = "state_conditioned",
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mixer = SelectiveStateSpace(d_model, d_state, d_conv, expand)
        if use_state_threshold:
            raise ValueError("Only the published baseline without state thresholding is exported.")
        self.state_threshold = None
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: Tensor) -> Tensor:
        normalized = self.norm(inputs)
        update = self.mixer(normalized)
        if self.state_threshold is not None:
            update = self.state_threshold(normalized, update)
        return inputs + self.dropout(update)
