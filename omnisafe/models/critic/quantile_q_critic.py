"""A quantile-regression Q critic for the off-policy algorithms."""

from __future__ import annotations

import torch
import torch.nn as nn

from omnisafe.models.base import Critic
from omnisafe.typing import Activation, InitFunction, OmnisafeSpace
from omnisafe.utils.model import build_mlp_network


class QuantileQCritic(Critic):
    """An ensemble of Q critics that each predict a set of quantiles of the return.

    Each member maps an observation-action pair to ``num_quantiles`` values; head ``m`` is the
    quantile at level ``(m + 0.5) / num_quantiles`` (Dabney et al. 2018), trained with
    :func:`omnisafe.utils.quantile.quantile_huber_loss`.

    :meth:`forward` returns each member's *mean* over its quantiles, one ``(B,)`` tensor per
    member, which is exactly what :class:`QCritic` returns. Everything that only wants a scalar
    value -- the value-evaluation studies, the logging, the other algorithms' actor losses --
    therefore works unchanged. Code that wants the distribution calls :meth:`quantiles`.

    Args:
        obs_space (OmnisafeSpace): observation space.
        act_space (OmnisafeSpace): action space.
        hidden_sizes (list of int): List of hidden layer sizes.
        activation (Activation, optional): Activation function. Defaults to ``'relu'``.
        weight_initialization_mode (InitFunction, optional): Weight initialization mode.
            Defaults to ``'kaiming_uniform'``.
        num_critics (int, optional): Number of ensemble members. Defaults to 1.
        num_quantiles (int, optional): Quantiles per member. Defaults to 32.
    """

    # pylint: disable-next=too-many-arguments
    def __init__(
        self,
        obs_space: OmnisafeSpace,
        act_space: OmnisafeSpace,
        hidden_sizes: list[int],
        activation: Activation = 'relu',
        weight_initialization_mode: InitFunction = 'kaiming_uniform',
        num_critics: int = 1,
        num_quantiles: int = 32,
    ) -> None:
        """Initialize an instance of :class:`QuantileQCritic`."""
        super().__init__(
            obs_space,
            act_space,
            hidden_sizes,
            activation,
            weight_initialization_mode,
            num_critics,
            False,
        )
        if num_quantiles < 1:
            raise ValueError(f'num_quantiles must be >= 1, got {num_quantiles}')
        self._num_quantiles: int = int(num_quantiles)
        self.net_lst: list[nn.Module] = []
        for idx in range(self._num_critics):
            net = build_mlp_network(
                [self._obs_dim + self._act_dim, *hidden_sizes, self._num_quantiles],
                activation=activation,
                weight_initialization_mode=weight_initialization_mode,
            )
            self.net_lst.append(net)
            self.add_module(f'critic_{idx}', net)

    @property
    def num_quantiles(self) -> int:
        """Quantiles predicted by each member."""
        return self._num_quantiles

    def quantiles(self, obs: torch.Tensor, act: torch.Tensor) -> list[torch.Tensor]:
        """Each member's predicted quantiles.

        Args:
            obs (torch.Tensor): Observation from environments.
            act (torch.Tensor): Action from actor.

        Returns:
            One ``(B, num_quantiles)`` tensor per member.
        """
        inp = torch.cat([obs, act], dim=-1)
        return [net(inp) for net in self.net_lst]

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> list[torch.Tensor]:
        """Each member's mean value: one ``(B,)`` tensor per member, like :class:`QCritic`."""
        return [q.mean(dim=-1) for q in self.quantiles(obs, act)]
