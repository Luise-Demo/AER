from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn

from src.body.core.outputs import DynamicsOutput
from src.body.dynamics.base import BaseDynamics
from src.body.dynamics.common.diffusion import ConstantDiagonalDiffusion
from src.body.dynamics.s_onsager.matrices import OnsagerMatrixNet
from src.body.dynamics.s_onsager.potential import LowerBoundedPotential


class StochasticOnsagerDynamics(BaseDynamics):
    """
    S-OnsagerNet 低维随机动力学。

    数学形式:
        dZ = f(Z) dt + sigma(Z) dB

    其中:
        f(Z) = -[M(Z) + W(Z)] ∇V(Z)
    """

    def __init__(
        self,
        state_dim: int,
        potential: Optional[nn.Module] = None,
        matrix_net: Optional[nn.Module] = None,
        diffusion: Optional[nn.Module] = None,
    ):
        super().__init__()

        self._state_dim = int(state_dim)

        self.potential = potential or LowerBoundedPotential(
            state_dim=state_dim,
            hidden_dims=(128,),
            feature_dim=50,
            activation="requ",
            beta_init=1e-3,
        )

        self.matrix_net = matrix_net or OnsagerMatrixNet(
            state_dim=state_dim,
            hidden_dims=(20, 20),
            activation="tanh",
            alpha_init=0.1,
            trainable_alpha=False,
        )

        self.diffusion = diffusion or ConstantDiagonalDiffusion(
            state_dim=state_dim,
            sigma_init=0.1,
        )

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def potential_value(self, z: torch.Tensor) -> torch.Tensor:
        return self.potential(z)

    def grad_potential(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算 V(z) 和 ∇V(z)。
        """
        if not z.requires_grad:
            z = z.detach().requires_grad_(True)

        V = self.potential(z)

        grad_V = torch.autograd.grad(
            outputs=V.sum(),
            inputs=z,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]

        return V, grad_V

    def drift(self, z: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        计算:
            f(z) = -[M(z) + W(z)] ∇V(z)
        """
        if z.ndim != 2 or z.shape[1] != self.state_dim:
            raise ValueError(
                f"Expected z shape [B, {self.state_dim}], got {tuple(z.shape)}."
            )

        if not z.requires_grad:
            z = z.detach().requires_grad_(True)

        V, grad_V = self.grad_potential(z)

        M, W, matrix_aux = self.matrix_net(z)
        MW = M + W

        drift = -torch.einsum("bij,bj->bi", MW, grad_V)

        aux = {
            "M": M,
            "W": W,
            "M_plus_W": MW,
            "potential": V,
            "grad_potential": grad_V,
        }
        aux.update(matrix_aux)

        return drift, aux

    def forward(self, z: torch.Tensor) -> DynamicsOutput:
        if not z.requires_grad:
            z = z.detach().requires_grad_(True)

        drift, aux = self.drift(z)
        sigma = self.diffusion(z)

        return DynamicsOutput(
            drift=drift,
            diffusion=sigma,
            potential=aux["potential"],
            grad_potential=aux["grad_potential"],
            aux=aux,
        )