"""Differentiable Constant Elasticity of Variance (CEV) diffusion model."""

from __future__ import annotations

from typing import Any, Dict

from spxa.diff.sde_base import DifferentiableSDE

try:
    import jax.numpy as jnp
except ImportError:
    pass


class DifferentiableCEV(DifferentiableSDE):
    r"""Differentiable Constant Elasticity of Variance (CEV) model:

    .. math::
        dS_t = \mu S_t dt + \sigma S_t^\gamma dW_t
    """

    def __init__(self) -> None:
        super().__init__(state_dim=1, noise_dim=1, has_jumps=False)

    def drift(self, t: Any, x: Any, params: Dict[str, Any]) -> Any:
        """Drift μ S (default mu = 0.05).

        Parameters
        ----------
        t :
            Current time (unused by this time-homogeneous model).
        x :
            State, shape (batch, 1).
        params :
            Model parameters; missing keys take the defaults stated above.

        Returns
        -------
        Array
            Same shape as ``x``.
        """
        mu = params.get("mu", 0.05)
        return mu * x

    def diffusion(self, t: Any, x: Any, params: Dict[str, Any]) -> Any:
        """Diffusion σ S^γ, with S floored at 1e-12 (defaults sigma = 0.25, gamma = 0.75).

        Parameters
        ----------
        t :
            Current time (unused by this time-homogeneous model).
        x :
            State, shape (batch, 1).
        params :
            Model parameters; missing keys take the defaults stated above.

        Returns
        -------
        Array
            Same shape as ``x``.
        """
        sigma = params.get("sigma", 0.25)
        gamma = params.get("gamma", 0.75)
        pos_x = jnp.maximum(x, 1e-12)
        return sigma * (pos_x**gamma)

    def project_state(self, x: Any) -> Any:
        """Floor the price at 1e-12.

        Parameters
        ----------
        x :
            State after a discretisation step, shape (batch, 1).
        """
        return jnp.maximum(x, 1e-12)
