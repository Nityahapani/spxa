"""Differentiable Self-Exciting Hawkes Process."""

from __future__ import annotations

from typing import Any, Dict

from spxa.diff.sde_base import DifferentiableSDE

try:
    import jax.numpy as jnp
except ImportError:
    pass


class DifferentiableHawkes(DifferentiableSDE):
    r"""Differentiable Self-Exciting Hawkes Intensity Process:

    .. math::
        d\lambda_t = \alpha (\mu - \lambda_t) dt + \beta dN_t
    where :math:`dN_t \sim \text{Poisson}(\lambda_t dt)`.
    """

    def __init__(self) -> None:
        super().__init__(state_dim=1, noise_dim=1, has_jumps=True)

    def drift(self, t: Any, x: Any, params: Dict[str, Any]) -> Any:
        """Mean-reverting drift α(μ - λ) of the intensity (defaults alpha = 1.5, mu = 0.5).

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
        alpha = params.get("alpha", 1.5)
        mu = params.get("mu", 0.5)
        return alpha * (mu - x)

    def diffusion(self, t: Any, x: Any, params: Dict[str, Any]) -> Any:
        """Zero: the intensity has no Brownian component.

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
            Zeros, same shape as ``x``.
        """
        # Zero continuous Brownian diffusion
        return jnp.zeros_like(x)

    def jump_intensity(self, t: Any, x: Any, params: Dict[str, Any]) -> Any:
        """Self-exciting arrival rate: the current intensity λ_t, floored at 1e-6.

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
            Shape (batch,).
        """
        # Self-exciting intensity is the state itself
        return jnp.maximum(x[..., 0], 1e-6)

    def jump_transform(self, t: Any, x: Any, shock: Any, params: Dict[str, Any]) -> Any:
        """Deterministic excitation: each arrival raises the intensity by β (default 0.8).

        Parameters
        ----------
        t :
            Current time (unused).
        x :
            Pre-jump intensity, shape (batch, 1).
        shock :
            Unused; the jump size is deterministic.
        params :
            Model parameters; ``beta`` defaults to 0.8.

        Returns
        -------
        Array
            β, same shape as ``x``.
        """
        beta = params.get("beta", 0.8)
        return jnp.full_like(x, beta)

    def project_state(self, x: Any) -> Any:
        """Floor the intensity at 1e-6.

        Parameters
        ----------
        x :
            State after a discretisation step, shape (batch, 1).
        """
        return jnp.maximum(x, 1e-6)
