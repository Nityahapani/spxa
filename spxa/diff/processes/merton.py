"""Differentiable Merton Jump Diffusion Model."""

from __future__ import annotations

from typing import Any, Dict

from spxa.diff.sde_base import DifferentiableSDE

try:
    import jax.numpy as jnp
except ImportError:
    pass


class DifferentiableMerton(DifferentiableSDE):
    r"""Differentiable Merton (1976) Jump Diffusion Model:

    .. math::
        \frac{dS_t}{S_{t^-}} = (r - q - \lambda \kappa_J) dt + \sigma dW_t + (e^Y - 1) dN_t
    """

    def __init__(self) -> None:
        super().__init__(state_dim=1, noise_dim=1, has_jumps=True)

    def drift(self, t: Any, x: Any, params: Dict[str, Any]) -> Any:
        """Risk-neutral drift (r - q - λ κ_J) S, with κ_J = exp(μ_J + σ_J²/2) - 1.

        Defaults: r = 0.05, q = 0, lambda_j = 0.2, mu_j = -0.1, sigma_j = 0.15.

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
        r = params.get("r", 0.05)
        q = params.get("q", 0.0)
        lam = params.get("lambda_j", 0.2)
        mu_j = params.get("mu_j", -0.1)
        sigma_j = params.get("sigma_j", 0.15)
        k_j = jnp.exp(mu_j + 0.5 * sigma_j**2) - 1.0
        return (r - q - lam * k_j) * x

    def diffusion(self, t: Any, x: Any, params: Dict[str, Any]) -> Any:
        """Diffusion σ S (default sigma = 0.2).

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
        sigma = params.get("sigma", 0.2)
        return sigma * x

    def jump_intensity(self, t: Any, x: Any, params: Dict[str, Any]) -> Any:
        """Constant jump intensity λ (``lambda_j``, default 0.2).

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
            Same shape as ``x``, i.e. (batch, 1).
        """
        lam = params.get("lambda_j", 0.2)
        return jnp.full_like(x, lam)

    def jump_transform(self, t: Any, x: Any, shock: Any, params: Dict[str, Any]) -> Any:
        """Log-normal price jump ΔS = S (exp(μ_J + σ_J Z) - 1).

        Defaults: mu_j = -0.1, sigma_j = 0.15.

        Parameters
        ----------
        t :
            Current time (unused).
        x :
            Pre-jump state, shape (batch, 1).
        shock :
            Standard normal draw Z, one per path.
        params :
            Model parameters; missing keys take the defaults stated above.

        Returns
        -------
        Array
            Same shape as ``x``.
        """
        mu_j = params.get("mu_j", -0.1)
        sigma_j = params.get("sigma_j", 0.15)
        jump_factor = jnp.exp(mu_j + sigma_j * shock) - 1.0
        return x * jump_factor

    def project_state(self, x: Any) -> Any:
        """Floor the price at 1e-12.

        Parameters
        ----------
        x :
            State after a discretisation step, shape (batch, 1).
        """
        return jnp.maximum(x, 1e-12)
