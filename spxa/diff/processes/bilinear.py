"""Differentiable Bilinear Diffusion SDE."""

from __future__ import annotations

from typing import Any, Dict

from spxa.diff.sde_base import DifferentiableSDE


class DifferentiableBilinear(DifferentiableSDE):
    r"""Differentiable Bilinear Diffusion:

    .. math::
        dX_t = (a + b X_t) dt + (c + d X_t) dW_t
    """

    def __init__(self) -> None:
        super().__init__(state_dim=1, noise_dim=1, has_jumps=False)

    def drift(self, t: Any, x: Any, params: Dict[str, Any]) -> Any:
        """Affine drift a + b X (defaults a = 0.1, b = -0.5).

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
        a = params.get("a", 0.1)
        b = params.get("b", -0.5)
        return a + b * x

    def diffusion(self, t: Any, x: Any, params: Dict[str, Any]) -> Any:
        """Affine diffusion c + d X (defaults c = 0.05, d = 0.2).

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
        c = params.get("c", 0.05)
        d = params.get("d", 0.2)
        return c + d * x
