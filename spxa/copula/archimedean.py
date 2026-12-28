r"""
Archimedean copula families: Clayton, Gumbel, Frank, Joe, and Ali-Mikhail-Haq (AMH).

Archimedean copulas admit the representation:
    C(u_1, ..., u_d) = \phi(\psi(u_1) + ... + \psi(u_d))
where \psi: [0, 1] -> [0, \infty] is a continuous, strictly decreasing convex generator
with \psi(1) = 0 and pseudo-inverse \phi = \psi^{[-1]}.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike
from scipy import integrate, stats

from spxa.copula.base import Copula


class ArchimedeanCopula(Copula):
    """
    Abstract base class for Archimedean copulas.

    Parameters
    ----------
    theta : float
        Dependence parameter.
    dim : int
        Dimension (default 2).
    """

    def __init__(self, theta: float, dim: int = 2) -> None:
        super().__init__(dim=dim)
        self._theta = float(theta)

    @property
    def theta(self) -> float:
        """Copula dependence parameter."""
        return self._theta

    @property
    def parameters(self) -> dict[str, Any]:
        """``{'theta': theta}``."""
        return {"theta": self.theta}

    def spearman_rho(self) -> float:
        r"""
        Numerically evaluate Spearman's rho:
            \rho_S = 12 \iint_{[0, 1]^2} C(u_1, u_2) du_1 du_2 - 3
        """
        val, _ = integrate.dblquad(
            lambda u2, u1: float(self.cdf([u1, u2])),
            0.0,
            1.0,
            lambda _: 0.0,
            lambda _: 1.0,
            epsabs=1e-5,
            epsrel=1e-5,
        )
        return float(np.clip(12.0 * val - 3.0, -1.0, 1.0))


class ClaytonCopula(ArchimedeanCopula):
    r"""
    Clayton Copula with parameter \theta > 0.

    Generator:
        \psi(u) = (u^{-\theta} - 1) / \theta,   \phi(t) = (1 + \theta t)^{-1/\theta}
    CDF:
        C(u_1, u_2) = (u_1^{-\theta} + u_2^{-\theta} - 1)^{-1/\theta}

    Asymmetric tail dependence:
        \lambda_L = 2^{-1/\theta} > 0,   \lambda_U = 0
    Kendall's tau:
        \tau = \theta / (\theta + 2)

    Particularly suited for credit contagion and equity market crashes.
    """

    def __init__(self, theta: float = 2.0, dim: int = 2) -> None:
        if theta <= 0.0:
            raise ValueError(f"Clayton copula parameter theta must be > 0, got {theta}")
        super().__init__(theta=theta, dim=dim)

    def cdf(self, u: ArrayLike) -> Union[float, np.ndarray]:
        """Clayton CDF C(u) = (sum_i u_i^(-θ) - d + 1)^(-1/θ), valid in any dimension.

        Parameters
        ----------
        u :
            Points in [0, 1]^d, shape (d,) or (n, d).

        Returns
        -------
        float or np.ndarray
            CDF values; a float for a single point.
        """
        u_arr = np.asarray(u, dtype=float)
        is_1d = u_arr.ndim == 1
        if is_1d:
            u_arr = u_arr.reshape(1, -1)

        u_c = np.clip(u_arr, 1e-15, 1.0)
        # sum_i u_i^(-theta) - (d - 1)
        term = np.sum(u_c ** (-self.theta), axis=-1) - (self.dim - 1.0)
        res = np.maximum(term, 0.0) ** (-1.0 / self.theta)
        return float(res[0]) if is_1d else res

    def pdf(self, u: ArrayLike) -> Union[float, np.ndarray]:
        """Bivariate Clayton density.

        c(u_1, u_2) = (1 + θ) (u_1 u_2)^(-(1+θ)) (u_1^(-θ) + u_2^(-θ) - 1)^(-(2 + 1/θ)).
        Raises ``NotImplementedError`` when ``dim != 2``.

        Parameters
        ----------
        u :
            Points in (0, 1)^2, shape (2,) or (n, 2).
        """
        if self.dim != 2:
            raise NotImplementedError("Clayton PDF currently implemented for dim=2.")
        u_arr = np.asarray(u, dtype=float)
        is_1d = u_arr.ndim == 1
        if is_1d:
            u_arr = u_arr.reshape(1, -1)

        u1 = np.clip(u_arr[:, 0], 1e-15, 1.0)
        u2 = np.clip(u_arr[:, 1], 1e-15, 1.0)
        th = self.theta

        # c(u1, u2) = (1 + th) * (u1 * u2)^(-(1 + th)) * (u1^-th + u2^-th - 1)^(-(2 + 1/th))
        prod_term = (u1 * u2) ** (-(1.0 + th))
        sum_term = u1 ** (-th) + u2 ** (-th) - 1.0
        sum_term_pos = np.maximum(sum_term, 1e-15)
        res = (1.0 + th) * prod_term * (sum_term_pos ** (-(2.0 + 1.0 / th)))

        # Points outside support where sum_term <= 0 have 0 density
        res = np.where(sum_term > 0.0, res, 0.0)
        return float(res[0]) if is_1d else res

    def kendall_tau(self) -> float:
        """Kendall's tau in closed form, τ = θ / (θ + 2)."""
        return float(self.theta / (self.theta + 2.0))

    def tail_dependence(self) -> Tuple[float, float]:
        """Lower tail dependence only: (2^(-1/θ), 0).

        Returns
        -------
        tuple of float
            (lambda_L, lambda_U).
        """
        lambda_l = float(2.0 ** (-1.0 / self.theta))
        return lambda_l, 0.0

    def conditional_cdf(self, u2: ArrayLike, u1: ArrayLike) -> Union[float, np.ndarray]:
        """Closed-form C_{2|1}(u2 | u1) = u1^(-(1+θ)) (u1^(-θ) + u2^(-θ) - 1)^(-(1 + 1/θ)).

        Parameters
        ----------
        u2 :
            Values of the second coordinate.
        u1 :
            Conditioning values of the first coordinate; broadcast against ``u2``.

        Returns
        -------
        float or np.ndarray
            C_{2|1}(u2 | u1) = P(U_2 <= u2 | U_1 = u1).
        """
        u1_arr = np.clip(np.asarray(u1, dtype=float), 1e-15, 1.0)
        u2_arr = np.clip(np.asarray(u2, dtype=float), 1e-15, 1.0)
        th = self.theta

        # C_{2|1}(u2|u1) = u1^{-(1+th)} * (u1^-th + u2^-th - 1)^(-(1 + 1/th))
        sum_term = np.maximum(u1_arr ** (-th) + u2_arr ** (-th) - 1.0, 1e-15)
        res = (u1_arr ** (-(1.0 + th))) * (sum_term ** (-(1.0 + 1.0 / th)))
        return float(res) if np.isscalar(u2) and np.isscalar(u1) else res

    def inverse_conditional_cdf(
        self, p: ArrayLike, u1: ArrayLike, tol: float = 1e-7
    ) -> Union[float, np.ndarray]:
        """Closed-form inverse u2 = [(p^(-θ/(1+θ)) - 1) u1^(-θ) + 1]^(-1/θ).

        Parameters
        ----------
        p :
            Probabilities in [0, 1].
        u1 :
            Conditioning values of the first coordinate; broadcast against ``p``.
        tol :
            Unused; the inverse is in closed form. Kept for the base-class signature.

        Returns
        -------
        float or np.ndarray
            u2 with C_{2|1}(u2 | u1) = p.
        """
        p_arr = np.clip(np.asarray(p, dtype=float), 1e-15, 1.0)
        u1_arr = np.clip(np.asarray(u1, dtype=float), 1e-15, 1.0)
        th = self.theta

        # u2 = [ (p^(-th/(1+th)) - 1) * u1^-th + 1 ]^(-1/th)
        inner = (p_arr ** (-th / (1.0 + th)) - 1.0) * (u1_arr ** (-th)) + 1.0
        res = np.clip(np.maximum(inner, 1e-15) ** (-1.0 / th), 0.0, 1.0)
        return float(res) if np.isscalar(p) and np.isscalar(u1) else res

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Draw bivariate Clayton pairs by conditional inversion.

        Parameters
        ----------
        n :
            Number of draws.
        rng :
            Random generator; a fresh ``default_rng()`` if omitted.

        Returns
        -------
        np.ndarray
            Shape (n, 2): u1 is uniform and u2 = C_{2|1}^{-1}(w | u1) for an independent uniform w
            (conditional inversion). The draw is bivariate even when ``dim > 2``.
        """
        if rng is None:
            rng = np.random.default_rng()
        u1 = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
        w = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
        u2 = np.asarray(self.inverse_conditional_cdf(w, u1), dtype=float)
        return np.column_stack((u1, u2))


class GumbelCopula(ArchimedeanCopula):
    r"""
    Gumbel-Hougaard Copula with parameter \theta >= 1.

    Generator:
        \psi(u) = (-\ln u)^\theta,   \phi(t) = \exp(-t^{1/\theta})
    CDF:
        C(u_1, u_2) = \exp\left( - [ (-\ln u_1)^\theta + (-\ln u_2)^\theta ]^{1/\theta} \right)

    Asymmetric upper tail dependence:
        \lambda_L = 0,   \lambda_U = 2 - 2^{1/\theta} > 0
    Kendall's tau:
        \tau = 1 - 1/\theta

    An Extreme Value Copula widely used for joint extreme losses and reinsurance modeling.
    """

    def __init__(self, theta: float = 2.0, dim: int = 2) -> None:
        if theta < 1.0:
            raise ValueError(f"Gumbel copula parameter theta must be >= 1, got {theta}")
        super().__init__(theta=theta, dim=dim)

    def cdf(self, u: ArrayLike) -> Union[float, np.ndarray]:
        """Gumbel CDF C(u) = exp(-(sum_i (-ln u_i)^θ)^(1/θ)), valid in any dimension.

        Parameters
        ----------
        u :
            Points in [0, 1]^d, shape (d,) or (n, d).

        Returns
        -------
        float or np.ndarray
            CDF values; a float for a single point.
        """
        u_arr = np.asarray(u, dtype=float)
        is_1d = u_arr.ndim == 1
        if is_1d:
            u_arr = u_arr.reshape(1, -1)

        u_c = np.clip(u_arr, 1e-15, 1.0)
        # sum_i (-ln u_i)^theta
        sum_terms = np.sum((-np.log(u_c)) ** self.theta, axis=-1)
        res = np.exp(-(sum_terms ** (1.0 / self.theta)))
        return float(res[0]) if is_1d else res

    def pdf(self, u: ArrayLike) -> Union[float, np.ndarray]:
        """Bivariate Gumbel density.

        With x = -ln u_1, y = -ln u_2 and A = x^θ + y^θ,
        c = C (xy)^(θ-1) (A^(1/θ) + θ - 1) / (u_1 u_2 A^(2 - 1/θ)); θ = 1 gives 1.
        Raises ``NotImplementedError`` when ``dim != 2``.

        Parameters
        ----------
        u :
            Points in (0, 1)^2, shape (2,) or (n, 2).
        """
        if self.dim != 2:
            raise NotImplementedError("Gumbel PDF currently implemented for dim=2.")
        u_arr = np.asarray(u, dtype=float)
        is_1d = u_arr.ndim == 1
        if is_1d:
            u_arr = u_arr.reshape(1, -1)

        u1 = np.clip(u_arr[:, 0], 1e-15, 1.0 - 1e-15)
        u2 = np.clip(u_arr[:, 1], 1e-15, 1.0 - 1e-15)
        th = self.theta

        if abs(th - 1.0) < 1e-8:
            return 1.0 if is_1d else np.ones(len(u_arr))

        x = -np.log(u1)
        y = -np.log(u2)
        A = x**th + y**th
        A_inv = A ** (1.0 / th)
        c_val = np.exp(-A_inv)

        num = c_val * (x * y) ** (th - 1.0) * (A_inv + th - 1.0)
        denom = (u1 * u2) * (A ** (2.0 - 1.0 / th))
        res = num / np.maximum(denom, 1e-300)

        return float(res[0]) if is_1d else res

    def kendall_tau(self) -> float:
        """Kendall's tau in closed form, τ = 1 - 1/θ."""
        return float(1.0 - 1.0 / self.theta)

    def tail_dependence(self) -> Tuple[float, float]:
        """Upper tail dependence only: (0, 2 - 2^(1/θ)).

        Returns
        -------
        tuple of float
            (lambda_L, lambda_U).
        """
        lambda_u = float(2.0 - 2.0 ** (1.0 / self.theta))
        return 0.0, lambda_u

    def conditional_cdf(self, u2: ArrayLike, u1: ArrayLike) -> Union[float, np.ndarray]:
        """Closed-form conditional CDF C_{2|1}(u2 | u1).

        C_{2|1} = (C / u1) x^(θ-1) A^(1/θ - 1), with x = -ln u1, y = -ln u2, A = x^θ + y^θ.

        Parameters
        ----------
        u2 :
            Values of the second coordinate.
        u1 :
            Conditioning values of the first coordinate; broadcast against ``u2``.

        Returns
        -------
        float or np.ndarray
            C_{2|1}(u2 | u1) = P(U_2 <= u2 | U_1 = u1).
        """
        u1_arr = np.clip(np.asarray(u1, dtype=float), 1e-15, 1.0 - 1e-15)
        u2_arr = np.clip(np.asarray(u2, dtype=float), 1e-15, 1.0 - 1e-15)
        th = self.theta

        if abs(th - 1.0) < 1e-8:
            return float(u2_arr) if np.isscalar(u2) else u2_arr

        x = -np.log(u1_arr)
        y = -np.log(u2_arr)
        A = x**th + y**th
        c_val = np.exp(-(A ** (1.0 / th)))

        res = (c_val / u1_arr) * (x ** (th - 1.0)) * (A ** (1.0 / th - 1.0))
        return float(res) if np.isscalar(u2) and np.isscalar(u1) else res

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Draw bivariate Gumbel pairs by the Marshall–Olkin stable-mixture algorithm.

        S is positive stable with index α = 1/θ, and U_i = exp(-(E_i / S)^α) for independent
        standard exponentials E_i. θ = 1 returns independent uniforms of shape (n, dim).

        Parameters
        ----------
        n :
            Number of draws.
        rng :
            Random generator; a fresh ``default_rng()`` if omitted.

        Returns
        -------
        np.ndarray
            Shape (n, 2) when θ > 1.

        References
        ----------
        Marshall, A. W. & Olkin, I. (1988). Families of multivariate distributions.
        Journal of the American Statistical Association, 83(403), 834-841.
        """
        if rng is None:
            rng = np.random.default_rng()
        if abs(self.theta - 1.0) < 1e-8:
            return rng.uniform(0.0, 1.0, size=(n, self.dim))

        # Marshall-Olkin positive stable mixture representation for Gumbel
        # S ~ Stable(alpha=1/theta, beta=1, gamma=(cos(pi/(2*theta)))^theta)
        alpha = 1.0 / self.theta
        scale_param = float(np.cos(np.pi * alpha / 2.0) ** (1.0 / alpha))
        S = stats.levy_stable.rvs(
            alpha=alpha,
            beta=1.0,
            scale=scale_param,
            size=n,
            random_state=rng,
        )
        S = np.maximum(S, 1e-12)

        # Draw independent standard exponentials E_1, E_2
        e1 = rng.exponential(scale=1.0, size=n)
        e2 = rng.exponential(scale=1.0, size=n)

        u1 = np.exp(-((e1 / S) ** alpha))
        u2 = np.exp(-((e2 / S) ** alpha))
        return np.column_stack((np.clip(u1, 1e-15, 1.0), np.clip(u2, 1e-15, 1.0)))


class FrankCopula(ArchimedeanCopula):
    r"""
    Frank Copula with parameter \theta \in \mathbb{R} \setminus \{0\}.

    Generator:
        \psi(u) = -\ln \frac{e^{-\theta u} - 1}{e^{-\theta} - 1}
    CDF:
        C(u_1, u_2) = -\frac{1}{\theta} \ln\left( 1 + \frac{(e^{-\theta u_1} - 1)(e^{-\theta u_2} - 1)}{e^{-\theta} - 1} \right)

    Symmetric dependence with zero tail dependence (\lambda_L = 0, \lambda_U = 0).
    Permits both positive (\theta > 0) and negative (\theta < 0) dependence.
    """

    def __init__(self, theta: float = 3.0, dim: int = 2) -> None:
        if abs(theta) < 1e-10:
            raise ValueError("Frank copula parameter theta cannot be 0.")
        super().__init__(theta=theta, dim=dim)

    def cdf(self, u: ArrayLike) -> Union[float, np.ndarray]:
        """Bivariate Frank CDF.

        C(u_1, u_2) = -(1/θ) ln(1 + (e^(-θu_1) - 1)(e^(-θu_2) - 1) / (e^(-θ) - 1)),
        evaluated with ``expm1``/``log1p``. Only the first two columns are used.

        Parameters
        ----------
        u :
            Points in [0, 1]^d, shape (d,) or (n, d).
        """
        u_arr = np.asarray(u, dtype=float)
        is_1d = u_arr.ndim == 1
        if is_1d:
            u_arr = u_arr.reshape(1, -1)

        u1 = np.clip(u_arr[:, 0], 1e-15, 1.0)
        u2 = np.clip(u_arr[:, 1], 1e-15, 1.0)
        th = self.theta

        exp_mth = np.expm1(-th)
        prod = np.expm1(-th * u1) * np.expm1(-th * u2)
        res = -1.0 / th * np.log1p(prod / exp_mth)
        return float(res[0]) if is_1d else res

    def pdf(self, u: ArrayLike) -> Union[float, np.ndarray]:
        """Bivariate Frank density.

        c = -θ (e^(-θ) - 1) e^(-θ(u_1 + u_2)) / D^2, where
        D = (e^(-θ) - 1) + (e^(-θu_1) - 1)(e^(-θu_2) - 1).

        Parameters
        ----------
        u :
            Points in (0, 1)^2, shape (2,) or (n, 2).
        """
        u_arr = np.asarray(u, dtype=float)
        is_1d = u_arr.ndim == 1
        if is_1d:
            u_arr = u_arr.reshape(1, -1)

        u1 = np.clip(u_arr[:, 0], 1e-15, 1.0)
        u2 = np.clip(u_arr[:, 1], 1e-15, 1.0)
        th = self.theta

        num = -th * np.expm1(-th) * np.exp(-th * (u1 + u2))
        denom = (np.expm1(-th) + np.expm1(-th * u1) * np.expm1(-th * u2)) ** 2
        res = num / np.maximum(denom, 1e-300)
        return float(res[0]) if is_1d else res

    def kendall_tau(self) -> float:
        """Kendall's tau, τ = 1 - (4/θ)(1 - D_1(θ)).

        D_1(θ) = (1/θ) ∫_0^θ t / (e^t - 1) dt is the Debye function, computed by quadrature.
        Valid for both signs of θ.
        """
        th = self.theta
        # Debye function D_1(theta) = 1/theta * int_0^theta t/(e^t - 1) dt
        d1, _ = integrate.quad(lambda t: t / np.expm1(t), 0.0, th)
        d1 /= th
        return float(1.0 - (4.0 / th) * (1.0 - d1))

    def tail_dependence(self) -> Tuple[float, float]:
        """No tail dependence: (0, 0).

        Returns
        -------
        tuple of float
            (lambda_L, lambda_U).
        """
        return 0.0, 0.0

    def conditional_cdf(self, u2: ArrayLike, u1: ArrayLike) -> Union[float, np.ndarray]:
        """Closed-form conditional CDF C_{2|1}(u2 | u1).

        C_{2|1} = e^(-θu1)(e^(-θu2) - 1) / D, D = (e^(-θ) - 1) + (e^(-θu1) - 1)(e^(-θu2) - 1).

        Parameters
        ----------
        u2 :
            Values of the second coordinate.
        u1 :
            Conditioning values of the first coordinate; broadcast against ``u2``.

        Returns
        -------
        float or np.ndarray
            C_{2|1}(u2 | u1) = P(U_2 <= u2 | U_1 = u1).
        """
        u1_arr = np.clip(np.asarray(u1, dtype=float), 1e-15, 1.0)
        u2_arr = np.clip(np.asarray(u2, dtype=float), 1e-15, 1.0)
        th = self.theta

        num = np.exp(-th * u1_arr) * np.expm1(-th * u2_arr)
        denom = np.expm1(-th) + np.expm1(-th * u1_arr) * np.expm1(-th * u2_arr)
        denom_safe = np.where(np.abs(denom) < 1e-15, np.sign(denom) * 1e-15, denom)
        res = np.clip(num / denom_safe, 0.0, 1.0)
        return float(res) if np.isscalar(u2) and np.isscalar(u1) else res

    def inverse_conditional_cdf(
        self, p: ArrayLike, u1: ArrayLike, tol: float = 1e-7
    ) -> Union[float, np.ndarray]:
        """Closed-form inverse conditional CDF.

        u2 = -(1/θ) ln(1 + p (e^(-θ) - 1) / (e^(-θu1) + p (1 - e^(-θu1)))).

        Parameters
        ----------
        p :
            Probabilities in [0, 1].
        u1 :
            Conditioning values of the first coordinate; broadcast against ``p``.
        tol :
            Unused; the inverse is in closed form. Kept for the base-class signature.

        Returns
        -------
        float or np.ndarray
            u2 with C_{2|1}(u2 | u1) = p.
        """
        p_arr = np.clip(np.asarray(p, dtype=float), 1e-15, 1.0 - 1e-15)
        u1_arr = np.clip(np.asarray(u1, dtype=float), 1e-15, 1.0 - 1e-15)
        th = self.theta

        # u2 = -log(1 + x) / θ, with x = p (e^(-θ) - 1) / D and D = e^(-θu1)(1 - p) + p > 0 for
        # either sign of θ. Everything is formed in log space, so nothing overflows for large |θ|.
        log_a = -th * u1_arr + np.log1p(-p_arr)
        log_p = np.log(p_arr)
        log_d = np.logaddexp(log_a, log_p)
        if th > 0.0:
            # x lies in (e^(-θ) - 1, 0). log1p(x) is accurate unless x is close to -1; there
            # 1 + x = (e^(-θu1)(1 - p) + p e^(-θ)) / D is formed without cancellation.
            x = p_arr * np.expm1(-th) * np.exp(-log_d)
            log1px = np.where(
                x > -0.5, np.log1p(np.maximum(x, -0.5)), np.logaddexp(log_a, log_p - th) - log_d
            )
        else:
            # x > 0, so log1p(x) = logaddexp(0, log x), with log(e^(-θ) - 1) formed stably.
            log_em1 = np.log(np.expm1(-th)) if th > -30.0 else -th + np.log1p(-np.exp(th))
            log1px = np.logaddexp(0.0, log_p + log_em1 - log_d)
        res = -log1px / th
        return (
            float(np.clip(res, 0.0, 1.0))
            if np.isscalar(p) and np.isscalar(u1)
            else np.clip(res, 0.0, 1.0)
        )

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Draw bivariate Frank pairs by conditional inversion.

        Parameters
        ----------
        n :
            Number of draws.
        rng :
            Random generator; a fresh ``default_rng()`` if omitted.

        Returns
        -------
        np.ndarray
            Shape (n, 2): u1 is uniform and u2 = C_{2|1}^{-1}(w | u1) for an independent uniform w
            (conditional inversion). The draw is bivariate even when ``dim > 2``.
        """
        if rng is None:
            rng = np.random.default_rng()
        u1 = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
        w = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
        u2 = np.asarray(self.inverse_conditional_cdf(w, u1), dtype=float)
        return np.column_stack((u1, u2))


class JoeCopula(ArchimedeanCopula):
    r"""
    Joe Copula with parameter \theta >= 1.

    Generator:
        \psi(u) = -\ln(1 - (1-u)^\theta),   \phi(t) = 1 - (1 - e^{-t})^{1/\theta}
    CDF:
        C(u_1, u_2) = 1 - [ (1-u_1)^\theta + (1-u_2)^\theta - (1-u_1)^\theta (1-u_2)^\theta ]^{1/\theta}

    Asymmetric upper tail dependence:
        \lambda_L = 0,   \lambda_U = 2 - 2^{1/\theta}
    """

    def __init__(self, theta: float = 2.0, dim: int = 2) -> None:
        if theta < 1.0:
            raise ValueError(f"Joe copula parameter theta must be >= 1, got {theta}")
        super().__init__(theta=theta, dim=dim)

    def cdf(self, u: ArrayLike) -> Union[float, np.ndarray]:
        """Bivariate Joe CDF C = 1 - (a + b - ab)^(1/θ), a = (1 - u_1)^θ, b = (1 - u_2)^θ.

        Only the first two columns are used.

        Parameters
        ----------
        u :
            Points in [0, 1]^d, shape (d,) or (n, d).
        """
        u_arr = np.asarray(u, dtype=float)
        is_1d = u_arr.ndim == 1
        if is_1d:
            u_arr = u_arr.reshape(1, -1)

        u1 = np.clip(u_arr[:, 0], 1e-15, 1.0)
        u2 = np.clip(u_arr[:, 1], 1e-15, 1.0)
        th = self.theta

        t1 = (1.0 - u1) ** th
        t2 = (1.0 - u2) ** th
        res = 1.0 - (t1 + t2 - t1 * t2) ** (1.0 / th)
        return float(res[0]) if is_1d else res

    def pdf(self, u: ArrayLike) -> Union[float, np.ndarray]:
        """Bivariate Joe density.

        c = S^(1/θ - 2) ab (θ - 1 + S) / ((1 - u_1)(1 - u_2)), with a = (1 - u_1)^θ,
        b = (1 - u_2)^θ and S = a + b - ab.

        Parameters
        ----------
        u :
            Points in (0, 1)^2, shape (2,) or (n, 2).
        """
        u_arr = np.asarray(u, dtype=float)
        is_1d = u_arr.ndim == 1
        if is_1d:
            u_arr = u_arr.reshape(1, -1)

        u1 = np.clip(u_arr[:, 0], 1e-15, 1.0 - 1e-15)
        u2 = np.clip(u_arr[:, 1], 1e-15, 1.0 - 1e-15)
        th = self.theta

        t1 = (1.0 - u1) ** th
        t2 = (1.0 - u2) ** th
        bracket = t1 + t2 - t1 * t2
        bracket_pos = np.maximum(bracket, 1e-15)

        res = (
            (bracket_pos ** (1.0 / th - 2.0))
            * (t1 * t2 / ((1.0 - u1) * (1.0 - u2)))
            * (th - 1.0 + bracket_pos)
        )
        return float(res[0]) if is_1d else res

    def kendall_tau(self) -> float:
        """Kendall's tau from the Archimedean formula τ = 1 + 4 ∫_0^1 ψ(t) / ψ'(t) dt.

        The integral is evaluated by quadrature on [1e-7, 1 - 1e-7].

        References
        ----------
        Genest, C. & MacKay, J. (1986). The joy of copulas: bivariate distributions with uniform
        marginals. The American Statistician, 40(4), 280-283.
        """

        # Universal Archimedean formula: \tau = 1 + 4 \int_0^1 \frac{\psi(t)}{\psi'(t)} dt
        def integrand(t: float) -> float:
            psi = -np.log(1.0 - (1.0 - t) ** self.theta)
            psi_prime = (
                -self.theta * (1.0 - t) ** (self.theta - 1.0) / (1.0 - (1.0 - t) ** self.theta)
            )
            return float(psi / psi_prime)

        val, _ = integrate.quad(integrand, 1e-7, 1.0 - 1e-7)
        return float(np.clip(1.0 + 4.0 * val, -1.0, 1.0))

    def tail_dependence(self) -> Tuple[float, float]:
        """Upper tail dependence only: (0, 2 - 2^(1/θ)).

        Returns
        -------
        tuple of float
            (lambda_L, lambda_U).
        """
        lambda_u = float(2.0 - 2.0 ** (1.0 / self.theta))
        return 0.0, lambda_u

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Draw bivariate Joe pairs by conditional inversion.

        The conditional CDF and its inverse come from the numerical defaults of ``Copula``
        (finite differences and root finding), so this is slower than the closed-form samplers.

        Parameters
        ----------
        n :
            Number of draws.
        rng :
            Random generator; a fresh ``default_rng()`` if omitted.

        Returns
        -------
        np.ndarray
            Shape (n, 2): u1 is uniform and u2 = C_{2|1}^{-1}(w | u1) for an independent uniform w
            (conditional inversion). The draw is bivariate even when ``dim > 2``.
        """
        if rng is None:
            rng = np.random.default_rng()
        u1 = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
        w = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
        u2 = np.asarray(self.inverse_conditional_cdf(w, u1), dtype=float)
        return np.column_stack((u1, u2))


class AliMikhailHaqCopula(ArchimedeanCopula):
    r"""
    Ali-Mikhail-Haq (AMH) Copula with parameter \theta \in [-1, 1).

    Generator:
        \psi(u) = \ln \frac{1 - \theta(1-u)}{u}
    CDF:
        C(u_1, u_2) = \frac{u_1 u_2}{1 - \theta(1-u_1)(1-u_2)}

    Tail dependence: \lambda_L = 0, \lambda_U = 0.
    """

    def __init__(self, theta: float = 0.5, dim: int = 2) -> None:
        if not (-1.0 <= theta < 1.0):
            raise ValueError(f"AMH copula parameter theta must be in [-1, 1), got {theta}")
        super().__init__(theta=theta, dim=dim)

    def cdf(self, u: ArrayLike) -> Union[float, np.ndarray]:
        """Bivariate AMH CDF C = u_1 u_2 / (1 - θ(1 - u_1)(1 - u_2)).

        Only the first two columns are used.

        Parameters
        ----------
        u :
            Points in [0, 1]^d, shape (d,) or (n, d).
        """
        u_arr = np.asarray(u, dtype=float)
        is_1d = u_arr.ndim == 1
        if is_1d:
            u_arr = u_arr.reshape(1, -1)

        u1 = np.clip(u_arr[:, 0], 0.0, 1.0)
        u2 = np.clip(u_arr[:, 1], 0.0, 1.0)
        denom = 1.0 - self.theta * (1.0 - u1) * (1.0 - u2)
        res = (u1 * u2) / np.maximum(denom, 1e-15)
        return float(res[0]) if is_1d else res

    def pdf(self, u: ArrayLike) -> Union[float, np.ndarray]:
        """Bivariate AMH density.

        c = [1 - θ + 2θ u_1 u_2 + θ^2 (1 - u_1)(1 - u_2) u_1 u_2] / (1 - θ(1 - u_1)(1 - u_2))^3.

        Parameters
        ----------
        u :
            Points in (0, 1)^2, shape (2,) or (n, 2).
        """
        u_arr = np.asarray(u, dtype=float)
        is_1d = u_arr.ndim == 1
        if is_1d:
            u_arr = u_arr.reshape(1, -1)

        u1 = np.clip(u_arr[:, 0], 1e-15, 1.0 - 1e-15)
        u2 = np.clip(u_arr[:, 1], 1e-15, 1.0 - 1e-15)
        th = self.theta

        denom = (1.0 - th * (1.0 - u1) * (1.0 - u2)) ** 3
        num = 1.0 - th + 2.0 * th * u1 * u2 + th**2 * (1.0 - u1) * (1.0 - u2) * u1 * u2
        res = num / np.maximum(denom, 1e-300)
        return float(res[0]) if is_1d else res

    def kendall_tau(self) -> float:
        """Kendall's tau in closed form.

        τ = (3θ - 2)/(3θ) - 2(1 - θ)^2 ln(1 - θ) / (3θ^2), with τ = 0 at θ = 0. The range is
        about [-0.18, 1/3], so AMH only models weak dependence.
        """
        th = self.theta
        if abs(th) < 1e-8:
            return 0.0
        term1 = (3.0 * th - 2.0) / (3.0 * th)
        term2 = (2.0 * (1.0 - th) ** 2) / (3.0 * th**2) * np.log(1.0 - th)
        return float(term1 - term2)

    def tail_dependence(self) -> Tuple[float, float]:
        """No tail dependence: (0, 0).

        Returns
        -------
        tuple of float
            (lambda_L, lambda_U).
        """
        return 0.0, 0.0

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Draw bivariate AMH pairs by conditional inversion.

        The conditional CDF and its inverse come from the numerical defaults of ``Copula``.

        Parameters
        ----------
        n :
            Number of draws.
        rng :
            Random generator; a fresh ``default_rng()`` if omitted.

        Returns
        -------
        np.ndarray
            Shape (n, 2): u1 is uniform and u2 = C_{2|1}^{-1}(w | u1) for an independent uniform w
            (conditional inversion). The draw is bivariate even when ``dim > 2``.
        """
        if rng is None:
            rng = np.random.default_rng()
        u1 = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
        w = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
        u2 = np.asarray(self.inverse_conditional_cdf(w, u1), dtype=float)
        return np.column_stack((u1, u2))
