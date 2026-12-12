"""Efficient ("new") AIPW estimator of Qin, Zhang & Leung (2017, JBES).

"Efficient Augmented Inverse Probability Weighted Estimation in Missing Data
Problems", Journal of Business & Economic Statistics 35(1), 86-97, Section 2.

Target: mu = E[Y] when Y is observed only if D = 1 (MAR given covariates).
In the paper's notation the full-data estimating function is U(mu) = Y - mu,
W are the covariates and omega(W; eta) = pi(X) is the propensity score.

Steps
    1. Fit the propensity model  P(D = 1 | X) = expit(eta'(1, X))  by maximum
       likelihood on all observations, giving pi_hat_i.
    2. Fit a working outcome regression m(X) = b'(1, X) on the respondents and
       form an initial estimate mu_0 (ordinary AIPW). The working model for
       E[U(mu) | X] is then  q_hat_i = m_hat_i - mu_0.
    3. Solve the estimating equation (2.6),
           E_n[ D (Y - mu) / pi_hat - A(q_hat) - tau' A(q_hat, q_tilde) ] = 0,
       where A(q) = (D - pi_hat) / pi_hat * q, and
           q_tilde = (d pi / d eta) / (1 - pi) = pi_hat * (1, X)
       makes A(q_tilde) = (D - pi_hat)(1, X) the propensity score function.
       The coefficient tau = B2^{-1} B1 is
           B1 = E_n[ D (1 - pi) (Y - m) / pi^2 * g ],
           B2 = E_n[ (D - pi)^2 / pi^2 * g g' ],        g = (q_hat, q_tilde')'.
       Since D (Y - mu) / pi - A(q_hat) = D (Y - m) / pi + m - mu, the solution
       is explicit:
           mu_hat = E_n[ m + D (Y - m) / pi ] - tau' E_n[ A(q_hat, q_tilde) ]
       i.e. AIPW minus its (estimated) projection on A(q_hat, q_tilde).
       Steps 2-3 can be iterated, replacing mu_0 by mu_hat.
    4. Standard error: M-estimation sandwich over the stacked estimating
       equations of (eta, b, mu_0, tau, mu), so that the estimation of every
       nuisance quantity is accounted for.

Properties (Theorem 1). mu_hat is doubly robust. If the propensity model is
correct, tau estimates the population least-squares coefficient of the AIPW
estimating function on A(q, q_tilde), so mu_hat is at least as efficient as
both IPW and AIPW even when the outcome model is wrong. If the outcome model is
correct, tau -> 0 and mu_hat is asymptotically equivalent to AIPW.

Difference from Bang & Robins (2005) and TMLE: those modify the outcome
regression so that the AIPW correction term vanishes; here the outcome
regression is left alone and the AIPW estimating function itself is
recombined with the augmentation terms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression


def _outcome_weight(pi, kind: str):
    if kind == "ols":
        return np.ones_like(pi)
    if kind == "wls":
        return 1 / pi
    return (1 - pi) / pi**2  # "ctd"


def _stacked_psi(theta: np.ndarray, data: dict, fixed: dict | None) -> np.ndarray:
    """Per-observation estimating functions (n x dim theta), complex-safe.

    With ``fixed=None`` theta = (eta, b, mu_0, tau, mu):
        (D - pi) r                                       propensity score MLE
        D w(pi) (Y - b't) t                              (weighted) outcome LS
        m + D (Y - m) / pi - mu_0                        initial AIPW
        a a' tau - D (1 - pi)(Y - m) / pi^2 g            tau = B2^{-1} B1
        m + D (Y - m) / pi - tau' a - mu                 equation (2.6)
    where m = b't, g = (m - mu_q, pi r), a = (D - pi) / pi g and mu_q is mu_0
    (single pass) or mu (iterated to convergence).
    With ``fixed`` = dict(tau, mu_q), theta = (eta, b, mu) and tau, mu_q are
    treated as known.
    """
    D, Y, R, T = data["D"], data["Y"], data["R"], data["T"]
    p, k = R.shape[1], T.shape[1]
    eta, b = theta[:p], theta[p : p + k]
    pi = 1 / (1 + np.exp(-(R @ eta)))
    m = T @ b
    resid = D * (Y - m)
    aipw_i = m + resid / pi

    psi_eta = (D - pi)[:, None] * R
    psi_b = (_outcome_weight(pi, data["outcome_weights"]) * resid)[:, None] * T

    if fixed is None:
        mu0, tau, mu = theta[p + k], theta[p + k + 1 : -1], theta[-1]
        mu_q = mu if data["iterated"] else mu0
        extra = [(aipw_i - mu0)[:, None]]
    else:
        tau, mu_q, mu = fixed["tau"], fixed["mu_q"], theta[-1]
        extra = []

    g = np.column_stack([m - mu_q, pi[:, None] * R])
    a = ((D - pi) / pi)[:, None] * g
    if fixed is None:
        extra.append(a * (a @ tau)[:, None] - ((1 - pi) * resid / pi**2)[:, None] * g)
    psi_mu = (aipw_i - a @ tau - mu)[:, None]
    return np.column_stack([psi_eta, psi_b, *extra, psi_mu])


def _sandwich(psi, theta: np.ndarray, h: float = 1e-30) -> np.ndarray:
    """J^{-1} S J^{-T} / n, with J = E_n[d psi / d theta'] by complex step."""
    psi0 = psi(theta.astype(float))
    n, dim = psi0.shape
    J = np.empty((dim, dim))
    for j in range(dim):
        th = theta.astype(complex)
        th[j] += 1j * h
        J[:, j] = psi(th).imag.mean(axis=0) / h
    S = psi0.T @ psi0 / n
    J_inv = np.linalg.inv(J)
    return J_inv @ S @ J_inv.T / n


def qzl_aipw(
    df: pd.DataFrame,
    outcome_covariates: list[str] | None = None,
    propensity_covariates: list[str] | None = None,
    y: str = "Y_obs",
    d: str = "D",
    outcome_weights: str = "ols",
    max_iter: int = 1,
    tol: float = 1e-10,
    sandwich: str = "full",
) -> dict:
    """Qin-Zhang-Leung efficient AIPW estimate of E[Y].

    Covariate lists default to the working models stored in ``df.attrs`` by
    ``qzl_dgp.simulate``. Returns a dict with the estimate, its standard error,
    a 95% confidence interval, the projection coefficient tau (first element:
    coefficient on A(q_hat); remaining: on the propensity score function), the
    fitted nuisance values, and the ordinary AIPW estimate used as the initial
    value (``aipw``).

    ``outcome_weights`` selects how the working outcome regression of Step 2 is
    fitted on the respondents: ``"ols"`` (unweighted), ``"wls"`` (weights
    1 / pi_hat) or ``"ctd"`` (weights (1 - pi_hat) / pi_hat^2, the modified
    Cao-Tsiatis-Davidian criterion); the last two are the paper's suggestions.

    ``max_iter`` is the number of passes through Steps 2-3. The default 1 is
    the three-step procedure; larger values iterate (stopping once the estimate
    changes by less than ``tol``), as the paper says is possible.

    The standard error is an M-estimation sandwich, V = J^{-1} S J^{-T} / n,
    from stacking the estimating equations of every estimated quantity (see
    ``_stacked_psi``); J is computed exactly by complex-step differentiation.
    ``sandwich`` selects the stack:
        ``"full"``  (eta, b, mu_0, tau, mu): accounts for all estimated
                    quantities, including tau and the initial estimate mu_0
                    that enters q_hat. Valid if either working model is correct
                    (and a consistent estimate of the sampling variance of
                    mu_hat around its probability limit otherwise).
        ``"paper"`` (eta, b, mu) with tau and q_hat's mu_0 held fixed, as in
                    the paper's Appendix. Ignores the variability of tau, which
                    is asymptotically negligible when the propensity model is
                    correct (E[A] = 0) but not otherwise.
    The equations hold exactly at the estimate for ``max_iter=1`` or once the
    iteration has converged.
    """
    if outcome_weights not in ("ols", "wls", "ctd"):
        raise ValueError("outcome_weights must be 'ols', 'wls' or 'ctd'")
    if sandwich not in ("full", "paper"):
        raise ValueError("sandwich must be 'full' or 'paper'")
    outcome_covariates = outcome_covariates or df.attrs["outcome_covariates"]
    propensity_covariates = propensity_covariates or df.attrs["propensity_covariates"]

    D = df[d].to_numpy().astype(bool)
    Y = df[y].to_numpy(dtype=float)
    Xo = df[outcome_covariates].to_numpy(dtype=float)
    Xp = df[propensity_covariates].to_numpy(dtype=float)
    n = len(df)

    # 1. Propensity score: unpenalised logistic regression (MLE).
    ps_model = LogisticRegression(C=np.inf, max_iter=10_000, tol=1e-10).fit(Xp, D)
    pi_hat = ps_model.predict_proba(Xp)[:, 1]

    # 2. Working outcome regression on respondents, and the initial estimate.
    weights = {"ols": None, "wls": 1 / pi_hat, "ctd": (1 - pi_hat) / pi_hat**2}[outcome_weights]
    out_model = LinearRegression().fit(
        Xo[D], Y[D], sample_weight=None if weights is None else weights[D]
    )
    m_hat = out_model.predict(Xo)
    resid = np.where(D, Y - m_hat, 0.0)  # Y is never used where D = 0
    aipw_i = m_hat + D * resid / pi_hat
    aipw = aipw_i.mean()

    # 3. Project the AIPW estimating function on A(q_hat, q_tilde).
    q_tilde = pi_hat[:, None] * np.column_stack([np.ones(n), Xp])
    aug = (D - pi_hat) / pi_hat  # A(q) = aug * q

    mu_hat = aipw
    for _ in range(max_iter):
        g = np.column_stack([m_hat - mu_hat, q_tilde])  # (q_hat, q_tilde)
        A = aug[:, None] * g
        B1 = (D * (1 - pi_hat) * resid / pi_hat**2) @ g / n
        B2 = A.T @ A / n
        tau = np.linalg.lstsq(B2, B1, rcond=None)[0]
        mu_q = mu_hat  # the mu used in q_hat for this tau
        mu_new = aipw - tau @ A.mean(axis=0)
        converged = abs(mu_new - mu_hat) < tol
        mu_hat = mu_new
        if converged:
            break

    # Sandwich variance from the stacked estimating equations.
    eta = np.r_[ps_model.intercept_, ps_model.coef_.ravel()]
    b = np.r_[out_model.intercept_, out_model.coef_]
    data = dict(
        D=D.astype(float),
        Y=np.where(D, Y, 0.0),  # Y is never used where D = 0
        R=np.column_stack([np.ones(n), Xp]),
        T=np.column_stack([np.ones(n), Xo]),
        outcome_weights=outcome_weights,
        iterated=max_iter > 1,
    )
    if sandwich == "full":
        theta = np.r_[eta, b, aipw, tau, mu_hat]
        fixed = None
    else:
        theta = np.r_[eta, b, mu_hat]
        fixed = dict(tau=tau, mu_q=mu_q)
    vcov = _sandwich(lambda th: _stacked_psi(th, data, fixed), theta)
    se = np.sqrt(vcov[-1, -1])

    return dict(
        estimate=mu_hat,
        se=se,
        ci=(mu_hat - 1.96 * se, mu_hat + 1.96 * se),
        tau=tau,
        pi_hat=pi_hat,
        m_hat=m_hat,
        aipw=aipw,
    )


if __name__ == "__main__":
    from bang_robins import bang_robins
    from qzl_dgp import DESIGNS, simulate
    from tmle import tmle

    for design in DESIGNS:
        dgp = simulate(n=1000, design=design, rng=42)
        res = qzl_aipw(dgp)
        print(
            f"Design {design:>2}: truth={dgp.attrs['true_mean']:8.3f}  "
            f"AIPWnew={res['estimate']:8.3f}  se={res['se']:6.3f}  "
            f"AIPW={res['aipw']:8.3f}  TMLE={tmle(dgp)['estimate']:8.3f}  "
            f"BR={bang_robins(dgp)['estimate']:8.3f}  "
            f"complete-case={dgp.Y_obs.mean():8.3f}"
        )
