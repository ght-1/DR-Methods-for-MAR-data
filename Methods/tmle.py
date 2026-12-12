"""Targeted maximum likelihood estimator of van der Laan & Rubin (2006).

"Targeted Maximum Likelihood Learning", The International Journal of
Biostatistics 2(1), Article 11.

Target: mu = E[Y] when Y is observed only if D = 1 (MAR given covariates).

Steps
    1. Fit the propensity model  P(D = 1 | X) = expit(a'(1, X))  by maximum
       likelihood on all observations, giving pi_hat_i.
    2. Fit an initial outcome regression on the respondents (D = 1):
           m0(X) = b'(1, X)
    3. Targeting step. Fluctuate the initial fit along the "clever covariate"
       H(X) = 1 / pi_hat(X), holding m0 fixed as an offset, and estimate the
       fluctuation parameter epsilon by maximum likelihood on the respondents:
           linear:    m_eps(X) = m0(X) + eps * H(X)
           logistic:  logit m_eps*(X) = logit m0*(X) + eps * H(X)
       (the logistic version works on Y* = (Y - a) / (b - a) in [0, 1]).
    4. Predict for *all* observations with the updated fit and average:
           mu_hat = n^{-1} sum_i m_hat(X_i)

The score equation for epsilon is sum_i D_i (Y_i - m_hat_i) / pi_hat_i = 0,
i.e. the efficient influence function equation, so mu_hat is a substitution
estimator that also equals AIPW evaluated at m_hat. It is consistent if either
the propensity model or the outcome model is correctly specified.

Difference from Bang & Robins (2005): there the coefficient on 1 / pi_hat is
estimated jointly with b in a single regression; here b is estimated first and
only epsilon is estimated in the targeting step.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LinearRegression, LogisticRegression


def _logistic_epsilon(y: np.ndarray, offset: np.ndarray, h: np.ndarray) -> float:
    """MLE of eps in logit E[y] = offset + eps * h (y in [0, 1]), by Newton."""
    eps = 0.0
    for _ in range(100):
        p = expit(offset + eps * h)
        score = np.sum(h * (y - p))
        info = np.sum(h**2 * p * (1 - p))
        if info <= 0:
            break
        step = score / info
        eps += step
        if abs(step) < 1e-12:
            break
    return eps


def tmle(
    df: pd.DataFrame,
    outcome_covariates: list[str] | None = None,
    propensity_covariates: list[str] | None = None,
    y: str = "Y_obs",
    d: str = "D",
    fluctuation: str = "linear",
) -> dict:
    """TMLE of E[Y].

    Covariate lists default to the working models stored in ``df.attrs`` by
    ``qzl_dgp.simulate``. Returns a dict with the estimate, its standard error,
    a 95% confidence interval, the fluctuation parameter epsilon, and the
    fitted nuisance values (``m_hat`` is the targeted outcome regression,
    ``m_init`` the initial one).

    ``fluctuation`` selects the parametric submodel of the targeting step:
    ``"linear"`` (normal working model, as in the 2006 paper) or ``"logistic"``
    (outcome rescaled to [0, 1] by its observed range, which keeps the
    predictions, and hence the estimate, inside that range).

    The standard error is based on the efficient influence function
    m_i + D_i (Y_i - m_i) / pi_i - mu. It ignores the estimation of the
    nuisance parameters, so it is exact (asymptotically) only when both working
    models are correct; otherwise use the bootstrap.
    """
    if fluctuation not in ("linear", "logistic"):
        raise ValueError("fluctuation must be 'linear' or 'logistic'")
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
    H = 1 / pi_hat  # clever covariate

    # 2. Initial outcome regression on respondents.
    m_init = LinearRegression().fit(Xo[D], Y[D]).predict(Xo)

    # 3. Targeting step: one-dimensional MLE for epsilon, m_init as offset.
    if fluctuation == "linear":
        epsilon = np.sum(H[D] * (Y[D] - m_init[D])) / np.sum(H[D] ** 2)
        m_hat = m_init + epsilon * H
    else:
        lo, hi = Y[D].min(), Y[D].max()
        y_star = (Y[D] - lo) / (hi - lo)
        offset = logit(np.clip((m_init - lo) / (hi - lo), 1e-6, 1 - 1e-6))
        epsilon = _logistic_epsilon(y_star, offset[D], H[D])
        m_hat = lo + (hi - lo) * expit(offset + epsilon * H)

    # 4. Substitution estimator: average the targeted predictions.
    mu_hat = m_hat.mean()

    resid = np.where(D, Y - m_hat, 0.0)  # Y is never used where D = 0
    infl = m_hat + D * resid / pi_hat - mu_hat
    se = infl.std(ddof=1) / np.sqrt(n)

    return dict(
        estimate=mu_hat,
        se=se,
        ci=(mu_hat - 1.96 * se, mu_hat + 1.96 * se),
        epsilon=epsilon,
        pi_hat=pi_hat,
        m_hat=m_hat,
        m_init=m_init,
    )


if __name__ == "__main__":
    from bang_robins import bang_robins
    from qzl_dgp import DESIGNS, simulate

    for design in DESIGNS:
        dgp = simulate(n=1000, design=design, rng=42)
        lin = tmle(dgp)
        log = tmle(dgp, fluctuation="logistic")
        br = bang_robins(dgp)
        print(
            f"Design {design:>2}: truth={dgp.attrs['true_mean']:8.3f}  "
            f"TMLE={lin['estimate']:8.3f}  se={lin['se']:6.3f}  "
            f"TMLE-logistic={log['estimate']:8.3f}  BR={br['estimate']:8.3f}  "
            f"complete-case={dgp.Y_obs.mean():8.3f}"
        )
