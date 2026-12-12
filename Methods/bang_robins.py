"""Doubly robust regression estimator of Bang & Robins (2005, Biometrics).

"Doubly Robust Estimation in Missing Data and Causal Inference Models".

Target: mu = E[Y] when Y is observed only if D = 1 (MAR given covariates).

Steps
    1. Fit the propensity model  P(D = 1 | X) = expit(a'(1, X))  by maximum
       likelihood on all observations, giving pi_hat_i.
    2. Fit the outcome regression on the respondents (D = 1), augmented with
       the "clever covariate" 1 / pi_hat:
           E[Y | D = 1, X] = b'(1, X) + phi / pi_hat(X)
    3. Predict for *all* observations and average:
           mu_hat = n^{-1} sum_i m_hat(X_i),
           m_hat(X_i) = b_hat'(1, X_i) + phi_hat / pi_hat_i

Because the OLS normal equation for the clever covariate forces
sum_i D_i (Y_i - m_hat_i) / pi_hat_i = 0, mu_hat equals the AIPW estimator
evaluated at m_hat. It is therefore consistent if either the propensity model
or the outcome model is correctly specified.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression


def bang_robins(
    df: pd.DataFrame,
    outcome_covariates: list[str] | None = None,
    propensity_covariates: list[str] | None = None,
    y: str = "Y_obs",
    d: str = "D",
) -> dict:
    """Bang-Robins doubly robust estimate of E[Y].

    Covariate lists default to the working models stored in ``df.attrs`` by
    ``qzl_dgp.simulate``. Returns a dict with the estimate, its standard error,
    a 95% confidence interval, the coefficient on the clever covariate, and the
    fitted nuisance values.

    The standard error is based on the efficient influence function
    m_i + D_i (Y_i - m_i) / pi_i - mu. It ignores the estimation of the
    nuisance parameters, so it is exact (asymptotically) only when both working
    models are correct; otherwise use the bootstrap.
    """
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

    # 2. Outcome regression on respondents with the clever covariate 1 / pi_hat.
    W = np.column_stack([Xo, 1 / pi_hat])
    out_model = LinearRegression().fit(W[D], Y[D])

    # 3. Average the predictions over the full sample.
    m_hat = out_model.predict(W)
    mu_hat = m_hat.mean()

    resid = np.where(D, Y - m_hat, 0.0)  # Y is never used where D = 0
    infl = m_hat + D * resid / pi_hat - mu_hat
    se = infl.std(ddof=1) / np.sqrt(n)

    return dict(
        estimate=mu_hat,
        se=se,
        ci=(mu_hat - 1.96 * se, mu_hat + 1.96 * se),
        phi=out_model.coef_[-1],
        pi_hat=pi_hat,
        m_hat=m_hat,
    )


if __name__ == "__main__":
    from qzl_dgp import DESIGNS, simulate

    for design in DESIGNS:
        dgp = simulate(n=1000, design=design, rng=42)
        res = bang_robins(dgp)
        print(
            f"Design {design:>2}: truth={dgp.attrs['true_mean']:8.3f}  "
            f"BR={res['estimate']:8.3f}  se={res['se']:6.3f}  "
            f"complete-case={dgp.Y_obs.mean():8.3f}"
        )
