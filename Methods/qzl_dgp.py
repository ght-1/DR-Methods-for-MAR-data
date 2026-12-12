"""Data generating process of Qin, Zhang & Leung (2017, JBES), Section 3.1.

"Efficient Augmented Inverse Probability Weighted Estimation in Missing Data
Problems", Simulation Study 1 (Designs 1-4, Table 1) and Study 1' (Designs
1'-4', the Kang & Schafer 2007 set-up).

For observation i:
    Z_i = (Z_i1, ..., Z_i4) ~ N(0, I_4),   e_i ~ N(0, 1) independent of Z_i
    X_i = Z_i                                             (Design 1)
    X_i1 = exp(Z_i1 / 2)
    X_i2 = Z_i2 / (1 + exp(Z_i1)) + 10
    X_i3 = (Z_i1 Z_i3 / 25 + 0.6)^3
    X_i4 = (Z_i2 + Z_i4)^2         (Designs 2-4)
    X_i4 = (Z_i2 + Z_i4 + 20)^2    (Designs 1'-4')

    Y_i = b'(1, X_i) + e_i  (Designs 1, 3)    Y_i = b'(1, Z_i) + e_i  (2, 4, 1'-4')
    logit P(D_i = 1) = a'(1, X_i)  (Designs 1, 2)
    logit P(D_i = 1) = a'(1, Z_i)  (Designs 3, 4, 1'-4')

D_i = 1 means Y_i is observed (MAR given the covariates). The target is E[Y].

Note on Design 2: Table 1 prints a0 = -65. With that value the mean of the
linear predictor is about -58, so P(D = 1) is about 1e-25 and no outcome is
ever observed. a0 = -6.5 gives a response rate of about 57%, comparable to the
other designs (about 50%), so the printed value is taken to be a typo. The
default uses -6.5; pass ``design2_a0=-65`` to use the printed value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Table 1: coefficient vectors (intercept, coef_1, ..., coef_4).
PARAMS = {
    "1": dict(a=[0.0, -1.0, 0.5, -0.25, -0.1], b=[210.0, 27.4, 13.7, 13.7, 13.7]),
    "2": dict(a=[-6.5, -1.7, 0.87, 0.23, 0.0], b=[210.0, 27.4, 13.7, 13.7, 13.7]),
    "3": dict(a=[0.0, -1.0, 0.5, -0.25, -0.1], b=[35.4, 51.3, 0.0, -130.0, 0.0]),
    "4": dict(a=[0.0, -1.0, 0.5, -0.25, -0.1], b=[210.0, 27.4, 13.7, 13.7, 13.7]),
}
# Designs 1'-4' all use the Design 1 parameters.
for _d in ("1'", "2'", "3'", "4'"):
    PARAMS[_d] = PARAMS["1"]

# Which covariates drive the true outcome and propensity models.
TRUE_MODELS = {
    "1": dict(outcome="X", propensity="X"),  # X = Z in Design 1
    "2": dict(outcome="Z", propensity="X"),
    "3": dict(outcome="X", propensity="Z"),
    "4": dict(outcome="Z", propensity="Z"),
    **{d: dict(outcome="Z", propensity="Z") for d in ("1'", "2'", "3'", "4'")},
}

# Covariates the analyst uses to fit the working models. In Study 1 every
# working model is linear in X. In Study 1' the data are identical across
# designs and only these choices differ.
WORKING_MODELS = {
    "1": dict(outcome="X", propensity="X"),
    "2": dict(outcome="X", propensity="X"),
    "3": dict(outcome="X", propensity="X"),
    "4": dict(outcome="X", propensity="X"),
    "1'": dict(outcome="Z", propensity="Z"),  # both correct
    "2'": dict(outcome="X", propensity="Z"),  # only propensity correct
    "3'": dict(outcome="Z", propensity="X"),  # only outcome correct
    "4'": dict(outcome="X", propensity="X"),  # both wrong
}

DESIGNS = tuple(PARAMS)


def _transform(Z: np.ndarray, kang_schafer: bool) -> np.ndarray:
    z1, z2, z3, z4 = Z.T
    shift = 20.0 if kang_schafer else 0.0
    return np.column_stack([
        np.exp(z1 / 2),
        z2 / (1 + np.exp(z1)) + 10,
        (z1 * z3 / 25 + 0.6) ** 3,
        (z2 + z4 + shift) ** 2,
    ])


def _params(design: str, design2_a0: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.array(PARAMS[design]["a"], dtype=float)
    b = np.array(PARAMS[design]["b"], dtype=float)
    if design == "2":
        a[0] = design2_a0
    return a, b


def true_mean(design: str) -> float:
    """Population value of E[Y] for a design (the estimand)."""
    design = str(design)
    if design not in PARAMS:
        raise ValueError(f"design must be one of {DESIGNS}")
    if design == "3":
        # E[X1] = exp(1/8); E[X3] = 0.6^3 + 3 * 0.6 * E[(Z1 Z3 / 25)^2] = 0.216 + 1.8/625
        return 35.4 + 51.3 * np.exp(1 / 8) - 130.0 * (0.216 + 1.8 / 625)
    return 210.0  # Y linear in Z (or X = Z): E[Y] = b0


def simulate(
    n: int = 1000,
    design: str = "1",
    rng: np.random.Generator | int | None = None,
    design2_a0: float = -6.5,
    working_model: str | dict | None = None,
) -> pd.DataFrame:
    """Draw one sample of size ``n`` from the given design.

    ``design`` is the true model: it alone determines how the data are
    generated. ``working_model`` (a key of ``WORKING_MODELS`` or a dict such as
    ``{"outcome": "Z", "propensity": "X"}``) only sets the covariate lists
    stored in ``df.attrs``, which the estimators use by default; ``None`` uses
    the working model paired with ``design``.

    Returns a DataFrame with columns
        Z1-Z4   latent normal covariates
        X1-X4   observed (transformed) covariates; X = Z in Design 1
        D       response indicator (1 = Y observed)
        Y       full outcome (unavailable in practice when D = 0)
        Y_obs   Y where D = 1, NaN otherwise
        pi      true response probability P(D = 1 | covariates)
    ``df.attrs`` holds the design, the true mean, and the working-model covariates.
    """
    design = str(design)
    if design not in PARAMS:
        raise ValueError(f"design must be one of {DESIGNS}")
    rng = np.random.default_rng(rng)
    a, b = _params(design, design2_a0)

    Z = rng.standard_normal((n, 4))
    e = rng.standard_normal(n)
    X = Z.copy() if design == "1" else _transform(Z, kang_schafer=design.endswith("'"))

    cov = {"X": X, "Z": Z}
    true = TRUE_MODELS[design]
    ones = np.ones((n, 1))
    Y = np.hstack([ones, cov[true["outcome"]]]) @ b + e
    pi = 1 / (1 + np.exp(-(np.hstack([ones, cov[true["propensity"]]]) @ a)))
    D = rng.binomial(1, pi)

    df = pd.DataFrame(
        np.column_stack([Z, X]), columns=[f"Z{j}" for j in range(1, 5)] + [f"X{j}" for j in range(1, 5)]
    )
    df["D"] = D
    df["Y"] = Y
    df["Y_obs"] = np.where(D == 1, Y, np.nan)
    df["pi"] = pi

    if working_model is None:
        working_model = design
    if isinstance(working_model, dict):
        wm = working_model
    else:
        working_model = str(working_model)
        if working_model not in WORKING_MODELS:
            raise ValueError(f"working_model must be one of {tuple(WORKING_MODELS)} or a dict")
        wm = WORKING_MODELS[working_model]
    df.attrs.update(
        design=design,
        true_mean=true_mean(design),
        working_model=working_model,
        outcome_covariates=[f"{wm['outcome']}{j}" for j in range(1, 5)],
        propensity_covariates=[f"{wm['propensity']}{j}" for j in range(1, 5)],
    )
    return df


def replications(design: str, n_reps: int = 5000, n: int = 1000, seed: int = 0, **kwargs):
    """Yield ``n_reps`` independent samples (the paper uses 5000 reps of N = 1000)."""
    for child in np.random.SeedSequence(seed).spawn(n_reps):
        yield simulate(n=n, design=design, rng=np.random.default_rng(child), **kwargs)


if __name__ == "__main__":
    # Sanity check: response rate, true mean vs. full-data and complete-case means.
    for d in DESIGNS:
        df = simulate(n=200_000, design=d, rng=1)
        print(
            f"Design {d:>2}: P(D=1)={df.D.mean():.3f}  E[Y]={df.attrs['true_mean']:.3f}  "
            f"mean(Y)={df.Y.mean():.3f}  complete-case={df.Y_obs.mean():.3f}"
        )
