"""Monte Carlo simulations as in Tables 2 and 3 of Qin, Zhang & Leung (2017, JBES).

For each replication a sample is drawn with ``qzl_dgp.simulate`` from the
chosen true model (``TRUE_MODELS``), every requested estimator of E[Y] is fitted
with the chosen working model (``WORKING_MODELS``), and the estimates are
summarised as in the paper:

    Bias  median of (estimate - truth)
    MSE   median of the estimated standard errors
    MAE   median of |estimate - truth|
    SD    Monte Carlo standard deviation of the estimates
    RMSE  root mean squared error
    COV   coverage of estimate +/- 1.96 SE

Table 2 uses true models 1-4 with working models linear in X; Table 3 uses
the Kang-Schafer data (true model 1'; 1'-4' give the same data) with working
models 1'-4' (both correct / only propensity / only outcome / both wrong).
Both use 5000 replications of N = 1000.

Example (from the project root):
    from Simulations.qzl_simulation import run_simulation
    table = run_simulation(n_reps=5000, n=1000,
                           methods=["bang_robins.py", "tmle.py", "qzl_aipw.py"],
                           true_model="1'", working_model="2'", seed=2017)
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "Methods") not in sys.path:
    sys.path.insert(0, str(ROOT / "Methods"))

from bang_robins import bang_robins  # noqa: E402
from qzl_aipw import qzl_aipw  # noqa: E402
from qzl_dgp import TRUE_MODELS, WORKING_MODELS, simulate, true_mean  # noqa: E402
from tmle import tmle  # noqa: E402

# Method file (without .py) -> (row label, estimator function).
METHODS = {
    "bang_robins": ("Bang-Robins", bang_robins),
    "tmle": ("TMLE", tmle),
    "qzl_aipw": ("AIPWnew (QZL)", qzl_aipw),
}


def _method_key(method: str) -> str:
    key = Path(method).stem  # accepts "tmle", "tmle.py" or "Methods/tmle.py"
    if key not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {[k + '.py' for k in METHODS]}")
    return key


def _working_covariates(working_model: str | dict) -> tuple[dict, list[str], list[str]]:
    """Resolve a working model to (spec, outcome covariates, propensity covariates).

    ``working_model`` is a key of ``WORKING_MODELS`` or a dict such as
    ``{"outcome": "Z", "propensity": "X"}``.
    """
    if isinstance(working_model, dict):
        spec = dict(working_model)
    else:
        key = str(working_model)
        if key not in WORKING_MODELS:
            raise ValueError(f"working_model must be one of {tuple(WORKING_MODELS)} or a dict")
        spec = WORKING_MODELS[key]
    for part in ("outcome", "propensity"):
        if spec.get(part) not in ("X", "Z"):
            raise ValueError(f"working_model[{part!r}] must be 'X' or 'Z', got {spec.get(part)!r}")
    return (
        spec,
        [f"{spec['outcome']}{j}" for j in range(1, 5)],
        [f"{spec['propensity']}{j}" for j in range(1, 5)],
    )


def _one_rep(
    seed: np.random.SeedSequence,
    n: int,
    true_model: str,
    outcome_cov: list[str],
    propensity_cov: list[str],
    keys: list[str],
    dgp_kwargs: dict,
):
    """Draw one sample from the true model, fit the working model, return [(method key, estimate, se), ...]."""
    # Data come from the true model only; the working model enters through the covariate lists.
    df = simulate(
        n=n, design=true_model, rng=np.random.default_rng(seed),
        working_model={"outcome": outcome_cov[0][0], "propensity": propensity_cov[0][0]},
        **dgp_kwargs,
    )
    out = []
    for key in keys:
        r = METHODS[key][1](df, outcome_covariates=outcome_cov, propensity_covariates=propensity_cov)
        out.append((key, r["estimate"], r["se"]))
    return out


def summarise(draws: pd.DataFrame, truth: float) -> pd.DataFrame:
    """Table 2/3 statistics per method from a long table of draws."""

    def stats(g: pd.DataFrame) -> pd.Series:
        err = g["estimate"] - truth
        return pd.Series({
            "Bias": err.median(),
            "MSE": g["se"].median(),
            "MAE": err.abs().median(),
            "SD": g["estimate"].std(ddof=1),
            "RMSE": np.sqrt((err**2).mean()),
            "COV": (err.abs() <= 1.96 * g["se"]).mean(),
        })

    order = list(dict.fromkeys(draws["method"]))
    return draws.groupby("method", sort=False)[["estimate", "se"]].apply(stats).loc[order]


def run_simulation(
    n_reps: int = 5000,
    n: int = 1000,
    methods: str | list[str] = ("bang_robins.py", "tmle.py", "qzl_aipw.py"),
    true_model: str | int = "1",
    working_model: str | int | dict | None = None,
    seed: int | np.random.SeedSequence | None = 2017,
    n_jobs: int = 1,
    return_draws: bool = False,
    **dgp_kwargs,
):
    """Run a Table 2/3-style Monte Carlo study for one (true model, working model) pair.

    Parameters
    ----------
    n_reps : number of Monte Carlo replications.
    n : sample size of each replication.
    methods : a method file name or a list of them: ``"qzl_aipw.py"``,
        ``"tmle.py"``, ``"bang_robins.py"`` (the ``.py`` is optional).
        The rows of the returned table follow this order.
    true_model : key of ``qzl_dgp.TRUE_MODELS`` that generates the data:
        "1"-"4" (Table 2) or "1'"-"4'" (Table 3; these four produce the same data).
    working_model : key of ``qzl_dgp.WORKING_MODELS`` giving the covariates the
        estimators use for the outcome and propensity models, or a dict like
        ``{"outcome": "Z", "propensity": "X"}``. ``None`` uses the working model
        paired with ``true_model`` in the paper. Examples:
          Table 2: true_model "1"-"4", working_model "1" (linear in X)
          Table 3: true_model "1'", working_model "1'" (both correct),
                   "2'" (only propensity), "3'" (only outcome), "4'" (both wrong)
    seed : initial value of the seed sequence: an int (entropy), or an existing
        ``np.random.SeedSequence``. One child sequence is spawned per
        replication, so replication r uses the same data for every method.
        Note that spawning from a passed SeedSequence advances it, so calling
        again with the same object gives new (independent) draws; pass the int
        (or ``SeedSequence(ss.entropy)``) to reproduce a run exactly.
    n_jobs : worker processes; 1 runs serially, -1 uses all cores.
    return_draws : if True, also return the per-replication estimates.
    **dgp_kwargs : passed to ``simulate`` (e.g. ``design2_a0=-65``).

    Returns
    -------
    DataFrame with one row per method and columns Bias, MSE, MAE, SD, RMSE, COV
    (as in Table 2 of the paper); ``table.attrs`` records the settings. If
    ``return_draws``, a tuple ``(table, draws)`` with ``draws`` in long format
    (rep, method, estimate, se).
    """
    true_model = str(true_model)
    if true_model not in TRUE_MODELS:
        raise ValueError(f"true_model must be one of {tuple(TRUE_MODELS)}")
    if working_model is None:
        working_model = true_model
    if not isinstance(working_model, dict):
        working_model = str(working_model)
    wm_spec, outcome_cov, propensity_cov = _working_covariates(working_model)
    wm_label = working_model if isinstance(working_model, str) else (
        f"outcome~{wm_spec['outcome']}, propensity~{wm_spec['propensity']}"
    )
    if isinstance(methods, str):
        methods = [methods]
    keys = list(dict.fromkeys(_method_key(m) for m in methods))

    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    children = ss.spawn(n_reps)

    jobs = os.cpu_count() if n_jobs == -1 else n_jobs
    if jobs == 1:
        rows = [_one_rep(c, n, true_model, outcome_cov, propensity_cov, keys, dgp_kwargs) for c in children]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            rows = list(ex.map(
                _one_rep, children, [n] * n_reps, [true_model] * n_reps,
                [outcome_cov] * n_reps, [propensity_cov] * n_reps,
                [keys] * n_reps, [dgp_kwargs] * n_reps,
                chunksize=max(1, n_reps // (4 * jobs)),
            ))

    draws = pd.DataFrame(
        [(r, METHODS[k][0], est, se) for r, row in enumerate(rows) for k, est, se in row],
        columns=["rep", "method", "estimate", "se"],
    )
    truth = true_mean(true_model)
    table = summarise(draws, truth)
    table.index.name = f"True {true_model} / working {wm_label}"
    table.attrs.update(
        true_model=true_model,
        true_spec=TRUE_MODELS[true_model],
        working_model=wm_label,
        working_spec=wm_spec,
        outcome_correct=wm_spec["outcome"] == TRUE_MODELS[true_model]["outcome"] or true_model == "1",
        propensity_correct=wm_spec["propensity"] == TRUE_MODELS[true_model]["propensity"] or true_model == "1",
        truth=truth,
        n_reps=n_reps,
        n=n,
        seed_entropy=ss.entropy,
    )
    return (table, draws) if return_draws else table


if __name__ == "__main__":
    # Table 3 layout: same data (true model 1'), four working models.
    for wm in ("1'", "2'", "3'", "4'"):
        tab = run_simulation(n_reps=200, n=1000, true_model="1'", working_model=wm, seed=2017)
        print(tab.round(3).to_string(), "\n")
