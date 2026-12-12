# Doubly Robust Estimators for Missing Data Models

## Aim

This repository compares three **doubly robust (DR) estimators** of a population mean $\mathbb{E}[Y]$ when the outcome is **Missing At Random (MAR)**:

| Label | Estimator | Source |
|---|---|---|
| **AIPW** | Augmented Inverse Probability Weighting | Bang and Robins (2005) |
| **TMLE** | Targeted Maximum Likelihood Estimation | van der Laan and Rubin (2006) |
| **NAIPW** | New, more efficient AIPW | Qin, Zhang and Leung (2017) |

A DR estimator stays consistent if **either** the propensity (missingness) model **or** the outcome model is correctly specified. Qin, Zhang and Leung (2017) say their estimator is also more efficient. The project tests both claims with Monte Carlo simulations based on their Kang–Schafer design:

- **Data:** $N = 1000$ observations per sample, $R = 5000$ replications, true mean $\mu = 210$.
- **Scenarios (working models):**
  - 1′: both models correct
  - 2′: only the propensity model correct
  - 3′: only the outcome model correct
  - 4′: both models wrong
- **Metrics:** median bias, median standard error, median absolute error, Monte Carlo SD, RMSE and 95% coverage.

**Main finding:** all three estimators are about equally good when both models are correct. When one or both models are misspecified, NAIPW is clearly more stable and efficient. In scenarios 3′ and 4′, AIPW and TMLE are pushed off by extreme inverse-probability weights, while NAIPW is not.

The full write-up is in [Notebooks/Paper.ipynb](Notebooks/Paper.ipynb), with a rendered copy in [Notebooks/Paper.html](Notebooks/Paper.html). The PDF paper is in [Notebooks/Paper.pdf](Notebooks/Paper.pdf).

## Repository structure

```mermaid
flowchart TD
    L["Literature/<br/>Bang & Robins (2005), Kang & Schafer (2007),<br/>Qin, Zhang & Leung (2017), van der Laan & Rubin (2006),<br/>van der Laan & Rose (2011)"]

    subgraph M["Methods/"]
        DGP["qzl_dgp.py<br/>data-generating process<br/>(true & working models)"]
        BR["bang_robins.py<br/>AIPW"]
        TM["tmle.py<br/>TMLE"]
        QZL["qzl_aipw.py<br/>NAIPW"]
    end

    subgraph S["Simulations/"]
        SIM["qzl_simulation.py<br/>Monte Carlo runner"]
        RES["Results/<br/>true_1prime_working_{1..4}prime.csv"]
    end

    subgraph N["Notebooks/"]
        P["Paper.ipynb → Paper.html<br/>final write-up"]
        SB["Sandbox.ipynb, SB-GHT_DR.ipynb,<br/>claude_resp.ipynb, copilot_resp.ipynb<br/>working notebooks"]
    end

    L -. informs .-> M
    DGP --> SIM
    BR --> SIM
    TM --> SIM
    QZL --> SIM
    SIM --> RES
    RES --> P
```

```text
Final project/
├── Literature/              # Reference papers (PDF)
├── Methods/
│   ├── qzl_dgp.py           # Simulation designs (true and working models)
│   ├── bang_robins.py       # AIPW estimator
│   ├── tmle.py              # TMLE estimator
│   └── qzl_aipw.py          # Qin–Zhang–Leung NAIPW estimator
├── Simulations/
│   ├── qzl_simulation.py    # run_simulation(): Monte Carlo loop and summary statistics
│   └── Results/             # One CSV per scenario (working models 1′–4′)
├── Notebooks/
│   ├── Paper.ipynb          # Final paper (rendered: Paper.html)
│   └── ...                  # Sandbox and working notebooks
├── main.py
├── pyproject.toml           # Dependencies (managed with uv)
└── uv.lock
```

## Reproducing the results

The project needs Python ≥ 3.14 and uses [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Then run this from the project root:

```python
from Simulations.qzl_simulation import run_simulation

table = run_simulation(
    n_reps=5000, n=1000,
    methods=["bang_robins.py", "tmle.py", "qzl_aipw.py"],
    true_model="1'", working_model="2'", seed=42,
)
```

## References

- Bang, H. and J. M. Robins (2005). "Doubly Robust Estimation in Missing Data and Causal Inference Models." *Biometrics* 61(4): 962–972.
- Kang, J. D. Y. and J. L. Schafer (2007). "Demystifying Double Robustness." *Statistical Science* 22(4): 523–539.
- Qin, J., B. Zhang and D. H. Y. Leung (2017). "Efficient Augmented Inverse Probability Weighted Estimation in Missing Data Problems." *JBES* 35(1): 86–97.
- van der Laan, M. J. and D. Rubin (2006). "Targeted Maximum Likelihood Learning." *The International Journal of Biostatistics* 2(1).
