# State-Space Modeling & Bayesian Inference for Epidemiological Surveillance
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-013243?logo=numpy)
![Numba](https://img.shields.io/badge/Numba-JIT_Accelerated-00A3E0)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chimchng/kalman-epi-surveillance/blob/main/kalman_epi_surveillance.ipynb)

Public health surveillance data—such as daily infectious disease case counts—are inherently noisy due to reporting delays, weekend dips, and testing bottlenecks. Treating raw daily reports at face value can obscure real transmission dynamics or trigger false alarms.

This repository implements a **Local-Level State-Space Model (Kalman Filter)** combined with a **Numba-accelerated Metropolis-Hastings MCMC sampler** to separate administrative reporting noise ($V$) from the underlying latent epidemic trajectory ($W$).

## Data Source

Daily confirmed case counts are retrieved from the open-access [Our World in Data COVID-19 Dataset](https://github.com/owid/covid-19-data) (licensed under Creative Commons BY 4.0, originally compiled from World Health Organization surveillance reports).


## Model Formulation

$$
\begin{aligned}
y_t &= x_t + v_t, \quad v_t \sim \mathcal{N}(0, V) \quad \text{(Observation / reporting noise)} \\
x_t &= x_{t-1} + w_t, \quad w_t ~ \mathcal{N}(0, W) \quad \text{(Latent epidemiological state)}
\end{aligned}
$$

- **Maximum Likelihood Estimation (MLE):** Estimates measurement and state noise variances $(V, W)$ via prediction-error decomposition.
- **Bayesian Uncertainty Quantification:** Runs two parallel random-walk Metropolis-Hastings chains compiled with `@njit` (Numba) to obtain full posterior distributions over $(V, W)$ and the signal-to-noise ratio $q = W/V$.

- ### Why Bayesian MCMC + Numba?

- **Why MCMC over MLE alone?** While Maximum Likelihood Estimation (MLE) provides fast point estimates for $(V, W)$, epidemiological surveillance series often exhibit flat or multimodal likelihood surfaces (as seen in the bimodal posterior of $q = W/V$). Random-walk Metropolis-Hastings samples the full posterior distribution, quantifying parameter uncertainty and propagating it into 95% credible intervals rather than relying on a single point estimate.
- **Why Numba (`@njit`)?** Sequential Kalman filter recursions cannot be vectorized across time steps in standard NumPy, and evaluating thousands of MCMC proposals in pure Python introduces heavy interpreter overhead. Compiling the inner filtering and sampling loops to native machine code via `@njit` delivers C-like execution speeds while keeping the codebase self-contained in readable Python.

## How to Run

```bash
pip install -r requirements.txt
python kalman_epi_surveillance.py
```

The script fetches open surveillance time series from Our World in Data (with an offline synthetic fallback), prints parameter estimates and 95% credible intervals, and generates two diagnostic figures (`kalman_filtered_incidence.png` and `posterior_snr.png`).

## Epidemiological & Biological Interpretation

In infectious disease surveillance, daily reported case series reflect both true underlying transmission dynamics and operational or reporting artifacts. Within a local-level state-space formulation, the latent state $x_t$ represents the underlying trajectory of observable incidence, while the observed series $y_t$ includes measurement noise $v_t \sim \mathcal{N}(0, V)$ and state innovations $w_t \sim \mathcal{N}(0, W)$:

- **Observation Variance ($V$) — Reporting & Surveillance Noise:** Captures day-to-day reporting jitter, administrative batching, testing capacity fluctuations, and surveillance revisions that do not alter the true underlying transmission curve.
- **Process Variance ($W$) — Underlying Epidemiological Volatility:** Reflects genuine shifts in the latent incidence level driven by changes in contact rates, population immunity, public health interventions, or viral transmissibility.
- **Signal-to-Noise Ratio ($q = W / V$):** Summarizes the relative balance between true dynamical shifts and reporting noise. High $q$ values indicate that observed changes largely track real shifts in incidence (warranting faster filter adaptation), whereas low $q$ values imply that short-term fluctuations are dominated by reporting noise and call for stronger smoothing.
- **Standardized Innovations ($e_t / \sqrt{F_t}$):** One-step-ahead prediction residuals scaled by their forecast standard deviation serve as an online diagnostic for model adequacy. Persistent autocorrelation or large excursions beyond $\pm 2$ to $\pm 3$ signal structural shifts, reporting anomalies, or regime changes not captured by a pure random-walk level.
- **Reporting Delays & Nowcasting Lag:** Because sequential filtering conditions on observations up to time $t$ ($y_{1:t}$), $x_t$ estimates real-time *observable* incidence rather than the exact date of infection, which precedes reporting by the incubation period plus diagnostic and reporting turnaround times.
- **Seasonality & Non-Linear Dynamics Caveats:** A pure local-level model assumes symmetric Gaussian errors without an explicit day-of-week effect or trend/transmission term. Strong weekend reporting cycles or rapid exponential growth/decay phases ($R_t \neq 1$) can inflate estimated $V$, bias $q = W / V$, or introduce systematic lag in one-step-ahead innovations.

## Diagnostic Figures

### Filtered Incidence Trajectory
![Kalman Filtered Incidence](kalman_filtered_incidence.png)

### Posterior Signal-to-Noise Ratio ($q = W / V$)
![Posterior Signal-to-Noise Ratio](posterior_snr.png)
