# State-Space Modeling & Bayesian Inference for Epidemiological Surveillance

Public health surveillance data—such as daily infectious disease case counts—are inherently noisy due to reporting delays, weekend dips, and testing bottlenecks. Treating raw daily reports at face value can obscure real transmission dynamics or trigger false alarms.

This repository implements a **Local-Level State-Space Model (Kalman Filter)** combined with a **Numba-accelerated Metropolis-Hastings MCMC sampler** to separate administrative reporting noise ($V$) from the underlying latent epidemic trajectory ($W$).

## Model Formulation

$$
\begin{aligned}
y_t &= x_t + v_t, \quad v_t \sim \mathcal{N}(0, V) \quad \text{(Observation / reporting noise)} \\
x_t &= x_{t-1} + w_t, \quad w_t ~ \mathcal{N}(0, W) \quad \text{(Latent epidemiological state)}
\end{aligned}
$$

- **Maximum Likelihood Estimation (MLE):** Estimates measurement and state noise variances $(V, W)$ via prediction-error decomposition.
- **Bayesian Uncertainty Quantification:** Runs two parallel random-walk Metropolis-Hastings chains compiled with `@njit` (Numba) to obtain full posterior distributions over $(V, W)$ and the signal-to-noise ratio $q = W/V$.

## How to Run

```bash
pip install -r requirements.txt
python kalman_epi_surveillance.py
```

The script fetches open surveillance time series from Our World in Data (with an offline synthetic fallback), prints parameter estimates and 95% credible intervals, and generates two diagnostic figures (`kalman_filtered_incidence.png` and `posterior_snr.png`).
