# State-Space Modeling & Bayesian Inference for Epidemiological Surveillance
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-013243?logo=numpy)
![Numba](https://img.shields.io/badge/Numba-JIT_Accelerated-00A3E0)
![License](https://img.shields.io/badge/License-MIT-green.svg)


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

## How to Run

```bash
pip install -r requirements.txt
python kalman_epi_surveillance.py
```

The script fetches open surveillance time series from Our World in Data (with an offline synthetic fallback), prints parameter estimates and 95% credible intervals, and generates two diagnostic figures (`kalman_filtered_incidence.png` and `posterior_snr.png`).

## Epidemiological & Biological Interpretation

In infectious disease and surveillance, raw case reports rarely reflect true pathogen transmission in real time:

- **Administrative Noise vs. True Transmission ($V$ vs. $W$):** Weekend reporting lags, batch testing, and healthcare bottlenecks introduce high observation variance ($V$). Meanwhile, actual host-to-host transmission evolves smoothly unless driven by biological or behavioral shifts ($W$).
- **Signal-to-Noise Ratio ($q = W / V$) & Filter Responsiveness:** When $q$ is small, the Kalman gain ($K_t$) remains low, preventing single-day reporting artifacts from triggering false outbreak alarms. Conversely, a higher $q$ allows the filter to track rapid genuine surges in transmission.
- **Early Anomaly Detection via Innovations ($e_t$):** Standardized prediction errors ($e_t / \sqrt{Q_t}$) quantify how unexpected each new observation is relative to prior epidemic momentum, providing a statistical basis for early-warning surveillance.
