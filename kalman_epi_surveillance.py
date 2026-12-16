"""
State-Space Modeling & Bayesian Inference for Epidemiological Surveillance
--------------------------------------------------------------------------
Applies a Local-Level Kalman Filter and a Numba-accelerated Random-Walk
Metropolis-Hastings sampler to noisy daily disease incidence reports.

Observation equation:  y_t = x_t + v_t,    v_t ~ N(0, V)   [reporting noise]
State equation:        x_t = x_{t-1} + w_t, w_t ~ N(0, W)   [true latent trend]
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from numba import njit

def load_surveillance_series(country="Argentina", start="2021-11-01", end="2022-04-30"):
    url = (
        "https://githubusercontent.com"
        "public/data/cases_deaths/new_cases.csv"
    )
    try:
        df = pd.read_csv(url, usecols=["date", country])
        df["date"] = pd.to_datetime(df["date"])
        mask = (df["date"] >= start) & (df["date"] <= end)
        sub = df.loc[mask].dropna().copy()
        y = np.log1p(sub[country].clip(lower=0).to_numpy(dtype=float))
        dates = sub["date"].to_numpy()
        source_label = f"OWID Daily Reported Cases ({country}, {start} to {end})"
        return dates, y, source_label
    except Exception:
        rng = np.random.default_rng(42)
        T = 180
        true_x = np.cumsum(rng.normal(0.0, 0.12, size=T)) + 7.5
        weekend_effect = np.array([-0.45 if t % 7 in (5, 6) else 0.12 for t in range(T)])
        y = true_x + weekend_effect + rng.normal(0.0, 0.25, size=T)
        dates = pd.date_range("2022-01-01", periods=T, freq="D").to_numpy()
        return dates, y, "Synthetic Surveillance Series (with reporting noise)"

def kalman_filter_local_level(y, V, W, m0=None, C0=1e6):
    y = np.asarray(y, dtype=float)
    T = len(y)
    if m0 is None:
        m0 = float(y[0])

    a = np.zeros(T)
    R = np.zeros(T)
    e = np.zeros(T)
    Q = np.zeros(T)
    K = np.zeros(T)
    m = np.zeros(T)
    C = np.zeros(T)
    loglik = 0.0

    a[0] = m0
    R[0] = C0 + W
    Q[0] = R[0] + V
    e[0] = y[0] - a[0]
    K[0] = R[0] / Q[0]
    m[0] = a[0] + K[0] * e[0]
    C[0] = R[0] - K[0] * R[0]
    loglik += -0.5 * (np.log(2.0 * np.pi * Q[0]) + (e[0] ** 2) / Q[0])

    for t in range(1, T):
        a[t] = m[t - 1]
        R[t] = C[t - 1] + W
        Q[t] = R[t] + V
        e[t] = y[t] - a[t]
        K[t] = R[t] / Q[t]
        m[t] = a[t] + K[t] * e[t]
        C[t] = R[t] - K[t] * R[t]
        loglik += -0.5 * (np.log(2.0 * np.pi * Q[t]) + (e[t] ** 2) / Q[t])

    return {
        "m": m, "C": C, "K": K, "e": e, "Q": Q,
        "loglik": float(loglik),
        "rmse": float(np.sqrt(np.mean(e[1:] ** 2))),
    }

def fit_mle_variances(y):
    def neg_ll(log_params):
        V, W = np.exp(log_params)
        return -kalman_filter_local_level(y, V, W)["loglik"]

    res = minimize(neg_ll, x0=np.log([0.2, 0.05]), method="Nelder-Mead")
    V_hat, W_hat = np.exp(res.x)
    return float(V_hat), float(W_hat)

@njit
def _kf_loglik_nb(y, V, W):
    if V <= 1e-6 or W <= 1e-6 or V > 50.0 or W > 50.0:
        return -1e38
    T = len(y)
    m = y[0]
    C = 1e4
    ll = 0.0
    two_pi = 6.283185307179586
    for t in range(T):
        R = C + W
        Q = R + V
        e = y[t] - m
        K = R / Q
        m = m + K * e
        C = R - K * R
        if t > 0:
            ll -= 0.5 * (np.log(two_pi * Q) + (e * e) / Q)
    return ll

@njit
def _log_prior_nb(V, W):
    if V <= 1e-6 or W <= 1e-6:
        return -1e38
    return -0.5 * ((V / 2.0) ** 2 + (W / 2.0) ** 2)

@njit
def run_mh_chain_nb(y, init, n_iter, prop_sd, seed):
    np.random.seed(seed)
    chain = np.zeros((n_iter, 2))
    chain[0, 0] = init[0]
    chain[0, 1] = init[1]
    cur_lp = _kf_loglik_nb(y, init[0], init[1]) + _log_prior_nb(init[0], init[1])

    for i in range(1, n_iter):
        p_V = chain[i - 1, 0] + np.random.normal() * prop_sd[0]
        p_W = chain[i - 1, 1] + np.random.normal() * prop_sd[1]
        prop_lp = _kf_loglik_nb(y, p_V, p_W) + _log_prior_nb(p_V, p_W)
        if np.log(np.random.uniform()) < prop_lp - cur_lp:
            chain[i, 0] = p_V
            chain[i, 1] = p_W
            cur_lp = prop_lp
        else:
            chain[i, 0] = chain[i - 1, 0]
            chain[i, 1] = chain[i - 1, 1]
    return chain

if __name__ == "__main__":
    dates, y, source_label = load_surveillance_series()
    V_mle, W_mle = fit_mle_variances(y)
    kf_res = kalman_filter_local_level(y, V_mle, W_mle)

    init1 = np.array([V_mle, W_mle])
    init2 = np.array([V_mle * 1.25, W_mle * 0.8])
    prop_sd = np.array([V_mle * 0.12, W_mle * 0.12])

    c1 = run_mh_chain_nb(y, init1, 2500, prop_sd, seed=101)[500:]
    c2 = run_mh_chain_nb(y, init2, 2500, prop_sd, seed=202)[500:]
    posterior = np.vstack([c1, c2])
    snr_draws = posterior[:, 1] / posterior[:, 0]

    print(f"Dataset          : {source_label} (T={len(y)})")
    print(f"MLE Variances    : V = {V_mle:.4f} (measurement), W = {W_mle:.4f} (state)")
    print(f"Steady-state K   : {kf_res['K'][-1]:.4f}")
    print(f"Posterior SNR    : mean = {snr_draws.mean():.4f}, "
          f"95% CI = [{np.percentile(snr_draws, 2.5):.4f}, {np.percentile(snr_draws, 97.5):.4f}]")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(dates, y, color="#8c969e", alpha=0.65, linewidth=1.1, label="Observed log-cases (noisy reports)")
    ax.plot(dates, kf_res["m"], color="#1b4965", linewidth=2.0, label="Kalman filtered latent state ($m_t$)")
    std_band = np.sqrt(kf_res["C"])
    ax.fill_between(
        dates,
        kf_res["m"] - 1.96 * std_band,
        kf_res["m"] + 1.96 * std_band,
        color="#62b6cb",
        alpha=0.25,
        label="95% filtered state interval",
    )
    ax.set_title("Separating Reporting Noise from True Epidemiological Trend (Local-Level Kalman Filter)")
    ax.set_ylabel("Log Daily Cases: $\\log(1 + \\text{cases})$")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig("kalman_filtered_incidence.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(snr_draws, bins=40, density=True, color="#2a9d8f", alpha=0.8, edgecolor="white")
    ax.axvline(W_mle / V_mle, color="#e76f51", linestyle="--", linewidth=1.8, label=f"MLE ratio ({W_mle/V_mle:.3f})")
    ax.set_title("Posterior Distribution of Signal-to-Noise Ratio ($q = W / V$)")
    ax.set_xlabel("Signal-to-Noise Ratio ($W / V$)")
    ax.set_ylabel("Posterior Density")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig("posterior_snr.png", dpi=160)
    plt.close()
