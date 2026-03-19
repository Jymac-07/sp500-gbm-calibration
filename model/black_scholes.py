import numpy as np
from scipy import stats


def calibrate(log_returns: np.ndarray) -> dict:
    """
    Calibrate GBM parameters from daily log returns via MLE.
    Returns annualised mu (drift) and sigma (volatility).
    """
    dt = 1 / 252  # one trading day

    sigma = np.std(log_returns, ddof=1) / np.sqrt(dt)          # annualised vol
    mu = (np.mean(log_returns) / dt) + 0.5 * sigma ** 2        # annualised drift

    return {
        "mu": mu,
        "sigma": sigma,
        "daily_mean": float(np.mean(log_returns)),
        "daily_std": float(np.std(log_returns, ddof=1)),
        "n_obs": len(log_returns),
        "sharpe": mu / sigma,   # rf = 0 for simplicity
    }


def simulate_paths(
    S0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    n_paths: int = 500,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate GBM price paths using Euler-Maruyama discretisation.

    Returns array of shape (n_paths, n_steps + 1).
    Column 0 = S0, column k = simulated price after k trading days.
    """
    np.random.seed(seed)
    dt = 1 / 252

    Z = np.random.standard_normal((n_paths, n_steps))
    log_increments = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z

    log_paths = np.empty((n_paths, n_steps + 1))
    log_paths[:, 0] = np.log(S0)
    log_paths[:, 1:] = np.log(S0) + np.cumsum(log_increments, axis=1)
    np.clip(log_paths, -700, 700, out=log_paths)   # prevent float64 overflow

    return np.exp(log_paths)


def bs_option_price(
    S: float, K: float, r: float, T: float, sigma: float, option_type: str = "call"
) -> float:
    """Black-Scholes closed-form option price."""
    if T <= 0:
        return max(0.0, S - K) if option_type == "call" else max(0.0, K - S)

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)
    return K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)
