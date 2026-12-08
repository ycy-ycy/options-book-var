"""Backtest of one-day VaR99 for a fixed book: rolling ex-ante (F)HS forecasts vs hypothetical P&L."""
import math
from datetime import date

import numpy as np
import pandas as pd

from scipy.special import xlogy
from scipy.stats import chi2, binom

from positions import Position, Option
from hs_data import load_closes, LAMBDA, BURN_IN
from price_fetcher import PROXY_TICKERS, proxy_moves

VOL_COLS = PROXY_TICKERS + ["VXN9D", "VXN3M"]


def _book_pnl(book: list[Position], closes: pd.DataFrame, moves: pd.DataFrame, prev_day: pd.Timestamp, rate: float) -> np.ndarray:
    """Book P&L for each row of `moves`, marked from the closes of prev_day."""
    total = np.zeros(len(moves))
    for p in book:
        r = moves[p.ticker].to_numpy()
        v = moves[p.proxy.value].to_numpy() if isinstance(p, Option) else np.zeros_like(r)
        spot = closes.at[prev_day, p.ticker]
        total += p.dollar_pnl(spot, r, prev_day.date(), rate, v)
    return total

def backtest_table(book: list[Position], today: date, backtest_window: int=250, rate: float=0, window: int=500, filtered: bool=True) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per backtest day (last = today):
    realized hypothetical P&L and the ex-ante VaR99 / ES97.5 made the day before;
    sims[t] = day t's scenario P&Ls, sorted ascending (backtest_window x window)."""
    n_moves = window + backtest_window + (BURN_IN if filtered else 0)
    closes = load_closes(book, today, f"{math.ceil((n_moves + 1) / 252) + 1}y")   # one close more than moves

    R = pd.DataFrame(np.log(closes)).diff().iloc[1:]
    V, _ = proxy_moves(R)                                     # betas fit on the full fetch (slight look-ahead)
    moves = pd.concat([R, V[["VXN9D", "VXN3M"]]], axis=1)
    if moves.index.has_duplicates or not moves.index.is_monotonic_increasing:
        raise ValueError("dates are not strictly increasing")
    if len(moves) < n_moves:
        raise ValueError(f"only {len(moves)} days of moves, need {n_moves}")

    first = len(moves) - backtest_window                      # row of the first backtest day
    stocks = [c for c in moves.columns if c not in VOL_COLS]
    if filtered:
        burn = moves[stocks].iloc[:first - window].notna().sum()   # valid days before the earliest window
        if (burn < BURN_IN).any():
            raise ValueError(f"EWMA needs {BURN_IN} days before the first window: {burn[burn < BURN_IN].to_dict()}")
        var = (moves[stocks] ** 2).ewm(alpha=1-LAMBDA, adjust=False).mean()
        sigma = np.sqrt(var.shift(1))                         # row t: vol forecast for day t, made on day t-1
        z = moves[stocks] / sigma                             # standardized moves, once for the whole history

    k99 = math.floor(0.01 * window)                           # same order statistics as HS()
    p975 = 0.025 * window
    k975 = math.floor(p975)
    rows, sims = [], []
    for i in range(first, len(moves)):
        day, prev_day = moves.index[i], moves.index[i - 1]
        scen = moves.iloc[i - window:i].copy()                # the window ends the day before `day`
        if filtered:
            scen[stocks] = z.iloc[i - window:i] * sigma.iloc[i]
        if scen.isna().any().any() or moves.iloc[i].isna().any():
            raise ValueError(f"missing moves in the window or on {day.date()}")

        sim = np.sort(_book_pnl(book, closes, scen, prev_day, rate))
        sims.append(sim)
        var99 = -sim[k99]
        es975 = -(sim[:k975].sum() + (p975 - k975) * sim[k975]) / p975
        pnl = _book_pnl(book, closes, moves.iloc[i:i + 1], prev_day, rate)[0]
        rows.append((pnl, var99, es975))
    bt = pd.DataFrame(rows, index=moves.index[first:].rename("date"), columns=["PNL", "VaR", "ES"])

    return bt, np.vstack(sims)

def POF_LR(backtest: pd.DataFrame, alpha: float=0.99) -> tuple[float, float]:
    """Kupiec POF: LR = -2 ln[L(1 - alpha) / L(x / N)] ~ chi2(1) under H0 (exception rate = 1 - alpha).
    alpha must be the level of the VaR column (VaR99 -> 0.99)."""
    N = len(backtest)
    x = int((backtest["PNL"] < -backtest["VaR"]).sum())
    p = 1 - alpha

    k = np.arange(N + 1)
    p_hat = k / N

    log_l0 = xlogy(N - k, 1 - p) + xlogy(k, p)                # xlogy(0, 0) = 0, so x = 0 is fine
    log_l1 = xlogy(N - k, 1 - p_hat) + xlogy(k, p_hat)
    lr = -2 * (log_l0 - log_l1)

    p_value = binom.pmf(k, N, p)[lr >= lr[x] - 1e-9].sum()   # P(LR(X) >= LR(x)), 1e-9 for rounding
    # if chi2 approximation: p_value = chi2.sf(lr[x], df=1)
    return float(lr[x]), float(p_value)


if __name__ == "__main__":
    from positions_loader import load_positions

    book, today, rate = load_positions("./positions.example.json")
    bt, sims = backtest_table(book, today, rate=rate)
    exceptions = bt[bt["PNL"] < -bt["VaR"]]
    lr, p = POF_LR(bt)
    print(f"{len(exceptions)} exceptions in {len(bt)} days")
    print(exceptions)
    print(f"LR = {lr: .3f}, p = {p*100:.1f}%")