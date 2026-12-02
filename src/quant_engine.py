from typing import Dict
import numpy as np
import pandas as pd


def compute_quant_weights(
    closes_by_asset: Dict[str, pd.Series],
    asset_caps: Dict[str, tuple[float, float]],
    vol_lookback_days: int = 30,
    trend_window_days: int = 20,
) -> Dict[str, float]:
    """
    Computes 60% quantitative baseline weights using inverse realized volatility
    modulated by a bounded trend tilt, clamped to [min_weight, max_weight].
    """
    if not closes_by_asset:
        raise ValueError("closes_by_asset cannot be empty")

    raw_scores: Dict[str, float] = {}
    floor_vol = 1e-4

    for symbol, closes in closes_by_asset.items():
        s = closes.dropna().astype(float)
        returns = s.pct_change().dropna()
        window_ret = returns.tail(vol_lookback_days)
        if len(window_ret) < max(10, vol_lookback_days // 2):
            raise ValueError(f"Not enough return observations for {symbol}")

        realized_vol = float(np.std(window_ret, ddof=1))
        inv_vol = 1.0 / max(realized_vol, floor_vol)

        ma_len = min(trend_window_days, len(s))
        ma_val = float(s.tail(ma_len).mean())
        last_price = float(s.iloc[-1])
        trend_mult = 1.10 if last_price >= ma_val else 0.85

        raw_scores[symbol] = inv_vol * trend_mult

    total_score = sum(raw_scores.values())
    weights = {sym: score / total_score for sym, score in raw_scores.items()}

    for _ in range(5):
        clamped = {}
        for sym, w in weights.items():
            lo, hi = asset_caps.get(sym, (0.0, 1.0))
            clamped[sym] = max(lo, min(hi, w))
        s_sum = sum(clamped.values())
        weights = {sym: val / s_sum for sym, val in clamped.items()}

    return {sym: round(val, 4) for sym, val in weights.items()}
