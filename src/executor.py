from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Dict

import pandas as pd

logger = logging.getLogger("hybrid-trade-agent.executor")

STATE_PATH = Path("/app/data/portfolio_state.json")
TRADES_LOG_PATH = Path("/app/data/paper_trades.jsonl")


def _load_or_init_state(initial_cash: float = 10000.0) -> dict:
    if STATE_PATH.exists():
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "cash": initial_cash,
        "positions": {},
        "last_rebalance_utc": None,
        "equity_history": [],
    }


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = STATE_PATH.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    tmp_path.replace(STATE_PATH)


def execute_paper_rebalance(
    target_weights: Dict[str, float],
    closes_by_asset: Dict[str, pd.Series],
    drift_threshold: float = 0.04,
    fee_bps: float = 10.0,
    initial_cash: float = 10000.0,
) -> dict:
    """
    Rebalances a self-contained paper portfolio at latest daily close prices
    when max weight drift exceeds drift_threshold.
    """
    state = _load_or_init_state(initial_cash=initial_cash)
    prices = {sym: float(s.dropna().iloc[-1]) for sym, s in closes_by_asset.items()}

    positions: Dict[str, float] = {k: float(v) for k, v in state.get("positions", {}).items()}
    cash = float(state.get("cash", initial_cash))

    position_values = {sym: positions.get(sym, 0.0) * prices[sym] for sym in target_weights}
    total_equity = cash + sum(position_values.values())
    if total_equity <= 0:
        raise RuntimeError("Paper portfolio equity is non-positive")

    current_weights = {sym: position_values[sym] / total_equity for sym in target_weights}
    max_drift = max(abs(target_weights[s] - current_weights[s]) for s in target_weights)

    now_iso = datetime.now(timezone.utc).isoformat()
    trades_executed = []

    if max_drift >= drift_threshold or not positions:
        fee_rate = fee_bps / 10000.0
        # Sell overweight positions first, then buy underweight positions
        deltas = {
            sym: (target_weights[sym] * total_equity) - position_values[sym]
            for sym in target_weights
        }

        for sym, delta_usd in sorted(deltas.items(), key=lambda x: x[1]):
            if abs(delta_usd) < 25.0:
                continue
            px = prices[sym]
            if delta_usd < 0:
                sell_usd = min(abs(delta_usd), position_values[sym])
                qty = sell_usd / px
                fee = sell_usd * fee_rate
                positions[sym] = max(0.0, positions.get(sym, 0.0) - qty)
                cash += sell_usd - fee
                trades_executed.append(
                    {"ts": now_iso, "symbol": sym, "side": "SELL", "qty": round(qty, 6), "price": px, "fee": round(fee, 4)}
                )
            else:
                buy_usd = min(delta_usd, cash / (1.0 + fee_rate))
                if buy_usd < 25.0:
                    continue
                qty = buy_usd / px
                fee = buy_usd * fee_rate
                positions[sym] = positions.get(sym, 0.0) + qty
                cash -= buy_usd + fee
                trades_executed.append(
                    {"ts": now_iso, "symbol": sym, "side": "BUY", "qty": round(qty, 6), "price": px, "fee": round(fee, 4)}
                )

        state["last_rebalance_utc"] = now_iso
        if trades_executed:
            with open(TRADES_LOG_PATH, "a", encoding="utf-8") as tf:
                for t in trades_executed:
                    tf.write(json.dumps(t) + "\n")
            logger.info("Executed %d paper rebalance orders (max_drift=%.2f%%)", len(trades_executed), max_drift * 100)
    else:
        logger.info("Skipping rebalance: max drift %.2f%% < threshold %.2f%%", max_drift * 100, drift_threshold * 100)

    new_equity = cash + sum(positions.get(sym, 0.0) * prices[sym] for sym in target_weights)
    state["cash"] = round(cash, 4)
    state["positions"] = {k: round(v, 8) for k, v in positions.items()}
    state["equity_history"].append({"ts": now_iso, "equity": round(new_equity, 2)})
    state["equity_history"] = state["equity_history"][-500:]
    _save_state(state)

    logger.info("Paper portfolio equity: $%.2f (cash=$%.2f)", new_equity, cash)
    return state
