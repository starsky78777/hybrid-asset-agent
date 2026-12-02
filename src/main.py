import logging
import os
import time
from pathlib import Path
import yaml

from src.executor import execute_paper_rebalance
from src.feeds import MarketDataError, fetch_daily_closes
from src.llm_agent import generate_llm_tilt
from src.quant_engine import compute_quant_weights
from src.risk_gate import blend_and_clamp_weights

LOG_PATH = Path("/app/data/agent.log")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_PATH)],
)
logger = logging.getLogger("hybrid-trade-agent")


def load_config(path: str = "/app/config/universe.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_cycle(cfg: dict) -> dict[str, float]:
    assets = cfg["assets"]
    caps = {k: (v["min_weight"], v["max_weight"]) for k, v in assets.items()}
    vol_lookback = int(cfg.get("vol_lookback_days", 30))

    closes = fetch_daily_closes(assets, lookback_days=vol_lookback)
    quant_weights = compute_quant_weights(
        closes_by_asset=closes,
        asset_caps=caps,
        vol_lookback_days=vol_lookback,
    )
    logger.info("Computed 60%% quant weights: %s", quant_weights)

    llm_proposal = generate_llm_tilt(
        closes_by_asset=closes,
        quant_weights=quant_weights,
        asset_caps=caps,
    )

    final_weights = blend_and_clamp_weights(
        quant_weights=quant_weights,
        llm_proposal=llm_proposal,
        asset_caps=caps,
        quant_ratio=float(cfg.get("quant_ratio", 0.60)),
    )
    logger.info("Computed final blended weights: %s", final_weights)

    execute_paper_rebalance(
        target_weights=final_weights,
        closes_by_asset=closes,
        drift_threshold=float(cfg.get("drift_threshold", 0.04)),
    )
    return final_weights


def main() -> None:
    mode = os.getenv("TRADING_MODE", "paper")
    interval = int(os.getenv("REBALANCE_INTERVAL_SECONDS", "3600"))
    if mode != "paper":
        raise RuntimeError(f"Refusing to start: TRADING_MODE={mode!r}; only 'paper' is enabled.")

    cfg = load_config()
    logger.info("Starting hybrid-trade-agent in PAPER mode (interval=%ss)", interval)

    while True:
        try:
            run_cycle(cfg)
        except MarketDataError as exc:
            logger.warning("Skipping cycle due to market feed error: %s", exc)
        except Exception:
            logger.exception("Error during cycle; sleeping before retry")
        time.sleep(interval)


if __name__ == "__main__":
    main()
