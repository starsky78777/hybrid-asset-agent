import json
import logging
import os
import re
from typing import Dict

import httpx
import pandas as pd

from src.risk_gate import LLMTiltProposal

logger = logging.getLogger("hybrid-trade-agent.llm")

_FORBIDDEN_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"gsk_[0-9A-Za-z\-_]{16,}"),
    re.compile(r"\$\s*\d"),
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    re.compile(r"/app/|/home/|/etc/"),
]


def _build_anonymized_market_snapshot(closes_by_asset: Dict[str, pd.Series]) -> str:
    """Builds relative-only return and volatility metrics (no raw prices, equity, or positions)."""
    lines = []
    for sym, s in closes_by_asset.items():
        clean = s.dropna().astype(float)
        if len(clean) < 2:
            continue
        last_px = float(clean.iloc[-1])
        ret_7d = (last_px / float(clean.iloc[-min(8, len(clean))]) - 1.0) * 100.0
        ret_30d = (last_px / float(clean.iloc[-min(31, len(clean))]) - 1.0) * 100.0
        vol_30d = float(clean.pct_change().dropna().tail(30).std(ddof=1)) * (252 ** 0.5) * 100.0
        lines.append(
            f"- {sym}: 7d_ret={ret_7d:+.2f}%, 30d_ret={ret_30d:+.2f}%, ann_vol={vol_30d:.1f}%"
        )
    return "\n".join(lines)


def _assert_payload_clean(payload_json: str, secret_key: str) -> None:
    """Blocks outbound requests if sensitive tokens, paths, IPs, or dollar figures appear."""
    if secret_key and secret_key in payload_json:
        raise RuntimeError("Privacy guard blocked outbound payload containing API key")
    for pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(payload_json):
            raise RuntimeError(f"Privacy guard blocked sensitive pattern: {pattern.pattern}")


def generate_llm_tilt(
    closes_by_asset: Dict[str, pd.Series],
    quant_weights: Dict[str, float],
    asset_caps: Dict[str, tuple[float, float]],
) -> LLMTiltProposal:
    """
    Calls Google AI Studio (OpenAI-compatible endpoint) using gemini-3.5-flash-lite
    with anonymized relative metrics to propose the 40% macro/regime sleeve.
    """
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv(
        "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"
    ).rstrip("/")
    model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip()

    if not api_key or api_key.startswith("your_"):
        logger.info("LLM_API_KEY not configured; using neutral quant baseline for 40%% sleeve")
        return LLMTiltProposal(
            regime_summary="Neutral fallback (no LLM_API_KEY set).",
            target_weights=quant_weights,
        )

    snapshot = _build_anonymized_market_snapshot(closes_by_asset)
    caps_desc = ", ".join(f"{k}: [{lo:.2f}, {hi:.2f}]" for k, (lo, hi) in asset_caps.items())

    system_prompt = (
        "You are a disciplined multi-asset portfolio strategist. "
        "Return ONLY valid JSON with keys 'regime_summary' (string <= 300 chars) "
        "and 'target_weights' (object mapping every asset ticker to a float summing to 1.0)."
    )
    user_prompt = (
        f"Relative market telemetry (no account or balance data):\n{snapshot}\n\n"
        f"Current 60% quant baseline weights: {json.dumps(quant_weights)}\n"
        f"Hard asset bounds: {caps_desc}\n\n"
        "Propose target_weights for the 40% discretionary macro/regime sleeve."
    )

    request_body = {
        "model": model,
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    try:
        serialized = json.dumps(request_body)
        _assert_payload_clean(serialized, api_key)

        with httpx.Client(timeout=25.0) as client:
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                content=serialized,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            proposal = LLMTiltProposal(**parsed)
            logger.info("LLM regime summary: %s", proposal.regime_summary)
            return proposal
    except Exception as exc:
        logger.warning("LLM tilt failed (%s); falling back to quant weights", type(exc).__name__)
        return LLMTiltProposal(
            regime_summary=f"Fallback after LLM error: {type(exc).__name__}",
            target_weights=quant_weights,
        )
