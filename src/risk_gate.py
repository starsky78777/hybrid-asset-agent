from pydantic import BaseModel, Field, field_validator
from typing import Dict


class LLMTiltProposal(BaseModel):
    """Strict schema enforced on the 40% LLM agent output."""
    regime_summary: str = Field(..., max_length=500)
    target_weights: Dict[str, float]

    @field_validator("target_weights")
    @classmethod
    def check_bounds(cls, weights: Dict[str, float]) -> Dict[str, float]:
        for asset, w in weights.items():
            if not (0.0 <= w <= 1.0):
                raise ValueError(f"Invalid weight {w} for {asset}; must be in [0, 1].")
        total = sum(weights.values())
        if not (0.98 <= total <= 1.02):
            raise ValueError(f"LLM weights must sum to ~1.0, got {total:.3f}")
        return {k: v / total for k, v in weights.items()}


def blend_and_clamp_weights(
    quant_weights: Dict[str, float],
    llm_proposal: LLMTiltProposal,
    asset_caps: Dict[str, tuple[float, float]],
    quant_ratio: float = 0.60,
) -> Dict[str, float]:
    """Combines quant weights + LLM weights and enforces hard min/max caps."""
    llm_ratio = 1.0 - quant_ratio
    blended = {}
    for asset, q_w in quant_weights.items():
        l_w = llm_proposal.target_weights.get(asset, q_w)
        raw_w = (quant_ratio * q_w) + (llm_ratio * l_w)
        min_w, max_w = asset_caps.get(asset, (0.0, 0.50))
        blended[asset] = max(min_w, min(max_w, raw_w))

    total = sum(blended.values())
    return {k: round(v / total, 4) for k, v in blended.items()}
