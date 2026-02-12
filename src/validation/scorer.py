"""Opportunity scoring for ranking arbitrage opportunities."""

from dataclasses import dataclass
from typing import Optional

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from config.settings import settings
from src.validation.constraints import ConstraintCheck
from src.reasoning.detector import DependencyResult


@dataclass
class ScoredOpportunity:
    """A scored arbitrage opportunity."""
    dependency: DependencyResult
    constraint_check: ConstraintCheck
    liquidity_a: Optional[float]
    liquidity_b: Optional[float]
    score: float
    max_profit_estimate: float
    risk_factors: list[str]

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "market_a_id": self.dependency.market_a_id,
            "market_b_id": self.dependency.market_b_id,
            "dependency_type": self.dependency.dependency_type.value,
            "confidence": self.dependency.confidence,
            "constraint": self.dependency.constraint,
            "reasoning": self.dependency.reasoning,
            "price_a": self.constraint_check.price_a,
            "price_b": self.constraint_check.price_b,
            "violation_amount": self.constraint_check.violation_amount,
            "liquidity_a": self.liquidity_a,
            "liquidity_b": self.liquidity_b,
            "score": self.score,
            "max_profit_estimate": self.max_profit_estimate,
            "risk_factors": self.risk_factors,
        }


class OpportunityScorer:
    """
    Score and rank arbitrage opportunities.

    Combines multiple factors:
    - Violation magnitude (how broken is the constraint)
    - Confidence from LLM
    - Liquidity (can we actually trade it)
    - Risk factors (cross-platform, oracle risk, etc.)
    """

    def __init__(
        self,
        min_liquidity: Optional[float] = None,
        min_violation: Optional[float] = None,
    ):
        self.min_liquidity = min_liquidity or settings.min_liquidity
        self.min_violation = min_violation or settings.min_spread_violation

    def score_opportunity(
        self,
        dependency: DependencyResult,
        constraint_check: ConstraintCheck,
        liquidity_a: Optional[float] = None,
        liquidity_b: Optional[float] = None,
        market_a_platform: Optional[str] = None,
        market_b_platform: Optional[str] = None,
    ) -> ScoredOpportunity:
        """
        Score a single opportunity.

        Args:
            dependency: The dependency result
            constraint_check: The constraint validation result
            liquidity_a: Liquidity of market A
            liquidity_b: Liquidity of market B
            market_a_platform: Platform of market A
            market_b_platform: Platform of market B

        Returns:
            ScoredOpportunity with calculated score
        """
        risk_factors = []
        score_multipliers = []

        # Base score from violation magnitude (0-1, normalized to 0-100)
        violation_score = min(constraint_check.violation_amount * 10, 1.0) * 100

        # Confidence multiplier (0.85-1.0 confidence maps to 0.7-1.0 multiplier)
        confidence_mult = 0.7 + (dependency.confidence - 0.85) * 2
        confidence_mult = max(0.5, min(1.0, confidence_mult))
        score_multipliers.append(("confidence", confidence_mult))

        # Liquidity factor
        min_liq = min(liquidity_a or 0, liquidity_b or 0)
        if min_liq < self.min_liquidity:
            risk_factors.append(f"Low liquidity: ${min_liq:.0f}")
            liq_mult = 0.5
        elif min_liq < self.min_liquidity * 5:
            risk_factors.append(f"Moderate liquidity: ${min_liq:.0f}")
            liq_mult = 0.8
        else:
            liq_mult = 1.0
        score_multipliers.append(("liquidity", liq_mult))

        # Cross-platform risk
        if market_a_platform and market_b_platform:
            if market_a_platform != market_b_platform:
                risk_factors.append(f"Cross-platform: {market_a_platform} vs {market_b_platform}")
                cross_plat_mult = 0.7  # 30% penalty for cross-platform
            else:
                cross_plat_mult = 1.0
        else:
            cross_plat_mult = 0.9  # Small penalty if we don't know
        score_multipliers.append(("cross_platform", cross_plat_mult))

        # Calculate final score
        final_score = violation_score
        for name, mult in score_multipliers:
            final_score *= mult

        # Estimate max profit
        # Conservative estimate: min_liquidity * violation_amount
        max_profit = min_liq * constraint_check.violation_amount if min_liq > 0 else 0

        return ScoredOpportunity(
            dependency=dependency,
            constraint_check=constraint_check,
            liquidity_a=liquidity_a,
            liquidity_b=liquidity_b,
            score=final_score,
            max_profit_estimate=max_profit,
            risk_factors=risk_factors,
        )

    def rank_opportunities(
        self,
        opportunities: list[ScoredOpportunity],
        min_score: float = 10.0,
    ) -> list[ScoredOpportunity]:
        """
        Rank and filter opportunities by score.

        Args:
            opportunities: List of scored opportunities
            min_score: Minimum score to include

        Returns:
            Sorted list of opportunities above threshold
        """
        filtered = [o for o in opportunities if o.score >= min_score]
        filtered.sort(key=lambda o: o.score, reverse=True)
        return filtered

    def format_opportunity(self, opp: ScoredOpportunity) -> str:
        """
        Format an opportunity for display.

        Args:
            opp: The opportunity to format

        Returns:
            Formatted string
        """
        lines = [
            f"Score: {opp.score:.1f}",
            f"Type: {opp.dependency.dependency_type.value}",
            f"Constraint: {opp.dependency.constraint}",
            f"Violation: ${opp.constraint_check.violation_amount:.3f}",
            f"Prices: A=${opp.constraint_check.price_a:.3f}, B=${opp.constraint_check.price_b:.3f}",
            f"Max Profit Est: ${opp.max_profit_estimate:.2f}",
            f"Confidence: {opp.dependency.confidence:.2f}",
        ]

        if opp.risk_factors:
            lines.append(f"Risks: {', '.join(opp.risk_factors)}")

        lines.append(f"Reasoning: {opp.dependency.reasoning}")

        return "\n".join(lines)
