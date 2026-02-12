"""Liquidity analysis for filtering tradeable opportunities."""

from dataclasses import dataclass
from typing import Optional

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from config.settings import settings
from src.ingestion.polyrouter_client import PolyRouterClient, OrderBook, OrderBookLevel


@dataclass
class LiquidityAnalysis:
    """Analysis of market liquidity."""
    market_id: str
    platform: str
    total_bid_liquidity: float  # Total USD available to buy
    total_ask_liquidity: float  # Total USD available to sell
    best_bid: Optional[float]   # Highest bid price
    best_ask: Optional[float]   # Lowest ask price
    spread: Optional[float]     # Ask - Bid spread
    depth_at_5pct: float        # Liquidity within 5% of mid
    is_tradeable: bool          # Meets minimum liquidity threshold


@dataclass
class PairLiquidityAnalysis:
    """Liquidity analysis for a market pair."""
    market_a: LiquidityAnalysis
    market_b: LiquidityAnalysis
    combined_liquidity: float   # Min of both markets
    is_pair_tradeable: bool
    max_position_size: float    # Conservative max position


class LiquidityAnalyzer:
    """
    Analyze orderbook liquidity to filter out untradeable opportunities.

    Even if a logical dependency exists, we need sufficient liquidity
    on both sides to actually capture the arbitrage.
    """

    def __init__(
        self,
        client: Optional[PolyRouterClient] = None,
        min_liquidity: Optional[float] = None,
    ):
        self.client = client or PolyRouterClient()
        self.min_liquidity = min_liquidity or settings.min_liquidity

    def _calculate_level_liquidity(
        self,
        levels: list[OrderBookLevel],
    ) -> float:
        """Calculate total liquidity from order book levels."""
        total = 0.0
        for level in levels:
            # Liquidity = price * size
            total += level.price * level.size
        return total

    def _get_best_price(
        self,
        levels: list[OrderBookLevel],
        is_bid: bool,
    ) -> Optional[float]:
        """Get best bid or ask price."""
        if not levels:
            return None

        if is_bid:
            return max(level.price for level in levels)
        else:
            return min(level.price for level in levels)

    def _calculate_depth_at_spread(
        self,
        bids: list[OrderBookLevel],
        asks: list[OrderBookLevel],
        spread_pct: float = 0.05,
    ) -> float:
        """Calculate liquidity within X% of mid price."""
        best_bid = self._get_best_price(bids, is_bid=True)
        best_ask = self._get_best_price(asks, is_bid=False)

        if best_bid is None or best_ask is None:
            return 0.0

        mid_price = (best_bid + best_ask) / 2
        lower_bound = mid_price * (1 - spread_pct)
        upper_bound = mid_price * (1 + spread_pct)

        # Sum liquidity within bounds
        bid_liq = sum(
            l.price * l.size
            for l in bids
            if l.price >= lower_bound
        )
        ask_liq = sum(
            l.price * l.size
            for l in asks
            if l.price <= upper_bound
        )

        return bid_liq + ask_liq

    def analyze_orderbook(
        self,
        orderbook: OrderBook,
    ) -> LiquidityAnalysis:
        """
        Analyze an orderbook for liquidity metrics.

        Args:
            orderbook: The orderbook to analyze

        Returns:
            LiquidityAnalysis with metrics
        """
        bid_liquidity = self._calculate_level_liquidity(orderbook.bids)
        ask_liquidity = self._calculate_level_liquidity(orderbook.asks)

        best_bid = self._get_best_price(orderbook.bids, is_bid=True)
        best_ask = self._get_best_price(orderbook.asks, is_bid=False)

        spread = None
        if best_bid is not None and best_ask is not None:
            spread = best_ask - best_bid

        depth_at_5pct = self._calculate_depth_at_spread(
            orderbook.bids,
            orderbook.asks,
            spread_pct=0.05,
        )

        is_tradeable = min(bid_liquidity, ask_liquidity) >= self.min_liquidity

        return LiquidityAnalysis(
            market_id=orderbook.market_id,
            platform=orderbook.platform,
            total_bid_liquidity=bid_liquidity,
            total_ask_liquidity=ask_liquidity,
            best_bid=best_bid,
            best_ask=best_ask,
            spread=spread,
            depth_at_5pct=depth_at_5pct,
            is_tradeable=is_tradeable,
        )

    async def analyze_market(
        self,
        market_id: str,
    ) -> Optional[LiquidityAnalysis]:
        """
        Fetch and analyze liquidity for a single market.

        Args:
            market_id: The market ID

        Returns:
            LiquidityAnalysis or None if orderbook unavailable
        """
        orderbook = await self.client.get_orderbook(market_id)

        if orderbook is None:
            return None

        return self.analyze_orderbook(orderbook)

    async def analyze_pair(
        self,
        market_a_id: str,
        market_b_id: str,
    ) -> Optional[PairLiquidityAnalysis]:
        """
        Analyze liquidity for a market pair.

        Args:
            market_a_id: First market ID
            market_b_id: Second market ID

        Returns:
            PairLiquidityAnalysis or None if either orderbook unavailable
        """
        analysis_a = await self.analyze_market(market_a_id)
        analysis_b = await self.analyze_market(market_b_id)

        if analysis_a is None or analysis_b is None:
            return None

        # Combined liquidity is limited by the smaller market
        min_a = min(analysis_a.total_bid_liquidity, analysis_a.total_ask_liquidity)
        min_b = min(analysis_b.total_bid_liquidity, analysis_b.total_ask_liquidity)
        combined = min(min_a, min_b)

        is_pair_tradeable = analysis_a.is_tradeable and analysis_b.is_tradeable

        # Conservative max position is 25% of available liquidity
        max_position = combined * 0.25

        return PairLiquidityAnalysis(
            market_a=analysis_a,
            market_b=analysis_b,
            combined_liquidity=combined,
            is_pair_tradeable=is_pair_tradeable,
            max_position_size=max_position,
        )

    def estimate_slippage(
        self,
        orderbook: OrderBook,
        position_size: float,
        is_buy: bool,
    ) -> float:
        """
        Estimate slippage for a given position size.

        Args:
            orderbook: The orderbook
            position_size: Size of position in USD
            is_buy: Whether we're buying or selling

        Returns:
            Estimated slippage as a fraction (0.01 = 1%)
        """
        levels = orderbook.asks if is_buy else orderbook.bids

        if not levels:
            return 1.0  # 100% slippage = no liquidity

        # Sort levels by price
        if is_buy:
            levels = sorted(levels, key=lambda l: l.price)  # Ascending for asks
        else:
            levels = sorted(levels, key=lambda l: l.price, reverse=True)  # Descending for bids

        best_price = levels[0].price
        remaining = position_size
        total_cost = 0.0
        total_filled = 0.0

        for level in levels:
            level_liquidity = level.price * level.size

            if remaining <= level_liquidity:
                # Can fill entirely at this level
                total_cost += remaining
                total_filled += remaining / level.price
                remaining = 0
                break
            else:
                # Fill what we can at this level
                total_cost += level_liquidity
                total_filled += level.size
                remaining -= level_liquidity

        if remaining > 0:
            # Couldn't fill entirely
            return 1.0

        # Average price vs best price
        avg_price = total_cost / total_filled if total_filled > 0 else best_price
        slippage = abs(avg_price - best_price) / best_price

        return slippage

    def format_analysis(self, analysis: LiquidityAnalysis) -> str:
        """Format liquidity analysis for display."""
        lines = [
            f"Market: {analysis.market_id} ({analysis.platform})",
            f"Bid Liquidity: ${analysis.total_bid_liquidity:,.2f}",
            f"Ask Liquidity: ${analysis.total_ask_liquidity:,.2f}",
        ]

        if analysis.best_bid and analysis.best_ask:
            lines.append(f"Best Bid: ${analysis.best_bid:.4f}")
            lines.append(f"Best Ask: ${analysis.best_ask:.4f}")
            lines.append(f"Spread: ${analysis.spread:.4f}" if analysis.spread else "")

        lines.append(f"5% Depth: ${analysis.depth_at_5pct:,.2f}")
        lines.append(f"Tradeable: {'Yes' if analysis.is_tradeable else 'No'}")

        return "\n".join(lines)
