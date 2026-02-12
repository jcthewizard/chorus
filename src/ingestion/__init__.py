"""Data ingestion module for fetching market data from prediction market platforms."""

from .polyrouter_client import PolyRouterClient
from .market_cache import MarketCache

__all__ = ["PolyRouterClient", "MarketCache"]
