"""PolyRouter API client with rate limiting and error handling."""

import asyncio
import time
from typing import Optional, Any
from dataclasses import dataclass, field
from datetime import datetime

import httpx
from pydantic import BaseModel

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from config.settings import settings


class MarketPrice(BaseModel):
    """Price data for a market outcome."""
    price: float
    outcome: str = "yes"


class Market(BaseModel):
    """Unified market representation across platforms."""
    id: str
    platform: str
    title: str
    description: Optional[str] = None
    status: str = "open"
    volume_24h: Optional[float] = None
    total_volume: Optional[float] = None
    liquidity: Optional[float] = None
    current_prices: dict[str, Any] = {}
    outcomes: list[str] = []
    created_at: Optional[datetime] = None
    end_date: Optional[datetime] = None
    url: Optional[str] = None
    raw_data: dict[str, Any] = {}

    model_config = {"extra": "allow"}


class OrderBookLevel(BaseModel):
    """Single level in an order book."""
    price: float
    size: float


class OrderBook(BaseModel):
    """Order book for a market."""
    market_id: str
    platform: str
    bids: list[OrderBookLevel] = []
    asks: list[OrderBookLevel] = []
    timestamp: datetime = None

    def __init__(self, **data):
        if data.get("timestamp") is None:
            data["timestamp"] = datetime.utcnow()
        super().__init__(**data)


@dataclass
class RateLimiter:
    """Simple rate limiter for API requests."""
    requests_per_minute: int = 100
    _request_times: list[float] = field(default_factory=list)

    def __post_init__(self):
        self._request_times = []

    async def acquire(self) -> None:
        """Wait if necessary to stay within rate limits."""
        now = time.time()
        # Remove requests older than 1 minute
        self._request_times = [t for t in self._request_times if now - t < 60]

        if len(self._request_times) >= self.requests_per_minute:
            # Wait until the oldest request is more than 1 minute old
            sleep_time = 60 - (now - self._request_times[0]) + 0.1
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)

        self._request_times.append(time.time())


class PolyRouterClient:
    """
    Client for the PolyRouter unified prediction market API.

    Supports fetching markets, orderbooks, and trades from:
    - Polymarket
    - Kalshi
    - Manifold
    - Limitless
    - And more
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        rate_limit: Optional[int] = None,
    ):
        self.api_key = api_key or settings.polyrouter_api_key
        self.base_url = base_url or settings.polyrouter_base_url
        self.rate_limiter = RateLimiter(
            requests_per_minute=rate_limit or settings.polyrouter_rate_limit
        )
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None or self._client.is_closed:
            headers = {}
            if self.api_key:
                headers["X-API-Key"] = self.api_key
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers=headers,
                timeout=30.0,
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[dict] = None,
    ) -> dict[str, Any]:
        """Make a rate-limited API request."""
        await self.rate_limiter.acquire()
        client = await self._get_client()

        response = await client.request(method, endpoint, params=params)
        response.raise_for_status()
        return response.json()

    async def list_markets(
        self,
        platform: Optional[str] = None,
        status: str = "open",
        limit: int = 100,
        offset: int = 0,
    ) -> list[Market]:
        """
        Fetch markets from PolyRouter.

        Args:
            platform: Filter by platform (polymarket, kalshi, manifold, etc.)
            status: Filter by status (open, closed, resolved)
            limit: Maximum number of markets to return
            offset: Pagination offset

        Returns:
            List of Market objects
        """
        params = {
            "status": status,
            "limit": limit,
            "offset": offset,
        }
        if platform:
            params["platform"] = platform

        data = await self._request("GET", "/markets", params=params)

        markets = []
        for m in data.get("markets", []):
            try:
                # Parse current prices
                current_prices = m.get("current_prices", {})
                if isinstance(current_prices, dict):
                    # Handle nested price structure
                    prices = {}
                    for outcome, price_data in current_prices.items():
                        if isinstance(price_data, dict):
                            prices[outcome] = price_data.get("price", 0)
                        else:
                            prices[outcome] = price_data
                    current_prices = prices

                # Parse outcomes - handle both string and dict formats
                raw_outcomes = m.get("outcomes", ["yes", "no"])
                outcomes = []
                if raw_outcomes:
                    for o in raw_outcomes:
                        if isinstance(o, dict):
                            # Extract name or id from dict format
                            outcomes.append(o.get("name") or o.get("id") or str(o))
                        else:
                            outcomes.append(str(o))
                if not outcomes:
                    outcomes = ["yes", "no"]

                market = Market(
                    id=str(m.get("id", "")),
                    platform=m.get("platform", "unknown"),
                    title=m.get("title", ""),
                    description=m.get("description"),
                    status=m.get("status", "open"),
                    volume_24h=m.get("volume_24h"),
                    total_volume=m.get("total_volume"),
                    liquidity=m.get("liquidity"),
                    current_prices=current_prices,
                    outcomes=outcomes,
                    url=m.get("url"),
                    raw_data=m,
                )
                markets.append(market)
            except Exception as e:
                # Skip malformed markets
                print(f"Warning: Failed to parse market: {e}")
                continue

        return markets

    async def get_market(self, market_id: str) -> Optional[Market]:
        """
        Fetch a single market by ID.

        Args:
            market_id: The market ID (platform-specific format)

        Returns:
            Market object or None if not found
        """
        try:
            data = await self._request("GET", f"/markets/{market_id}")
            m = data.get("market", data)

            current_prices = m.get("current_prices", {})
            if isinstance(current_prices, dict):
                prices = {}
                for outcome, price_data in current_prices.items():
                    if isinstance(price_data, dict):
                        prices[outcome] = price_data.get("price", 0)
                    else:
                        prices[outcome] = price_data
                current_prices = prices

            # Parse outcomes - handle both string and dict formats
            raw_outcomes = m.get("outcomes", ["yes", "no"])
            outcomes = []
            if raw_outcomes:
                for o in raw_outcomes:
                    if isinstance(o, dict):
                        outcomes.append(o.get("name") or o.get("id") or str(o))
                    else:
                        outcomes.append(str(o))
            if not outcomes:
                outcomes = ["yes", "no"]

            return Market(
                id=str(m.get("id", "")),
                platform=m.get("platform", "unknown"),
                title=m.get("title", ""),
                description=m.get("description"),
                status=m.get("status", "open"),
                volume_24h=m.get("volume_24h"),
                total_volume=m.get("total_volume"),
                liquidity=m.get("liquidity"),
                current_prices=current_prices,
                outcomes=outcomes,
                url=m.get("url"),
                raw_data=m,
            )
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return None
            raise

    async def get_orderbook(self, market_id: str) -> Optional[OrderBook]:
        """
        Fetch the order book for a market.

        Args:
            market_id: The market ID

        Returns:
            OrderBook object or None if not available
        """
        try:
            data = await self._request("GET", f"/markets/{market_id}/orderbook")

            bids = [
                OrderBookLevel(price=b["price"], size=b["size"])
                for b in data.get("bids", [])
            ]
            asks = [
                OrderBookLevel(price=a["price"], size=a["size"])
                for a in data.get("asks", [])
            ]

            return OrderBook(
                market_id=market_id,
                platform=data.get("platform", "unknown"),
                bids=bids,
                asks=asks,
            )
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return None
            raise

    async def fetch_all_markets(
        self,
        platforms: Optional[list[str]] = None,
        status: str = "open",
        max_per_platform: int = 500,
    ) -> list[Market]:
        """
        Fetch markets from multiple platforms.

        Args:
            platforms: List of platforms to fetch from
            status: Market status filter
            max_per_platform: Maximum markets per platform

        Returns:
            Combined list of markets from all platforms
        """
        platforms = platforms or settings.platforms
        all_markets = []

        for platform in platforms:
            offset = 0
            platform_markets = []

            while len(platform_markets) < max_per_platform:
                batch = await self.list_markets(
                    platform=platform,
                    status=status,
                    limit=min(100, max_per_platform - len(platform_markets)),
                    offset=offset,
                )

                if not batch:
                    break

                platform_markets.extend(batch)
                offset += len(batch)

                # If we got fewer than requested, we've hit the end
                if len(batch) < 100:
                    break

            all_markets.extend(platform_markets)
            print(f"Fetched {len(platform_markets)} markets from {platform}")

        return all_markets

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
