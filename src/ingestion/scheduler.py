"""Scheduler for periodic market data fetching."""

import asyncio
from datetime import datetime
from typing import Callable, Optional, Any
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from config.settings import settings
from src.ingestion.polyrouter_client import PolyRouterClient
from src.ingestion.market_cache import MarketCache


class MarketFetchScheduler:
    """
    Scheduler for periodic market data fetching and caching.

    Runs on a configurable interval to:
    1. Fetch markets from all configured platforms
    2. Update the local cache
    3. Record price snapshots for history
    """

    def __init__(
        self,
        client: Optional[PolyRouterClient] = None,
        cache: Optional[MarketCache] = None,
        interval_minutes: Optional[int] = None,
    ):
        self.client = client or PolyRouterClient()
        self.cache = cache or MarketCache()
        self.interval_minutes = interval_minutes or settings.fetch_interval_minutes
        self.scheduler = AsyncIOScheduler()
        self._on_fetch_callbacks: list[Callable] = []
        self._is_running = False
        self._last_fetch: Optional[datetime] = None
        self._fetch_count = 0

    def on_fetch(self, callback: Callable) -> None:
        """Register a callback to be called after each fetch."""
        self._on_fetch_callbacks.append(callback)

    async def fetch_and_cache(self) -> dict[str, Any]:
        """
        Fetch markets from all platforms and update cache.

        Returns:
            Statistics about the fetch operation
        """
        start_time = datetime.utcnow()

        try:
            # Fetch from all platforms
            markets = await self.client.fetch_all_markets(
                platforms=settings.platforms,
                status="open",
                max_per_platform=500,
            )

            if not markets:
                return {
                    "success": False,
                    "error": "No markets fetched",
                    "timestamp": start_time.isoformat(),
                }

            # Update cache
            await self.cache.upsert_markets(markets)

            # Record price snapshots
            await self.cache.record_prices_bulk(markets)

            # Update stats
            self._last_fetch = start_time
            self._fetch_count += 1

            result = {
                "success": True,
                "markets_fetched": len(markets),
                "platforms": list(set(m.platform for m in markets)),
                "timestamp": start_time.isoformat(),
                "duration_seconds": (datetime.utcnow() - start_time).total_seconds(),
            }

            # Call registered callbacks
            for callback in self._on_fetch_callbacks:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        await callback(markets, result)
                    else:
                        callback(markets, result)
                except Exception as e:
                    print(f"Callback error: {e}")

            return result

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "timestamp": start_time.isoformat(),
            }

    async def _scheduled_fetch(self) -> None:
        """Internal method called by scheduler."""
        print(f"[{datetime.utcnow().isoformat()}] Starting scheduled fetch...")
        result = await self.fetch_and_cache()
        if result["success"]:
            print(f"  Fetched {result['markets_fetched']} markets in {result['duration_seconds']:.1f}s")
        else:
            print(f"  Fetch failed: {result['error']}")

    def start(self) -> None:
        """Start the scheduler."""
        if self._is_running:
            return

        self.scheduler.add_job(
            self._scheduled_fetch,
            trigger=IntervalTrigger(minutes=self.interval_minutes),
            id="market_fetch",
            name="Fetch market data",
            replace_existing=True,
        )

        self.scheduler.start()
        self._is_running = True
        print(f"Scheduler started (interval: {self.interval_minutes} minutes)")

    def stop(self) -> None:
        """Stop the scheduler."""
        if not self._is_running:
            return

        self.scheduler.shutdown(wait=False)
        self._is_running = False
        print("Scheduler stopped")

    @property
    def is_running(self) -> bool:
        """Check if scheduler is running."""
        return self._is_running

    @property
    def last_fetch(self) -> Optional[datetime]:
        """Get the timestamp of the last successful fetch."""
        return self._last_fetch

    @property
    def fetch_count(self) -> int:
        """Get the total number of fetches performed."""
        return self._fetch_count

    async def close(self) -> None:
        """Clean up resources."""
        self.stop()
        await self.client.close()
        await self.cache.close()


async def run_scheduler():
    """Run the scheduler as a standalone service."""
    scheduler = MarketFetchScheduler()

    # Initialize cache
    async with scheduler.cache:
        # Do initial fetch
        print("Performing initial fetch...")
        result = await scheduler.fetch_and_cache()
        if result["success"]:
            print(f"Initial fetch: {result['markets_fetched']} markets")
        else:
            print(f"Initial fetch failed: {result['error']}")

        # Start scheduled fetching
        scheduler.start()

        try:
            # Keep running
            while True:
                await asyncio.sleep(60)
                stats = await scheduler.cache.get_stats()
                print(f"Stats: {stats['active_markets']} active markets, {stats['price_snapshots']} snapshots")
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            await scheduler.close()


if __name__ == "__main__":
    asyncio.run(run_scheduler())
