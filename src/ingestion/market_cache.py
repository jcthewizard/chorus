"""SQLite-based market cache for storing and querying market data."""

import json
import aiosqlite
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Any
from dataclasses import dataclass

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from config.settings import settings
from src.ingestion.polyrouter_client import Market


@dataclass
class CachedMarket:
    """Market data with cache metadata."""
    market: Market
    cached_at: datetime
    price_history: list[dict[str, Any]]


class MarketCache:
    """
    SQLite-based cache for market data.

    Stores markets and their price history for:
    - Historical analysis
    - Reducing API calls
    - Tracking price movements over time
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = Path(db_path or settings.database_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection: Optional[aiosqlite.Connection] = None

    async def _get_connection(self) -> aiosqlite.Connection:
        """Get or create database connection."""
        if self._connection is None:
            self._connection = await aiosqlite.connect(self.db_path)
            self._connection.row_factory = aiosqlite.Row
            await self._init_schema()
        return self._connection

    async def _init_schema(self) -> None:
        """Initialize database schema."""
        conn = self._connection

        await conn.executescript("""
            -- Markets table
            CREATE TABLE IF NOT EXISTS markets (
                id TEXT PRIMARY KEY,
                platform TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT,
                status TEXT DEFAULT 'open',
                outcomes TEXT,  -- JSON array
                url TEXT,
                raw_data TEXT,  -- JSON
                created_at TIMESTAMP,
                end_date TIMESTAMP,
                first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            -- Price snapshots
            CREATE TABLE IF NOT EXISTS price_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                market_id TEXT NOT NULL,
                prices TEXT NOT NULL,  -- JSON dict
                volume_24h REAL,
                total_volume REAL,
                liquidity REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (market_id) REFERENCES markets(id)
            );

            -- Detected dependencies
            CREATE TABLE IF NOT EXISTS dependencies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                market_a_id TEXT NOT NULL,
                market_b_id TEXT NOT NULL,
                dependency_type TEXT NOT NULL,
                confidence REAL NOT NULL,
                constraint_formula TEXT,
                reasoning TEXT,
                detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_validated TIMESTAMP,
                is_active BOOLEAN DEFAULT 1,
                FOREIGN KEY (market_a_id) REFERENCES markets(id),
                FOREIGN KEY (market_b_id) REFERENCES markets(id),
                UNIQUE(market_a_id, market_b_id)
            );

            -- Violations (when constraints are broken)
            CREATE TABLE IF NOT EXISTS violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dependency_id INTEGER NOT NULL,
                price_a REAL NOT NULL,
                price_b REAL NOT NULL,
                violation_amount REAL NOT NULL,
                liquidity_a REAL,
                liquidity_b REAL,
                detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                resolved_at TIMESTAMP,
                FOREIGN KEY (dependency_id) REFERENCES dependencies(id)
            );

            -- Indexes for performance
            CREATE INDEX IF NOT EXISTS idx_markets_platform ON markets(platform);
            CREATE INDEX IF NOT EXISTS idx_markets_status ON markets(status);
            CREATE INDEX IF NOT EXISTS idx_price_snapshots_market ON price_snapshots(market_id);
            CREATE INDEX IF NOT EXISTS idx_price_snapshots_time ON price_snapshots(timestamp);
            CREATE INDEX IF NOT EXISTS idx_dependencies_active ON dependencies(is_active);
            CREATE INDEX IF NOT EXISTS idx_violations_unresolved ON violations(resolved_at);
        """)

        await conn.commit()

    async def close(self) -> None:
        """Close the database connection."""
        if self._connection:
            await self._connection.close()
            self._connection = None

    async def upsert_market(self, market: Market) -> None:
        """Insert or update a market."""
        conn = await self._get_connection()

        await conn.execute("""
            INSERT INTO markets (id, platform, title, description, status, outcomes, url, raw_data, last_updated)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                description = excluded.description,
                status = excluded.status,
                outcomes = excluded.outcomes,
                url = excluded.url,
                raw_data = excluded.raw_data,
                last_updated = CURRENT_TIMESTAMP
        """, (
            market.id,
            market.platform,
            market.title,
            market.description,
            market.status,
            json.dumps(market.outcomes),
            market.url,
            json.dumps(market.raw_data),
        ))

        await conn.commit()

    async def upsert_markets(self, markets: list[Market]) -> int:
        """Bulk insert or update markets."""
        conn = await self._get_connection()

        await conn.executemany("""
            INSERT INTO markets (id, platform, title, description, status, outcomes, url, raw_data, last_updated)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                description = excluded.description,
                status = excluded.status,
                outcomes = excluded.outcomes,
                url = excluded.url,
                raw_data = excluded.raw_data,
                last_updated = CURRENT_TIMESTAMP
        """, [
            (
                m.id,
                m.platform,
                m.title,
                m.description,
                m.status,
                json.dumps(m.outcomes),
                m.url,
                json.dumps(m.raw_data),
            )
            for m in markets
        ])

        await conn.commit()
        return len(markets)

    async def record_prices(self, market: Market) -> None:
        """Record a price snapshot for a market."""
        conn = await self._get_connection()

        await conn.execute("""
            INSERT INTO price_snapshots (market_id, prices, volume_24h, total_volume, liquidity)
            VALUES (?, ?, ?, ?, ?)
        """, (
            market.id,
            json.dumps(market.current_prices),
            market.volume_24h,
            market.total_volume,
            market.liquidity,
        ))

        await conn.commit()

    async def record_prices_bulk(self, markets: list[Market]) -> int:
        """Record price snapshots for multiple markets."""
        conn = await self._get_connection()

        await conn.executemany("""
            INSERT INTO price_snapshots (market_id, prices, volume_24h, total_volume, liquidity)
            VALUES (?, ?, ?, ?, ?)
        """, [
            (
                m.id,
                json.dumps(m.current_prices),
                m.volume_24h,
                m.total_volume,
                m.liquidity,
            )
            for m in markets
        ])

        await conn.commit()
        return len(markets)

    async def get_market(self, market_id: str) -> Optional[Market]:
        """Get a market by ID."""
        conn = await self._get_connection()

        cursor = await conn.execute(
            "SELECT * FROM markets WHERE id = ?",
            (market_id,)
        )
        row = await cursor.fetchone()

        if not row:
            return None

        # Get latest prices
        price_cursor = await conn.execute("""
            SELECT prices, volume_24h, total_volume, liquidity
            FROM price_snapshots
            WHERE market_id = ?
            ORDER BY timestamp DESC
            LIMIT 1
        """, (market_id,))
        price_row = await price_cursor.fetchone()

        return Market(
            id=row["id"],
            platform=row["platform"],
            title=row["title"],
            description=row["description"],
            status=row["status"],
            outcomes=json.loads(row["outcomes"]) if row["outcomes"] else [],
            url=row["url"],
            raw_data=json.loads(row["raw_data"]) if row["raw_data"] else {},
            current_prices=json.loads(price_row["prices"]) if price_row else {},
            volume_24h=price_row["volume_24h"] if price_row else None,
            total_volume=price_row["total_volume"] if price_row else None,
            liquidity=price_row["liquidity"] if price_row else None,
        )

    async def get_all_markets(
        self,
        platform: Optional[str] = None,
        status: str = "open",
        limit: int = 1000,
        min_hours_until_close: Optional[int] = None,
    ) -> list[Market]:
        """Get all markets with optional filtering.

        Args:
            platform: Filter by platform
            status: Filter by market status
            limit: Maximum number of markets to return
            min_hours_until_close: Exclude markets closing within this many hours
        """
        conn = await self._get_connection()

        # Use setting if not specified
        if min_hours_until_close is None:
            min_hours_until_close = settings.min_market_hours

        query = "SELECT * FROM markets WHERE status = ?"
        params = [status]

        if platform:
            query += " AND platform = ?"
            params.append(platform)

        query += " ORDER BY last_updated DESC LIMIT ?"
        params.append(limit)

        cursor = await conn.execute(query, params)
        rows = await cursor.fetchall()

        markets = []
        now = datetime.utcnow()
        min_end_time = now + timedelta(hours=min_hours_until_close)
        filtered_count = 0

        for row in rows:
            # Check if market closes too soon
            raw_data = json.loads(row["raw_data"]) if row["raw_data"] else {}
            trading_end_str = raw_data.get("trading_end_at") or raw_data.get("resolution_date")

            if trading_end_str and min_hours_until_close > 0:
                try:
                    # Parse ISO format date (handle both with and without milliseconds)
                    trading_end_str = trading_end_str.replace("Z", "+00:00")
                    trading_end = datetime.fromisoformat(trading_end_str.replace("+00:00", ""))
                    if trading_end < min_end_time:
                        filtered_count += 1
                        continue  # Skip short-term market
                except (ValueError, TypeError):
                    pass  # If parsing fails, include the market

            # Get latest prices for each market
            price_cursor = await conn.execute("""
                SELECT prices, volume_24h, total_volume, liquidity
                FROM price_snapshots
                WHERE market_id = ?
                ORDER BY timestamp DESC
                LIMIT 1
            """, (row["id"],))
            price_row = await price_cursor.fetchone()

            markets.append(Market(
                id=row["id"],
                platform=row["platform"],
                title=row["title"],
                description=row["description"],
                status=row["status"],
                outcomes=json.loads(row["outcomes"]) if row["outcomes"] else [],
                url=row["url"],
                raw_data=raw_data,
                current_prices=json.loads(price_row["prices"]) if price_row else {},
                volume_24h=price_row["volume_24h"] if price_row else None,
                total_volume=price_row["total_volume"] if price_row else None,
                liquidity=price_row["liquidity"] if price_row else None,
            ))

        if filtered_count > 0:
            print(f"[Market Filter] Excluded {filtered_count} short-term markets (closing within {min_hours_until_close}h)")

        return markets

    async def save_dependency(
        self,
        market_a_id: str,
        market_b_id: str,
        dependency_type: str,
        confidence: float,
        constraint_formula: str,
        reasoning: str,
    ) -> int:
        """Save a detected dependency."""
        conn = await self._get_connection()

        cursor = await conn.execute("""
            INSERT INTO dependencies (market_a_id, market_b_id, dependency_type, confidence, constraint_formula, reasoning)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(market_a_id, market_b_id) DO UPDATE SET
                dependency_type = excluded.dependency_type,
                confidence = excluded.confidence,
                constraint_formula = excluded.constraint_formula,
                reasoning = excluded.reasoning,
                last_validated = CURRENT_TIMESTAMP
            RETURNING id
        """, (market_a_id, market_b_id, dependency_type, confidence, constraint_formula, reasoning))

        row = await cursor.fetchone()
        await conn.commit()

        return row["id"]

    async def get_active_dependencies(self) -> list[dict[str, Any]]:
        """Get all active dependencies with market details."""
        conn = await self._get_connection()

        cursor = await conn.execute("""
            SELECT
                d.*,
                ma.title as market_a_title,
                ma.platform as market_a_platform,
                mb.title as market_b_title,
                mb.platform as market_b_platform
            FROM dependencies d
            JOIN markets ma ON d.market_a_id = ma.id
            JOIN markets mb ON d.market_b_id = mb.id
            WHERE d.is_active = 1
            ORDER BY d.confidence DESC
        """)

        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def record_violation(
        self,
        dependency_id: int,
        price_a: float,
        price_b: float,
        violation_amount: float,
        liquidity_a: Optional[float] = None,
        liquidity_b: Optional[float] = None,
    ) -> int:
        """Record a constraint violation."""
        conn = await self._get_connection()

        cursor = await conn.execute("""
            INSERT INTO violations (dependency_id, price_a, price_b, violation_amount, liquidity_a, liquidity_b)
            VALUES (?, ?, ?, ?, ?, ?)
            RETURNING id
        """, (dependency_id, price_a, price_b, violation_amount, liquidity_a, liquidity_b))

        row = await cursor.fetchone()
        await conn.commit()

        return row["id"]

    async def get_unresolved_violations(self) -> list[dict[str, Any]]:
        """Get all unresolved violations with market details."""
        conn = await self._get_connection()

        cursor = await conn.execute("""
            SELECT
                v.*,
                d.dependency_type,
                d.constraint_formula,
                d.confidence,
                ma.title as market_a_title,
                ma.platform as market_a_platform,
                ma.url as market_a_url,
                mb.title as market_b_title,
                mb.platform as market_b_platform,
                mb.url as market_b_url
            FROM violations v
            JOIN dependencies d ON v.dependency_id = d.id
            JOIN markets ma ON d.market_a_id = ma.id
            JOIN markets mb ON d.market_b_id = mb.id
            WHERE v.resolved_at IS NULL
            ORDER BY v.violation_amount DESC
        """)

        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def get_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        conn = await self._get_connection()

        stats = {}

        # Market counts
        cursor = await conn.execute("SELECT COUNT(*) as count FROM markets")
        stats["total_markets"] = (await cursor.fetchone())["count"]

        cursor = await conn.execute("SELECT COUNT(*) as count FROM markets WHERE status = 'open'")
        stats["active_markets"] = (await cursor.fetchone())["count"]

        # Platform breakdown
        cursor = await conn.execute("""
            SELECT platform, COUNT(*) as count
            FROM markets
            GROUP BY platform
        """)
        stats["markets_by_platform"] = {row["platform"]: row["count"] for row in await cursor.fetchall()}

        # Dependencies
        cursor = await conn.execute("SELECT COUNT(*) as count FROM dependencies WHERE is_active = 1")
        stats["active_dependencies"] = (await cursor.fetchone())["count"]

        # Violations
        cursor = await conn.execute("SELECT COUNT(*) as count FROM violations WHERE resolved_at IS NULL")
        stats["unresolved_violations"] = (await cursor.fetchone())["count"]

        # Price snapshots
        cursor = await conn.execute("SELECT COUNT(*) as count FROM price_snapshots")
        stats["price_snapshots"] = (await cursor.fetchone())["count"]

        return stats

    async def __aenter__(self):
        await self._get_connection()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
