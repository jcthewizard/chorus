"""FastAPI web dashboard for visualizing opportunities."""

import json
import asyncio
from datetime import datetime
from typing import Optional, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from config.settings import settings
from src.ingestion.market_cache import MarketCache


# Scan state tracking
class ScanState:
    def __init__(self):
        self.is_running = False
        self.progress = ""
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        self.result: Optional[dict] = None
        self.error: Optional[str] = None

_scan_state = ScanState()


# Pydantic models for API responses
class OpportunityResponse(BaseModel):
    """API response for an opportunity."""
    id: int
    score: float
    market_a_id: str
    market_b_id: str
    market_a_title: str
    market_b_title: str
    dependency_type: str
    confidence: float
    constraint: str
    violation_amount: float
    price_a: float
    price_b: float
    max_profit_estimate: float
    risk_factors: list[str]
    reasoning: str
    detected_at: str


class DependencyResponse(BaseModel):
    """API response for a dependency."""
    id: int
    market_a_id: str
    market_b_id: str
    market_a_title: str
    market_b_title: str
    dependency_type: str
    confidence: float
    constraint: str
    reasoning: str
    is_active: bool
    detected_at: str


class StatsResponse(BaseModel):
    """API response for system stats."""
    total_markets: int
    active_markets: int
    markets_by_platform: dict[str, int]
    active_dependencies: int
    unresolved_violations: int
    price_snapshots: int
    last_fetch: Optional[str]


# In-memory storage for demo (updated during scans)
_opportunities: list[dict] = []
_dependencies: list[dict] = []
_stats: dict = {}

# Database cache instance
_cache: Optional[MarketCache] = None

async def get_cache() -> MarketCache:
    """Get or create the market cache."""
    global _cache
    if _cache is None:
        _cache = MarketCache()
        await _cache._get_connection()
    return _cache


def create_dashboard_app() -> FastAPI:
    """Create the FastAPI dashboard application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Application lifespan handler."""
        print("Dashboard starting...")
        yield
        print("Dashboard shutting down...")

    app = FastAPI(
        title="Combinatorial Arbitrage Discovery Engine",
        description="Dashboard for monitoring prediction market arbitrage opportunities",
        version="0.1.0",
        lifespan=lifespan,
    )

    # HTML template (inline for simplicity)
    HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Combinatorial Arbitrage Dashboard</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://unpkg.com/htmx.org@1.9.10"></script>
    <style>
        .opportunity-row:hover { background-color: rgba(59, 130, 246, 0.1); }
        .dep-row:hover { background-color: rgba(59, 130, 246, 0.1); }
        .score-critical { color: #ef4444; font-weight: bold; }
        .score-high { color: #f97316; font-weight: bold; }
        .score-medium { color: #eab308; }
        .score-low { color: #6b7280; }
        .type-subset { background-color: #1e3a5f; color: #60a5fa; }
        .type-mutual_exclusion { background-color: #4a1d4a; color: #f472b6; }
        .type-correlated_bounds { background-color: #1e3a2e; color: #4ade80; }
        .type-conditional { background-color: #3d2f1e; color: #fbbf24; }
        .type-inverse_conditional { background-color: #3d1e1e; color: #f87171; }
        .price-tag { font-family: monospace; padding: 2px 6px; border-radius: 4px; }
    </style>
</head>
<body class="bg-gray-900 text-gray-100 min-h-screen">
    <nav class="bg-gray-800 border-b border-gray-700 px-6 py-4">
        <div class="flex items-center justify-between">
            <h1 class="text-xl font-bold text-blue-400">Combinatorial Arbitrage Discovery Engine</h1>
            <div class="flex items-center gap-4">
                <span class="text-sm text-gray-400" id="scan-status">Auto-refreshes every 30s</span>
                <!-- Loading spinner (hidden by default) -->
                <svg id="loading-spinner" class="hidden animate-spin h-5 w-5 text-blue-400" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                    <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
                    <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                </svg>
                <button
                    id="scan-button"
                    class="bg-blue-600 hover:bg-blue-700 px-4 py-2 rounded text-sm flex items-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed"
                    onclick="startScan()"
                >
                    <span id="button-text">Run New Scan</span>
                </button>
            </div>
        </div>
    </nav>

    <script>
        let pollInterval = null;

        async function startScan() {
            const button = document.getElementById('scan-button');
            const buttonText = document.getElementById('button-text');
            const spinner = document.getElementById('loading-spinner');
            const status = document.getElementById('scan-status');

            // Disable button and show spinner
            button.disabled = true;
            spinner.classList.remove('hidden');
            buttonText.textContent = 'Scanning...';
            status.textContent = 'Starting scan...';

            try {
                // Start the scan
                const response = await fetch('/api/scan', { method: 'POST' });
                const data = await response.json();

                if (data.error) {
                    status.textContent = 'Error: ' + data.error;
                    resetButton();
                    return;
                }

                // Poll for status
                pollInterval = setInterval(pollStatus, 2000);
            } catch (error) {
                status.textContent = 'Failed to start scan';
                resetButton();
            }
        }

        async function pollStatus() {
            const status = document.getElementById('scan-status');

            try {
                const response = await fetch('/api/scan/status');
                const data = await response.json();

                status.textContent = data.progress || 'Scanning...';

                if (!data.is_running) {
                    // Scan completed
                    clearInterval(pollInterval);
                    pollInterval = null;

                    if (data.error) {
                        status.textContent = 'Error: ' + data.error;
                    } else if (data.result) {
                        status.textContent = `Found ${data.result.dependencies} dependencies, ${data.result.violations} violations`;
                    }

                    resetButton();

                    // Refresh data sections via HTMX
                    htmx.trigger(document.body, 'scan-complete');
                    // Also manually trigger refreshes
                    htmx.ajax('GET', '/api/stats-partial', {target: '.grid', swap: 'innerHTML'});
                    htmx.ajax('GET', '/api/opportunities-partial', {target: '[hx-get="/api/opportunities-partial"]', swap: 'innerHTML'});
                    htmx.ajax('GET', '/api/dependencies-partial', {target: '[hx-get="/api/dependencies-partial"]', swap: 'innerHTML'});
                }
            } catch (error) {
                // Keep polling
            }
        }

        function resetButton() {
            const button = document.getElementById('scan-button');
            const buttonText = document.getElementById('button-text');
            const spinner = document.getElementById('loading-spinner');

            button.disabled = false;
            spinner.classList.add('hidden');
            buttonText.textContent = 'Run New Scan';
        }

        // Check if a scan is already running on page load
        window.addEventListener('load', async () => {
            const response = await fetch('/api/scan/status');
            const data = await response.json();
            if (data.is_running) {
                document.getElementById('scan-button').disabled = true;
                document.getElementById('loading-spinner').classList.remove('hidden');
                document.getElementById('button-text').textContent = 'Scanning...';
                document.getElementById('scan-status').textContent = data.progress || 'Scanning...';
                pollInterval = setInterval(pollStatus, 2000);
            }
        });
    </script>

    <main class="container mx-auto px-6 py-8 max-w-7xl">
        <!-- Stats Cards -->
        <div class="grid grid-cols-1 md:grid-cols-5 gap-4 mb-8" hx-get="/api/stats-partial" hx-trigger="load, every 30s" hx-swap="innerHTML">
            <div class="bg-gray-800 rounded-lg p-4 border border-gray-700">
                <div class="text-sm text-gray-400">Active Markets</div>
                <div class="text-2xl font-bold text-white">--</div>
            </div>
            <div class="bg-gray-800 rounded-lg p-4 border border-gray-700">
                <div class="text-sm text-gray-400">Dependencies</div>
                <div class="text-2xl font-bold text-blue-400">--</div>
            </div>
            <div class="bg-gray-800 rounded-lg p-4 border border-gray-700">
                <div class="text-sm text-gray-400">Opportunities</div>
                <div class="text-2xl font-bold text-green-400">--</div>
            </div>
            <div class="bg-gray-800 rounded-lg p-4 border border-gray-700">
                <div class="text-sm text-gray-400">Price Snapshots</div>
                <div class="text-2xl font-bold text-white">--</div>
            </div>
            <div class="bg-gray-800 rounded-lg p-4 border border-gray-700">
                <div class="text-sm text-gray-400">Platforms</div>
                <div class="text-sm font-medium text-gray-300" id="platforms">--</div>
            </div>
        </div>

        <!-- Opportunities Table -->
        <div class="bg-gray-800 rounded-lg border border-gray-700 overflow-hidden mb-8">
            <div class="px-6 py-4 border-b border-gray-700 flex items-center justify-between">
                <h2 class="text-lg font-semibold flex items-center gap-2">
                    <span class="text-green-400">●</span> Detected Opportunities (Violations)
                </h2>
                <span class="text-sm text-gray-400">Markets where prices violate logical constraints</span>
            </div>
            <div class="overflow-x-auto" hx-get="/api/opportunities-partial" hx-trigger="load, every 30s" hx-swap="innerHTML">
                <table class="w-full">
                    <thead class="bg-gray-750">
                        <tr class="text-left text-sm text-gray-400">
                            <th class="px-6 py-3">Type</th>
                            <th class="px-6 py-3">Market A</th>
                            <th class="px-6 py-3">Price A</th>
                            <th class="px-6 py-3">Market B</th>
                            <th class="px-6 py-3">Price B</th>
                            <th class="px-6 py-3">Violation</th>
                            <th class="px-6 py-3">Constraint</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr><td colspan="7" class="px-6 py-8 text-center text-gray-500">Loading...</td></tr>
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Dependencies Table -->
        <div class="bg-gray-800 rounded-lg border border-gray-700 overflow-hidden">
            <div class="px-6 py-4 border-b border-gray-700 flex items-center justify-between">
                <h2 class="text-lg font-semibold flex items-center gap-2">
                    <span class="text-blue-400">●</span> Detected Dependencies
                </h2>
                <span class="text-sm text-gray-400">Logically linked market pairs identified by Claude</span>
            </div>
            <div class="overflow-x-auto" hx-get="/api/dependencies-partial" hx-trigger="load, every 30s" hx-swap="innerHTML">
                <table class="w-full">
                    <thead class="bg-gray-750">
                        <tr class="text-left text-sm text-gray-400">
                            <th class="px-4 py-3">Type</th>
                            <th class="px-4 py-3">Market A</th>
                            <th class="px-4 py-3">Price</th>
                            <th class="px-4 py-3">Market B</th>
                            <th class="px-4 py-3">Price</th>
                            <th class="px-4 py-3">Constraint</th>
                            <th class="px-4 py-3">Conf.</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr><td colspan="7" class="px-6 py-8 text-center text-gray-500">Loading...</td></tr>
                    </tbody>
                </table>
            </div>
        </div>
    </main>

    <footer class="border-t border-gray-700 px-6 py-4 mt-8">
        <div class="text-center text-sm text-gray-500">
            Combinatorial Arbitrage Discovery Engine v0.1.0 | Run <code class="bg-gray-800 px-2 py-1 rounded">python -m src.main scan --fetch</code> to analyze markets
        </div>
    </footer>
</body>
</html>
    """

    @app.get("/", response_class=HTMLResponse)
    async def dashboard_home():
        """Serve the main dashboard page."""
        return HTML_TEMPLATE

    @app.get("/api/stats")
    async def get_stats() -> StatsResponse:
        """Get system statistics."""
        return StatsResponse(
            total_markets=_stats.get("total_markets", 0),
            active_markets=_stats.get("active_markets", 0),
            markets_by_platform=_stats.get("markets_by_platform", {}),
            active_dependencies=_stats.get("active_dependencies", 0),
            unresolved_violations=_stats.get("unresolved_violations", 0),
            price_snapshots=_stats.get("price_snapshots", 0),
            last_fetch=_stats.get("last_fetch"),
        )

    async def run_scan_task():
        """Background task to run the scan."""
        global _scan_state

        try:
            from src.main import ArbitrageEngine

            _scan_state.progress = "Initializing engine..."
            engine = ArbitrageEngine()
            await engine.initialize()

            _scan_state.progress = "Fetching markets..."
            await engine.fetch_markets()

            _scan_state.progress = "Analyzing dependencies with Claude..."
            opportunities = await engine.run_analysis(
                max_pairs=settings.max_llm_calls,
                skip_confirmation=True,
            )

            _scan_state.progress = "Scan complete!"
            _scan_state.result = {
                "dependencies": len([d for d in engine.detector._results if d.is_dependent]) if hasattr(engine, 'detector') else 0,
                "violations": len(opportunities),
            }

            # Get actual counts from database
            cache = await get_cache()
            stats = await cache.get_stats()
            _scan_state.result["dependencies"] = stats.get("active_dependencies", 0)
            _scan_state.result["violations"] = stats.get("unresolved_violations", 0)

            await engine.shutdown()

        except Exception as e:
            _scan_state.error = str(e)
            _scan_state.progress = f"Error: {str(e)}"
        finally:
            _scan_state.is_running = False
            _scan_state.completed_at = datetime.utcnow()

    @app.post("/api/scan")
    async def start_scan(background_tasks: BackgroundTasks):
        """Start a new scan in the background."""
        global _scan_state

        if _scan_state.is_running:
            return {"error": "Scan already in progress", "is_running": True}

        # Reset state
        _scan_state.is_running = True
        _scan_state.started_at = datetime.utcnow()
        _scan_state.completed_at = None
        _scan_state.result = None
        _scan_state.error = None
        _scan_state.progress = "Starting scan..."

        # Run in background
        background_tasks.add_task(run_scan_task)

        return {"status": "started", "is_running": True}

    @app.get("/api/scan/status")
    async def get_scan_status():
        """Get current scan status."""
        return {
            "is_running": _scan_state.is_running,
            "progress": _scan_state.progress,
            "started_at": _scan_state.started_at.isoformat() if _scan_state.started_at else None,
            "completed_at": _scan_state.completed_at.isoformat() if _scan_state.completed_at else None,
            "result": _scan_state.result,
            "error": _scan_state.error,
        }

    @app.get("/api/stats-partial", response_class=HTMLResponse)
    async def get_stats_partial():
        """Get stats as HTML partial for HTMX."""
        # Read from database
        cache = await get_cache()
        stats = await cache.get_stats()

        # Format platforms
        platforms = stats.get('markets_by_platform', {})
        platform_str = ", ".join([f"{k}: {v}" for k, v in platforms.items()]) if platforms else "--"

        return f"""
        <div class="bg-gray-800 rounded-lg p-4 border border-gray-700">
            <div class="text-sm text-gray-400">Active Markets</div>
            <div class="text-2xl font-bold text-white">{stats.get('active_markets', 0):,}</div>
        </div>
        <div class="bg-gray-800 rounded-lg p-4 border border-gray-700">
            <div class="text-sm text-gray-400">Dependencies</div>
            <div class="text-2xl font-bold text-blue-400">{stats.get('active_dependencies', 0):,}</div>
        </div>
        <div class="bg-gray-800 rounded-lg p-4 border border-gray-700">
            <div class="text-sm text-gray-400">Opportunities</div>
            <div class="text-2xl font-bold text-green-400">{stats.get('unresolved_violations', 0):,}</div>
        </div>
        <div class="bg-gray-800 rounded-lg p-4 border border-gray-700">
            <div class="text-sm text-gray-400">Price Snapshots</div>
            <div class="text-2xl font-bold text-white">{stats.get('price_snapshots', 0):,}</div>
        </div>
        <div class="bg-gray-800 rounded-lg p-4 border border-gray-700">
            <div class="text-sm text-gray-400">Platforms</div>
            <div class="text-sm font-medium text-gray-300">{platform_str}</div>
        </div>
        """

    @app.get("/api/opportunities")
    async def get_opportunities() -> list[dict]:
        """Get all detected opportunities."""
        return _opportunities

    @app.get("/api/opportunities-partial", response_class=HTMLResponse)
    async def get_opportunities_partial():
        """Get opportunities as HTML partial for HTMX."""
        # Read from database
        cache = await get_cache()
        violations = await cache.get_unresolved_violations()

        if not violations:
            return """
            <table class="w-full">
                <thead class="bg-gray-750">
                    <tr class="text-left text-sm text-gray-400">
                        <th class="px-6 py-3">Type</th>
                        <th class="px-6 py-3">Market A</th>
                        <th class="px-6 py-3">Price A</th>
                        <th class="px-6 py-3">Market B</th>
                        <th class="px-6 py-3">Price B</th>
                        <th class="px-6 py-3">Violation</th>
                        <th class="px-6 py-3">Constraint</th>
                    </tr>
                </thead>
                <tbody>
                    <tr><td colspan="7" class="px-6 py-8 text-center text-gray-500">
                        <div class="text-lg mb-2">No arbitrage opportunities detected</div>
                        <div class="text-sm">All detected dependencies have prices that satisfy their constraints.</div>
                    </td></tr>
                </tbody>
            </table>
            """

        rows = []
        for v in violations:
            dep_type = v.get('dependency_type', 'unknown')
            type_class = f"type-{dep_type.lower().replace(' ', '_')}"

            rows.append(f"""
            <tr class="opportunity-row border-b border-gray-700">
                <td class="px-6 py-4"><span class="{type_class} px-2 py-1 rounded text-sm">{dep_type}</span></td>
                <td class="px-6 py-4">
                    <div class="text-sm font-medium">{v.get('market_a_title', '-')[:50]}</div>
                    <div class="text-xs text-gray-500">{v.get('market_a_platform', '')}</div>
                </td>
                <td class="px-6 py-4"><span class="price-tag bg-blue-900 text-blue-200">{v.get('price_a', 0)*100:.1f}%</span></td>
                <td class="px-6 py-4">
                    <div class="text-sm font-medium">{v.get('market_b_title', '-')[:50]}</div>
                    <div class="text-xs text-gray-500">{v.get('market_b_platform', '')}</div>
                </td>
                <td class="px-6 py-4"><span class="price-tag bg-blue-900 text-blue-200">{v.get('price_b', 0)*100:.1f}%</span></td>
                <td class="px-6 py-4 text-green-400 font-bold">{v.get('violation_amount', 0)*100:.1f}%</td>
                <td class="px-6 py-4 text-sm font-mono text-yellow-400">{v.get('constraint_formula', '-')}</td>
            </tr>
            """)

        return f"""
        <table class="w-full">
            <thead class="bg-gray-750">
                <tr class="text-left text-sm text-gray-400">
                    <th class="px-6 py-3">Type</th>
                    <th class="px-6 py-3">Market A</th>
                    <th class="px-6 py-3">Price A</th>
                    <th class="px-6 py-3">Market B</th>
                    <th class="px-6 py-3">Price B</th>
                    <th class="px-6 py-3">Violation</th>
                    <th class="px-6 py-3">Constraint</th>
                </tr>
            </thead>
            <tbody>
                {"".join(rows)}
            </tbody>
        </table>
        """

    @app.get("/api/dependencies")
    async def get_dependencies() -> list[dict]:
        """Get all active dependencies."""
        return _dependencies

    @app.get("/api/dependencies-partial", response_class=HTMLResponse)
    async def get_dependencies_partial():
        """Get dependencies as HTML partial for HTMX."""
        # Read from database
        cache = await get_cache()
        dependencies = await cache.get_active_dependencies()

        # Get prices for each market
        deps_with_prices = []
        for dep in dependencies:
            market_a = await cache.get_market(dep['market_a_id'])
            market_b = await cache.get_market(dep['market_b_id'])

            def extract_price(market):
                """Extract the primary price from market data."""
                if not market or not market.current_prices:
                    return None, "N/A"
                prices = market.current_prices
                # Try various common keys for "positive" outcome
                for key in ["yes", "Yes", "YES", "up", "Up", "UP", "over", "Over", "OVER"]:
                    if key in prices:
                        return prices[key], key
                # If only one price, use it
                if len(prices) == 1:
                    key = list(prices.keys())[0]
                    return prices[key], key
                # Return first price
                if prices:
                    key = list(prices.keys())[0]
                    return prices[key], key
                return None, "N/A"

            def extract_url(market):
                """Extract the source URL from market data."""
                if not market or not market.raw_data:
                    return None
                return market.raw_data.get("source_url")

            price_a, key_a = extract_price(market_a)
            price_b, key_b = extract_price(market_b)

            dep['price_a'] = price_a
            dep['price_b'] = price_b
            dep['price_key_a'] = key_a
            dep['price_key_b'] = key_b
            dep['url_a'] = extract_url(market_a)
            dep['url_b'] = extract_url(market_b)
            deps_with_prices.append(dep)

        if not deps_with_prices:
            return """
            <table class="w-full">
                <thead class="bg-gray-750">
                    <tr class="text-left text-sm text-gray-400">
                        <th class="px-4 py-3">Type</th>
                        <th class="px-4 py-3">Market A</th>
                        <th class="px-4 py-3">Price</th>
                        <th class="px-4 py-3">Market B</th>
                        <th class="px-4 py-3">Price</th>
                        <th class="px-4 py-3">Constraint</th>
                        <th class="px-4 py-3">Conf.</th>
                    </tr>
                </thead>
                <tbody>
                    <tr><td colspan="7" class="px-6 py-8 text-center text-gray-500">
                        <div class="text-lg mb-2">No dependencies detected yet</div>
                        <div class="text-sm">Run <code class="bg-gray-700 px-2 py-1 rounded">python -m src.main scan --fetch --max-pairs 50</code> to analyze markets</div>
                    </td></tr>
                </tbody>
            </table>
            """

        rows = []
        for dep in deps_with_prices:
            dep_type = dep.get('dependency_type', 'unknown')
            type_class = f"type-{dep_type.lower().replace(' ', '_')}"
            confidence = dep.get('confidence', 0)

            # Confidence color
            if confidence >= 0.9:
                conf_class = "text-green-400"
            elif confidence >= 0.75:
                conf_class = "text-yellow-400"
            else:
                conf_class = "text-gray-400"

            # Format prices
            price_a = dep.get('price_a')
            price_b = dep.get('price_b')
            price_a_str = f"{price_a*100:.0f}%" if price_a is not None else "N/A"
            price_b_str = f"{price_b*100:.0f}%" if price_b is not None else "N/A"
            key_a = dep.get('price_key_a', '')
            key_b = dep.get('price_key_b', '')
            url_a = dep.get('url_a', '')
            url_b = dep.get('url_b', '')

            # Make titles clickable if URL exists
            title_a = dep.get('market_a_title', '-')
            title_b = dep.get('market_b_title', '-')
            if url_a:
                title_a_html = f'<a href="{url_a}" target="_blank" class="hover:text-blue-400 hover:underline">{title_a}</a>'
            else:
                title_a_html = title_a
            if url_b:
                title_b_html = f'<a href="{url_b}" target="_blank" class="hover:text-blue-400 hover:underline">{title_b}</a>'
            else:
                title_b_html = title_b

            rows.append(f"""
            <tr class="dep-row border-b border-gray-700">
                <td class="px-4 py-3"><span class="{type_class} px-2 py-1 rounded text-xs">{dep_type}</span></td>
                <td class="px-4 py-3" style="min-width: 250px;">
                    <div class="text-sm font-medium">{title_a_html}</div>
                    <div class="text-xs text-gray-500">{dep.get('market_a_platform', '')}</div>
                </td>
                <td class="px-4 py-3">
                    <span class="price-tag bg-gray-700 text-gray-200">{price_a_str}</span>
                    <span class="text-xs text-gray-500 ml-1">{key_a}</span>
                </td>
                <td class="px-4 py-3" style="min-width: 250px;">
                    <div class="text-sm font-medium">{title_b_html}</div>
                    <div class="text-xs text-gray-500">{dep.get('market_b_platform', '')}</div>
                </td>
                <td class="px-4 py-3">
                    <span class="price-tag bg-gray-700 text-gray-200">{price_b_str}</span>
                    <span class="text-xs text-gray-500 ml-1">{key_b}</span>
                </td>
                <td class="px-4 py-3 text-xs font-mono text-blue-400">{dep.get('constraint_formula', '-') or '-'}</td>
                <td class="px-4 py-3 {conf_class}">{confidence:.0%}</td>
            </tr>
            """)

        return f"""
        <table class="w-full">
            <thead class="bg-gray-750">
                <tr class="text-left text-sm text-gray-400">
                    <th class="px-4 py-3">Type</th>
                    <th class="px-4 py-3">Market A</th>
                    <th class="px-4 py-3">Price</th>
                    <th class="px-4 py-3">Market B</th>
                    <th class="px-4 py-3">Price</th>
                    <th class="px-4 py-3">Constraint</th>
                    <th class="px-4 py-3">Conf.</th>
                </tr>
            </thead>
            <tbody>
                {"".join(rows)}
            </tbody>
        </table>
        """

    @app.get("/api/refresh")
    async def refresh_data():
        """Trigger a data refresh."""
        # In production, this would trigger a new scan
        return {"status": "refresh_triggered", "timestamp": datetime.utcnow().isoformat()}

    return app


# Functions to update dashboard data from the main engine
def update_dashboard_stats(stats: dict[str, Any]) -> None:
    """Update dashboard stats."""
    global _stats
    _stats = stats


def update_dashboard_opportunities(opportunities: list[dict]) -> None:
    """Update dashboard opportunities."""
    global _opportunities
    _opportunities = opportunities


def update_dashboard_dependencies(dependencies: list[dict]) -> None:
    """Update dashboard dependencies."""
    global _dependencies
    _dependencies = dependencies


# Create app instance
app = create_dashboard_app()


def run_dashboard(host: str = None, port: int = None):
    """Run the dashboard server."""
    import uvicorn

    host = host or settings.dashboard_host
    port = port or settings.dashboard_port

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_dashboard()
