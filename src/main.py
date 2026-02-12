"""
Combinatorial Arbitrage Discovery Engine

Main entry point that orchestrates the full pipeline:
1. Fetch markets from prediction market platforms
2. Generate embeddings and cluster similar markets
3. Detect logical dependencies using Claude
4. Validate constraints and find violations
5. Score and rank opportunities
6. Display alerts and update dashboard
"""

import asyncio
import argparse
from datetime import datetime
from typing import Optional

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")


def estimate_cost(num_pairs: int, cost_per_call: float = 0.003) -> float:
    """Estimate the cost of running LLM analysis on a number of pairs."""
    return num_pairs * cost_per_call


def confirm_cost(num_pairs: int, cost_per_call: float, max_cost: float) -> bool:
    """Ask user to confirm if estimated cost exceeds threshold."""
    estimated_cost = estimate_cost(num_pairs, cost_per_call)

    print(f"\n{'='*50}")
    print(f"COST ESTIMATE")
    print(f"{'='*50}")
    print(f"Pairs to analyze: {num_pairs}")
    print(f"Cost per LLM call: ${cost_per_call:.4f}")
    print(f"Estimated total cost: ${estimated_cost:.2f}")
    print(f"Max cost threshold: ${max_cost:.2f}")
    print(f"{'='*50}")

    if estimated_cost > max_cost:
        print(f"\n⚠️  WARNING: Estimated cost (${estimated_cost:.2f}) exceeds threshold (${max_cost:.2f})")
        response = input("Do you want to proceed? (yes/no): ").strip().lower()
        return response in ["yes", "y"]

    return True

from config.settings import settings
from src.ingestion.polyrouter_client import PolyRouterClient
from src.ingestion.market_cache import MarketCache
from src.ingestion.scheduler import MarketFetchScheduler
from src.reasoning.embeddings import EmbeddingGenerator
from src.reasoning.clustering import SemanticClusterer
from src.reasoning.detector import DependencyDetector
from src.validation.constraints import ConstraintValidator
from src.validation.liquidity import LiquidityAnalyzer
from src.validation.scorer import OpportunityScorer, ScoredOpportunity
from src.output.alerts import AlertSystem, AlertLevel
from src.output.export import ExportManager
from src.output.dashboard import (
    update_dashboard_stats,
    update_dashboard_opportunities,
    update_dashboard_dependencies,
    run_dashboard,
)


class ArbitrageEngine:
    """
    Main engine that coordinates all components.
    """

    def __init__(self):
        # Initialize components
        self.client = PolyRouterClient()
        self.cache = MarketCache()
        self.embedding_generator = EmbeddingGenerator()
        self.clusterer = SemanticClusterer(self.embedding_generator)
        self.detector = DependencyDetector()
        self.constraint_validator = ConstraintValidator()
        self.liquidity_analyzer = LiquidityAnalyzer(self.client)
        self.scorer = OpportunityScorer()
        self.alerts = AlertSystem()
        self.exporter = ExportManager()

    async def initialize(self) -> None:
        """Initialize the engine and database."""
        await self.cache._get_connection()
        self.alerts.info("Engine initialized")

    async def close(self) -> None:
        """Clean up resources."""
        await self.client.close()
        await self.cache.close()

    async def fetch_markets(self) -> int:
        """Fetch markets from all platforms."""
        self.alerts.info("Fetching markets from platforms...")

        markets = await self.client.fetch_all_markets(
            platforms=settings.platforms,
            max_per_platform=500,
        )

        if markets:
            await self.cache.upsert_markets(markets)
            await self.cache.record_prices_bulk(markets)
            self.alerts.success(f"Fetched {len(markets)} markets")
        else:
            self.alerts.warning("No markets fetched")

        return len(markets)

    async def run_analysis(
        self,
        max_pairs: int = 100,
        min_similarity: float = 0.6,
        skip_confirmation: bool = False,
    ) -> list[ScoredOpportunity]:
        """
        Run the full analysis pipeline.

        Args:
            max_pairs: Maximum market pairs to analyze
            min_similarity: Minimum similarity for clustering
            skip_confirmation: Skip cost confirmation prompt

        Returns:
            List of scored opportunities
        """
        self.alerts.info("Starting analysis pipeline...")

        # Get markets from cache
        markets = await self.cache.get_all_markets(status="open")
        if not markets:
            self.alerts.warning("No markets in cache. Run fetch first.")
            return []

        self.alerts.info(f"Analyzing {len(markets)} markets...")

        # Step 1: Generate embeddings (FREE with local model)
        self.alerts.info(f"Generating embeddings (provider: {settings.embedding_provider})...")
        await self.clusterer.compute_embeddings(markets)
        self.alerts.success(f"Generated embeddings for {self.clusterer.cached_market_count} markets")

        # Step 2: Find candidate pairs
        self.alerts.info("Finding candidate pairs...")

        # Apply max_llm_calls limit
        effective_max_pairs = min(max_pairs, settings.max_llm_calls)
        if max_pairs > settings.max_llm_calls:
            self.alerts.warning(f"Limiting pairs from {max_pairs} to {settings.max_llm_calls} (max_llm_calls setting)")

        pairs = self.clusterer.get_candidate_pairs(
            markets=markets,
            max_total_pairs=effective_max_pairs,
        )
        self.alerts.info(f"Found {len(pairs)} candidate pairs")

        if not pairs:
            self.alerts.warning("No candidate pairs found")
            return []

        # Step 3: Cost confirmation before LLM calls
        if not skip_confirmation:
            if not confirm_cost(len(pairs), settings.cost_per_llm_call, settings.max_cost_usd):
                self.alerts.warning("Analysis cancelled by user")
                return []
        else:
            estimated = estimate_cost(len(pairs), settings.cost_per_llm_call)
            self.alerts.info(f"Estimated LLM cost: ${estimated:.2f} for {len(pairs)} pairs")

        # Step 4: Detect dependencies using Claude
        self.alerts.info("Analyzing dependencies with Claude...")
        dependencies = await self.detector.analyze_pairs(
            pairs=pairs,
            min_confidence=settings.confidence_threshold,
        )
        self.alerts.success(f"Found {len(dependencies)} dependencies")

        # Save dependencies to cache
        for dep in dependencies:
            await self.cache.save_dependency(
                market_a_id=dep.market_a_id,
                market_b_id=dep.market_b_id,
                dependency_type=dep.dependency_type.value,
                confidence=dep.confidence,
                constraint_formula=dep.constraint,
                reasoning=dep.reasoning,
            )

        if not dependencies:
            self.alerts.info("No dependencies found above confidence threshold")
            return []

        # Step 4: Validate constraints and find violations
        self.alerts.info("Validating constraints...")

        # Build price map
        price_map = {}
        for market in markets:
            prices = market.current_prices
            if prices:
                # Get YES price
                for key in ["yes", "Yes", "YES"]:
                    if key in prices:
                        price_map[market.id] = prices[key] if not isinstance(prices[key], dict) else prices[key].get("price", 0.5)
                        break
                else:
                    price_map[market.id] = 0.5

        violations = self.constraint_validator.find_violations(dependencies, price_map)
        self.alerts.info(f"Found {len(violations)} constraint violations")

        # Step 5: Score opportunities
        self.alerts.info("Scoring opportunities...")
        opportunities = []

        for dep in dependencies:
            # Get constraint check
            price_a = price_map.get(dep.market_a_id, 0.5)
            price_b = price_map.get(dep.market_b_id, 0.5)

            check = self.constraint_validator.validate_dependency(dep, price_a, price_b)
            if not check:
                continue

            # Get liquidity (try to fetch, use cache data if unavailable)
            market_a = await self.cache.get_market(dep.market_a_id)
            market_b = await self.cache.get_market(dep.market_b_id)

            liquidity_a = market_a.liquidity if market_a else None
            liquidity_b = market_b.liquidity if market_b else None

            # Score the opportunity
            scored = self.scorer.score_opportunity(
                dependency=dep,
                constraint_check=check,
                liquidity_a=liquidity_a,
                liquidity_b=liquidity_b,
                market_a_platform=market_a.platform if market_a else None,
                market_b_platform=market_b.platform if market_b else None,
            )

            opportunities.append(scored)

        # Rank opportunities
        ranked = self.scorer.rank_opportunities(opportunities, min_score=10.0)

        # Step 6: Alert on high-value opportunities
        for opp in ranked[:10]:  # Top 10
            self.alerts.alert_opportunity(opp)

        # Display summary table
        self.alerts.display_opportunities_table(ranked[:20], "Top 20 Opportunities")

        # Update dashboard
        update_dashboard_opportunities([opp.to_dict() for opp in ranked])

        return ranked

    async def monitor_dependencies(self) -> list[ScoredOpportunity]:
        """
        Monitor existing dependencies for new violations.

        This is a lighter-weight check that doesn't rerun LLM analysis.
        """
        self.alerts.info("Monitoring existing dependencies...")

        # Get active dependencies from cache
        deps_data = await self.cache.get_active_dependencies()

        if not deps_data:
            self.alerts.info("No active dependencies to monitor")
            return []

        self.alerts.info(f"Monitoring {len(deps_data)} dependencies...")

        # Get fresh prices
        markets = await self.cache.get_all_markets(status="open")
        price_map = {}
        for market in markets:
            prices = market.current_prices
            if prices:
                for key in ["yes", "Yes", "YES"]:
                    if key in prices:
                        price_map[market.id] = prices[key] if not isinstance(prices[key], dict) else prices[key].get("price", 0.5)
                        break

        opportunities = []

        for dep_data in deps_data:
            # Reconstruct dependency result
            from src.reasoning.detector import DependencyResult, DependencyType

            dep = DependencyResult(
                market_a_id=dep_data["market_a_id"],
                market_b_id=dep_data["market_b_id"],
                is_dependent=True,
                dependency_type=DependencyType(dep_data["dependency_type"]),
                confidence=dep_data["confidence"],
                constraint=dep_data["constraint_formula"] or "",
                reasoning=dep_data["reasoning"] or "",
                raw_response={},
            )

            price_a = price_map.get(dep.market_a_id, 0.5)
            price_b = price_map.get(dep.market_b_id, 0.5)

            check = self.constraint_validator.validate_dependency(dep, price_a, price_b)
            if not check:
                continue

            # Only include if there's a violation
            if not check.is_satisfied and check.violation_amount >= settings.min_spread_violation:
                market_a = await self.cache.get_market(dep.market_a_id)
                market_b = await self.cache.get_market(dep.market_b_id)

                scored = self.scorer.score_opportunity(
                    dependency=dep,
                    constraint_check=check,
                    liquidity_a=market_a.liquidity if market_a else None,
                    liquidity_b=market_b.liquidity if market_b else None,
                    market_a_platform=market_a.platform if market_a else None,
                    market_b_platform=market_b.platform if market_b else None,
                )

                opportunities.append(scored)

                # Record violation
                await self.cache.record_violation(
                    dependency_id=dep_data["id"],
                    price_a=price_a,
                    price_b=price_b,
                    violation_amount=check.violation_amount,
                    liquidity_a=market_a.liquidity if market_a else None,
                    liquidity_b=market_b.liquidity if market_b else None,
                )

        ranked = self.scorer.rank_opportunities(opportunities, min_score=10.0)

        if ranked:
            self.alerts.display_opportunities_table(ranked, "Active Violations")
            update_dashboard_opportunities([opp.to_dict() for opp in ranked])
        else:
            self.alerts.info("No violations above threshold")

        return ranked

    async def export_results(
        self,
        opportunities: list[ScoredOpportunity],
        format: str = "json",
    ) -> str:
        """Export results to file."""
        stats = await self.cache.get_stats()

        if format == "json":
            path = self.exporter.export_opportunities_json(opportunities)
        elif format == "csv":
            path = self.exporter.export_opportunities_csv(opportunities)
        elif format == "report":
            path = self.exporter.export_analysis_report(opportunities, stats)
        else:
            path = self.exporter.export_opportunities_json(opportunities)

        self.alerts.success(f"Exported to {path}")
        return str(path)

    async def get_stats(self) -> dict:
        """Get system statistics."""
        stats = await self.cache.get_stats()
        stats["last_fetch"] = datetime.utcnow().isoformat()

        self.alerts.display_status(stats)
        update_dashboard_stats(stats)

        return stats


async def run_scan(args):
    """Run a single analysis scan."""
    engine = ArbitrageEngine()

    try:
        await engine.initialize()

        if args.fetch:
            await engine.fetch_markets()

        opportunities = await engine.run_analysis(
            max_pairs=args.max_pairs,
            skip_confirmation=args.yes,
        )

        if args.export:
            await engine.export_results(opportunities, args.export)

        await engine.get_stats()

    finally:
        await engine.close()


async def run_monitor(args):
    """Run continuous monitoring."""
    engine = ArbitrageEngine()

    try:
        await engine.initialize()

        # Initial fetch
        await engine.fetch_markets()

        # Initial analysis (skip confirmation for monitoring mode)
        await engine.run_analysis(max_pairs=args.max_pairs, skip_confirmation=args.yes)

        # Continuous monitoring (no LLM calls, just price checks)
        while True:
            await asyncio.sleep(args.interval * 60)

            # Fetch fresh data
            await engine.fetch_markets()

            # Monitor existing dependencies (no LLM calls, just validates constraints)
            await engine.monitor_dependencies()

            await engine.get_stats()

    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        await engine.close()


def run_server(args):
    """Run the web dashboard server."""
    run_dashboard(host=args.host, port=args.port)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Combinatorial Arbitrage Discovery Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Scan command
    scan_parser = subparsers.add_parser("scan", help="Run a single analysis scan")
    scan_parser.add_argument("--fetch", action="store_true", help="Fetch fresh market data")
    scan_parser.add_argument("--max-pairs", type=int, default=100, help="Max pairs to analyze")
    scan_parser.add_argument("--export", choices=["json", "csv", "report"], help="Export format")
    scan_parser.add_argument("--yes", "-y", action="store_true", help="Skip cost confirmation prompt")

    # Monitor command
    monitor_parser = subparsers.add_parser("monitor", help="Continuous monitoring")
    monitor_parser.add_argument("--interval", type=int, default=5, help="Check interval in minutes")
    monitor_parser.add_argument("--max-pairs", type=int, default=50, help="Max pairs per analysis")
    monitor_parser.add_argument("--yes", "-y", action="store_true", help="Skip cost confirmation prompt")

    # Dashboard command
    dashboard_parser = subparsers.add_parser("dashboard", help="Run web dashboard")
    dashboard_parser.add_argument("--host", default="127.0.0.1", help="Dashboard host")
    dashboard_parser.add_argument("--port", type=int, default=8000, help="Dashboard port")

    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Display system stats")

    args = parser.parse_args()

    if args.command == "scan":
        asyncio.run(run_scan(args))
    elif args.command == "monitor":
        asyncio.run(run_monitor(args))
    elif args.command == "dashboard":
        run_server(args)
    elif args.command == "stats":
        async def show_stats():
            engine = ArbitrageEngine()
            await engine.initialize()
            await engine.get_stats()
            await engine.close()
        asyncio.run(show_stats())
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
