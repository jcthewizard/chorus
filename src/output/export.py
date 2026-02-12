"""Export functionality for saving opportunities and analysis."""

import json
import csv
from datetime import datetime
from pathlib import Path
from typing import Optional, Any

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from src.validation.scorer import ScoredOpportunity
from src.reasoning.detector import DependencyResult


class ExportManager:
    """
    Export opportunities and analysis results to various formats.
    """

    def __init__(self, output_dir: str = "data/exports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _generate_filename(self, prefix: str, extension: str) -> Path:
        """Generate a timestamped filename."""
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        return self.output_dir / f"{prefix}_{timestamp}.{extension}"

    def export_opportunities_json(
        self,
        opportunities: list[ScoredOpportunity],
        filename: Optional[str] = None,
    ) -> Path:
        """
        Export opportunities to JSON format.

        Args:
            opportunities: List of scored opportunities
            filename: Optional custom filename

        Returns:
            Path to the created file
        """
        if filename:
            path = self.output_dir / filename
        else:
            path = self._generate_filename("opportunities", "json")

        data = {
            "exported_at": datetime.utcnow().isoformat(),
            "count": len(opportunities),
            "opportunities": [opp.to_dict() for opp in opportunities],
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)

        return path

    def export_opportunities_csv(
        self,
        opportunities: list[ScoredOpportunity],
        filename: Optional[str] = None,
    ) -> Path:
        """
        Export opportunities to CSV format.

        Args:
            opportunities: List of scored opportunities
            filename: Optional custom filename

        Returns:
            Path to the created file
        """
        if filename:
            path = self.output_dir / filename
        else:
            path = self._generate_filename("opportunities", "csv")

        if not opportunities:
            # Create empty file with headers
            fieldnames = [
                "score", "market_a_id", "market_b_id", "dependency_type",
                "confidence", "constraint", "violation_amount", "price_a",
                "price_b", "max_profit_estimate", "risk_factors", "reasoning"
            ]
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
            return path

        # Flatten opportunities for CSV
        rows = []
        for opp in opportunities:
            rows.append({
                "score": opp.score,
                "market_a_id": opp.dependency.market_a_id,
                "market_b_id": opp.dependency.market_b_id,
                "dependency_type": opp.dependency.dependency_type.value,
                "confidence": opp.dependency.confidence,
                "constraint": opp.dependency.constraint,
                "violation_amount": opp.constraint_check.violation_amount,
                "price_a": opp.constraint_check.price_a,
                "price_b": opp.constraint_check.price_b,
                "max_profit_estimate": opp.max_profit_estimate,
                "risk_factors": "; ".join(opp.risk_factors),
                "reasoning": opp.dependency.reasoning,
            })

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        return path

    def export_dependencies_json(
        self,
        dependencies: list[DependencyResult],
        filename: Optional[str] = None,
    ) -> Path:
        """
        Export detected dependencies to JSON.

        Args:
            dependencies: List of dependency results
            filename: Optional custom filename

        Returns:
            Path to the created file
        """
        if filename:
            path = self.output_dir / filename
        else:
            path = self._generate_filename("dependencies", "json")

        data = {
            "exported_at": datetime.utcnow().isoformat(),
            "count": len(dependencies),
            "dependencies": [dep.to_dict() for dep in dependencies],
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)

        return path

    def export_analysis_report(
        self,
        opportunities: list[ScoredOpportunity],
        stats: dict[str, Any],
        filename: Optional[str] = None,
    ) -> Path:
        """
        Export a full analysis report as markdown.

        Args:
            opportunities: List of scored opportunities
            stats: System statistics
            filename: Optional custom filename

        Returns:
            Path to the created file
        """
        if filename:
            path = self.output_dir / filename
        else:
            path = self._generate_filename("report", "md")

        lines = [
            "# Combinatorial Arbitrage Analysis Report",
            "",
            f"**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC",
            "",
            "## Summary Statistics",
            "",
        ]

        # Add stats
        for key, value in stats.items():
            if isinstance(value, dict):
                lines.append(f"### {key.replace('_', ' ').title()}")
                for k, v in value.items():
                    lines.append(f"- **{k}:** {v}")
            else:
                lines.append(f"- **{key.replace('_', ' ').title()}:** {value}")

        lines.extend(["", "## Detected Opportunities", ""])

        if not opportunities:
            lines.append("*No opportunities detected in this scan.*")
        else:
            for i, opp in enumerate(opportunities, 1):
                lines.extend([
                    f"### Opportunity {i}",
                    "",
                    f"**Score:** {opp.score:.1f}",
                    f"**Type:** {opp.dependency.dependency_type.value}",
                    f"**Confidence:** {opp.dependency.confidence:.2f}",
                    "",
                    f"**Market A:** `{opp.dependency.market_a_id}`",
                    f"**Market B:** `{opp.dependency.market_b_id}`",
                    "",
                    f"**Constraint:** `{opp.dependency.constraint}`",
                    f"**Violation Amount:** ${opp.constraint_check.violation_amount:.4f}",
                    "",
                    f"**Prices:**",
                    f"- Market A: ${opp.constraint_check.price_a:.4f}",
                    f"- Market B: ${opp.constraint_check.price_b:.4f}",
                    "",
                    f"**Max Profit Estimate:** ${opp.max_profit_estimate:.2f}",
                    "",
                ])

                if opp.risk_factors:
                    lines.append("**Risk Factors:**")
                    for risk in opp.risk_factors:
                        lines.append(f"- {risk}")
                    lines.append("")

                lines.extend([
                    "**Reasoning:**",
                    f"> {opp.dependency.reasoning}",
                    "",
                    "---",
                    "",
                ])

        with open(path, "w") as f:
            f.write("\n".join(lines))

        return path

    def load_opportunities(self, filepath: str) -> list[dict[str, Any]]:
        """
        Load opportunities from a JSON file.

        Args:
            filepath: Path to the JSON file

        Returns:
            List of opportunity dictionaries
        """
        with open(filepath, "r") as f:
            data = json.load(f)

        return data.get("opportunities", [])
