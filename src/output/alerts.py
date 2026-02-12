"""Alert system for notifying about detected opportunities."""

from datetime import datetime
from typing import Optional, Callable, Any
from dataclasses import dataclass, field
from enum import Enum

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from src.validation.scorer import ScoredOpportunity


class AlertLevel(str, Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Alert:
    """An alert notification."""
    level: AlertLevel
    title: str
    message: str
    opportunity: Optional[ScoredOpportunity] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


class AlertSystem:
    """
    CLI-based alert system for displaying opportunities.

    Uses rich library for beautiful terminal output.
    """

    def __init__(self):
        self.console = Console()
        self._callbacks: list[Callable[[Alert], None]] = []
        self._history: list[Alert] = []
        self._max_history = 100

    def on_alert(self, callback: Callable[[Alert], None]) -> None:
        """Register a callback for new alerts."""
        self._callbacks.append(callback)

    def _get_level_style(self, level: AlertLevel) -> tuple[str, str]:
        """Get color and emoji for alert level."""
        styles = {
            AlertLevel.INFO: ("blue", "ℹ️"),
            AlertLevel.WARNING: ("yellow", "⚠️"),
            AlertLevel.HIGH: ("orange1", "🔥"),
            AlertLevel.CRITICAL: ("red bold", "🚨"),
        }
        return styles.get(level, ("white", "•"))

    def alert(
        self,
        level: AlertLevel,
        title: str,
        message: str,
        opportunity: Optional[ScoredOpportunity] = None,
        **metadata,
    ) -> Alert:
        """
        Create and display an alert.

        Args:
            level: Alert severity level
            title: Alert title
            message: Alert message
            opportunity: Related opportunity (optional)
            **metadata: Additional metadata

        Returns:
            The created Alert object
        """
        alert = Alert(
            level=level,
            title=title,
            message=message,
            opportunity=opportunity,
            metadata=metadata,
        )

        # Store in history
        self._history.append(alert)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

        # Display
        self._display_alert(alert)

        # Call callbacks
        for callback in self._callbacks:
            try:
                callback(alert)
            except Exception as e:
                self.console.print(f"[red]Callback error: {e}[/red]")

        return alert

    def _display_alert(self, alert: Alert) -> None:
        """Display an alert to the console."""
        color, emoji = self._get_level_style(alert.level)

        # Build title
        title_text = f"{emoji} [{color}]{alert.title}[/{color}]"

        # Build content
        content_lines = [alert.message]

        if alert.opportunity:
            opp = alert.opportunity
            content_lines.extend([
                "",
                f"[bold]Score:[/bold] {opp.score:.1f}",
                f"[bold]Type:[/bold] {opp.dependency.dependency_type.value}",
                f"[bold]Violation:[/bold] ${opp.constraint_check.violation_amount:.3f}",
                f"[bold]Confidence:[/bold] {opp.dependency.confidence:.2f}",
                f"[bold]Max Profit Est:[/bold] ${opp.max_profit_estimate:.2f}",
            ])

            if opp.risk_factors:
                content_lines.append(f"[bold]Risks:[/bold] {', '.join(opp.risk_factors)}")

        content = "\n".join(content_lines)

        # Display panel
        panel = Panel(
            content,
            title=title_text,
            subtitle=f"[dim]{alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')}[/dim]",
            border_style=color,
        )

        self.console.print(panel)
        self.console.print()

    def alert_opportunity(self, opportunity: ScoredOpportunity) -> Alert:
        """
        Create an alert for a detected opportunity.

        Automatically determines alert level based on score.
        """
        # Determine level based on score
        if opportunity.score >= 70:
            level = AlertLevel.CRITICAL
        elif opportunity.score >= 50:
            level = AlertLevel.HIGH
        elif opportunity.score >= 30:
            level = AlertLevel.WARNING
        else:
            level = AlertLevel.INFO

        title = f"Arbitrage Opportunity Detected"

        # Build message
        dep = opportunity.dependency
        message = (
            f"Market A: {dep.market_a_id}\n"
            f"Market B: {dep.market_b_id}\n"
            f"Constraint: {dep.constraint}\n"
            f"Reasoning: {dep.reasoning}"
        )

        return self.alert(level, title, message, opportunity)

    def display_opportunities_table(
        self,
        opportunities: list[ScoredOpportunity],
        title: str = "Detected Opportunities",
    ) -> None:
        """Display a table of opportunities."""
        if not opportunities:
            self.console.print("[dim]No opportunities to display[/dim]")
            return

        table = Table(title=title, show_header=True, header_style="bold cyan")

        table.add_column("Score", justify="right", style="bold")
        table.add_column("Type", style="magenta")
        table.add_column("Violation", justify="right")
        table.add_column("Confidence", justify="right")
        table.add_column("Max Profit", justify="right", style="green")
        table.add_column("Risks", style="yellow")

        for opp in opportunities:
            # Color code score
            score = opp.score
            if score >= 70:
                score_style = "red bold"
            elif score >= 50:
                score_style = "orange1"
            elif score >= 30:
                score_style = "yellow"
            else:
                score_style = "white"

            table.add_row(
                Text(f"{score:.1f}", style=score_style),
                opp.dependency.dependency_type.value,
                f"${opp.constraint_check.violation_amount:.3f}",
                f"{opp.dependency.confidence:.2f}",
                f"${opp.max_profit_estimate:.2f}",
                ", ".join(opp.risk_factors) if opp.risk_factors else "-",
            )

        self.console.print(table)
        self.console.print()

    def display_status(
        self,
        stats: dict[str, Any],
        title: str = "System Status",
    ) -> None:
        """Display system status information."""
        table = Table(title=title, show_header=False, box=None)

        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        for key, value in stats.items():
            if isinstance(value, float):
                value_str = f"{value:.2f}"
            elif isinstance(value, dict):
                value_str = ", ".join(f"{k}: {v}" for k, v in value.items())
            else:
                value_str = str(value)

            table.add_row(key.replace("_", " ").title(), value_str)

        self.console.print(table)
        self.console.print()

    def info(self, message: str) -> None:
        """Display an info message."""
        self.console.print(f"[blue]ℹ️ {message}[/blue]")

    def success(self, message: str) -> None:
        """Display a success message."""
        self.console.print(f"[green]✓ {message}[/green]")

    def warning(self, message: str) -> None:
        """Display a warning message."""
        self.console.print(f"[yellow]⚠️ {message}[/yellow]")

    def error(self, message: str) -> None:
        """Display an error message."""
        self.console.print(f"[red]✗ {message}[/red]")

    def get_history(
        self,
        level: Optional[AlertLevel] = None,
        limit: int = 10,
    ) -> list[Alert]:
        """Get alert history, optionally filtered by level."""
        history = self._history

        if level:
            history = [a for a in history if a.level == level]

        return history[-limit:]
