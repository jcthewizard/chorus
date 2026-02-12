"""Configuration settings for the Combinatorial Arbitrage Discovery Engine."""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Keys
    polyrouter_api_key: str = Field(default="", description="PolyRouter API key")
    anthropic_api_key: str = Field(default="", description="Anthropic API key for Claude")
    openai_api_key: str = Field(default="", description="OpenAI API key for embeddings")

    # PolyRouter settings
    polyrouter_base_url: str = Field(
        default="https://api-v2.polyrouter.io",
        description="PolyRouter API base URL"
    )
    polyrouter_rate_limit: int = Field(
        default=100,
        description="Requests per minute limit"
    )

    # Database settings
    database_path: str = Field(
        default="data/markets.db",
        description="Path to SQLite database"
    )

    # Scheduling settings
    fetch_interval_minutes: int = Field(
        default=5,
        description="How often to fetch market data"
    )

    # Clustering settings
    embedding_provider: str = Field(
        default="local",
        description="Embedding provider: 'local' (free, sentence-transformers) or 'openai'"
    )
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Embedding model: sentence-transformers model name or OpenAI model"
    )
    similarity_threshold: float = Field(
        default=0.7,
        description="Cosine similarity threshold for clustering"
    )

    # LLM settings
    claude_model: str = Field(
        default="claude-sonnet-4-20250514",
        description="Claude model for dependency detection"
    )
    confidence_threshold: float = Field(
        default=0.85,
        description="Minimum confidence for flagging dependencies"
    )

    # Cost safeguards
    max_llm_calls: int = Field(
        default=100,
        description="Maximum number of LLM calls per scan (prevents runaway costs)"
    )
    max_cost_usd: float = Field(
        default=1.0,
        description="Maximum estimated cost in USD before requiring confirmation"
    )
    cost_per_llm_call: float = Field(
        default=0.003,
        description="Estimated cost per LLM call in USD (for budgeting)"
    )

    # Validation settings
    min_liquidity: float = Field(
        default=1000.0,
        description="Minimum liquidity threshold in USD"
    )
    min_spread_violation: float = Field(
        default=0.05,
        description="Minimum price violation to flag (5 cents)"
    )

    # Platforms to monitor
    platforms: list[str] = Field(
        default=["polymarket", "kalshi", "manifold"],
        description="Prediction market platforms to monitor"
    )

    # Market filtering
    min_market_hours: int = Field(
        default=24,
        description="Minimum hours until market closes (filters out intraday/short-term markets)"
    )

    # Dashboard settings
    dashboard_host: str = Field(default="127.0.0.1", description="Dashboard host")
    dashboard_port: int = Field(default=8000, description="Dashboard port")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


# Global settings instance
settings = Settings()
