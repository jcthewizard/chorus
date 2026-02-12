# Combinatorial Arbitrage Discovery Engine

A discovery tool for identifying logical dependencies between prediction markets and detecting arbitrage opportunities using LLM reasoning.

## Overview

This engine uses Claude to find semantic and logical relationships between prediction markets that pure mathematical bots miss. Instead of looking for simple price mismatches, it identifies **combinatorial arbitrage** opportunities where:

- Market A is a **subset** of Market B (e.g., "49ers win Super Bowl" ⊂ "California team wins Super Bowl")
- Market A **implies** Market B (e.g., "Team wins semifinals" → "Team in finals")
- Markets are **mutually exclusive** (e.g., "BTC > $100K" XOR "BTC < $50K")

When these logical constraints are violated by current prices, arbitrage opportunities exist.

## Architecture

```
┌─────────────────────┐
│  Data Ingestion     │  Fetch markets from Polymarket, Kalshi, Manifold via PolyRouter
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Semantic Clustering│  Reduce N² pairs to ~1000 using embeddings
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  LLM Dependency     │  Claude analyzes pairs for logical dependencies
│  Detection          │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Constraint         │  Validate: P(B) >= P(A), P(A) + P(B) <= 1, etc.
│  Validation         │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Scoring & Alerts   │  Rank by violation size, confidence, liquidity
└─────────────────────┘
```

## Installation

```bash
# Clone the repository
cd chorus

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env
```

## Configuration

Edit `.env` with your API keys:

```bash
# Required
POLYROUTER_API_KEY=your_polyrouter_key      # Get from https://polyrouter.io
ANTHROPIC_API_KEY=your_anthropic_key        # For Claude dependency detection
OPENAI_API_KEY=your_openai_key              # For embeddings

# Optional
FETCH_INTERVAL_MINUTES=5
SIMILARITY_THRESHOLD=0.7
CONFIDENCE_THRESHOLD=0.85
MIN_LIQUIDITY=1000.0
MIN_SPREAD_VIOLATION=0.05
```

## Usage

### Run a Single Scan

```bash
# Fetch fresh data and analyze
python -m src.main scan --fetch --max-pairs 100

# Export results
python -m src.main scan --fetch --export json
python -m src.main scan --fetch --export report
```

### Continuous Monitoring

```bash
# Monitor every 5 minutes
python -m src.main monitor --interval 5

# More thorough analysis, less frequent
python -m src.main monitor --interval 15 --max-pairs 200
```

### Web Dashboard

```bash
# Start dashboard on localhost:8000
python -m src.main dashboard

# Custom host/port
python -m src.main dashboard --host 0.0.0.0 --port 3000
```

### View Stats

```bash
python -m src.main stats
```

## How It Works

### 1. Market Ingestion
The engine fetches active markets from multiple prediction market platforms via PolyRouter's unified API:
- Polymarket
- Kalshi
- Manifold
- And more

### 2. Semantic Clustering
To avoid the O(n²) problem of comparing all market pairs:
- Generate embeddings for each market title/description
- Cluster semantically similar markets
- Only analyze pairs within/across related clusters
- Reduces 124,750 pairs → ~500-1000 relevant pairs

### 3. LLM Dependency Detection
Claude analyzes each candidate pair to identify logical dependencies:

```python
# Example prompt
"Analyze if 'Will the 49ers win the Super Bowl?' logically constrains
'Will a California team win the Super Bowl?'"

# Claude's response
{
  "is_dependent": true,
  "dependency_type": "subset",
  "confidence": 0.95,
  "constraint": "P(B) >= P(A)",
  "reasoning": "The 49ers are a California team, so if they win, a California team wins."
}
```

### 4. Constraint Validation
The engine validates if current prices violate the identified constraints:
- If "49ers win" is priced at 15% but "California team wins" is at 12%, the constraint P(B) >= P(A) is violated
- Violation amount: $0.03 (3 cents)

### 5. Opportunity Scoring
Opportunities are scored based on:
- **Violation magnitude**: How much the constraint is broken
- **Confidence**: LLM confidence in the dependency
- **Liquidity**: Can we actually trade it?
- **Risk factors**: Cross-platform, oracle risk, etc.

## Important Limitations

Based on research analyzing $39.5M in prediction market arbitrage:

1. **62% of LLM-detected dependencies fail to generate profit** due to:
   - Liquidity asymmetry between markets
   - Execution timing risk (non-atomic trades)
   - Oracle divergence across platforms

2. **Combinatorial arbitrage is only 0.24% of total arbitrage profits**
   - Simple sum-price deviations (YES + NO ≠ $1) generate 99.76%
   - This tool is for discovery, not automated trading

3. **Use for manual trading decisions**
   - Review opportunities carefully
   - Consider liquidity and execution risk
   - Never automate execution without thorough backtesting

## Project Structure

```
chorus/
├── src/
│   ├── ingestion/
│   │   ├── polyrouter_client.py    # PolyRouter API wrapper
│   │   ├── market_cache.py         # SQLite caching
│   │   └── scheduler.py            # Periodic fetching
│   ├── reasoning/
│   │   ├── embeddings.py           # Embedding generation
│   │   ├── clustering.py           # Semantic clustering
│   │   └── detector.py             # Claude dependency detection
│   ├── validation/
│   │   ├── constraints.py          # Constraint solver
│   │   ├── liquidity.py            # Orderbook analysis
│   │   └── scorer.py               # Opportunity scoring
│   ├── output/
│   │   ├── alerts.py               # CLI alerts
│   │   ├── dashboard.py            # Web dashboard
│   │   └── export.py               # JSON/CSV export
│   └── main.py                     # Entry point
├── config/
│   └── settings.py                 # Configuration
├── data/
│   ├── markets.db                  # SQLite database
│   └── exports/                    # Exported reports
├── requirements.txt
└── README.md
```

## Example Output

```
┌─────────────────────────────────────────────────────────────────┐
│ 🚨 Arbitrage Opportunity Detected                               │
├─────────────────────────────────────────────────────────────────┤
│ Market A: polymarket_49ers_superbowl                            │
│ Market B: polymarket_california_superbowl                       │
│ Constraint: P(B) >= P(A)                                        │
│ Reasoning: 49ers are a California team (subset relationship)   │
│                                                                 │
│ Score: 72.5                                                     │
│ Type: subset                                                    │
│ Violation: $0.030                                               │
│ Confidence: 0.95                                                │
│ Max Profit Est: $150.00                                         │
│ Risks: Moderate liquidity: $5000                                │
└─────────────────────────────────────────────────────────────────┘
```

## References

- [Unravelling the Probabilistic Forest: Arbitrage in Prediction Markets](https://arxiv.org/abs/2508.03474) - IMDEA Networks research on prediction market arbitrage
- [PolyRouter API Documentation](https://docs.polyrouter.io)
- [Polymarket Gamma API](https://docs.polymarket.com)

## License

MIT
