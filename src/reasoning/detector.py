"""Claude-based dependency detection for prediction markets."""

import json
from typing import Optional, Any
from dataclasses import dataclass
from enum import Enum
from anthropic import AsyncAnthropic

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from config.settings import settings
from src.ingestion.polyrouter_client import Market
from src.reasoning.clustering import MarketPair


class DependencyType(str, Enum):
    """Types of logical dependencies between markets."""
    SUBSET = "subset"                      # A ⊂ B (e.g., 49ers win ⊂ California team wins)
    IMPLICATION = "implication"            # A → B (e.g., win semifinals → make finals)
    MUTUAL_EXCLUSION = "mutual_exclusion"  # A XOR B
    CONDITIONAL = "conditional"            # P(B|A) >= 0.80 (e.g., indoors → rain with 95%)
    INVERSE_CONDITIONAL = "inverse_conditional"  # P(not B|A) >= 0.80
    CORRELATED_BOUNDS = "correlated_bounds"  # Markets that must move together
    TEMPORAL = "temporal"                  # Legacy: time-based constraint
    NONE = "none"                          # No dependency


@dataclass
class DependencyResult:
    """Result of dependency analysis between two markets."""
    market_a_id: str
    market_b_id: str
    is_dependent: bool
    dependency_type: DependencyType
    confidence: float
    constraint: str
    reasoning: str
    raw_response: dict[str, Any]
    probability_factor: float = 1.0  # P(B|A) for conditional, 1.0 for strict
    current_violation: bool = False  # Whether current prices violate constraint

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "market_a_id": self.market_a_id,
            "market_b_id": self.market_b_id,
            "is_dependent": self.is_dependent,
            "dependency_type": self.dependency_type.value,
            "confidence": self.confidence,
            "probability_factor": self.probability_factor,
            "constraint": self.constraint,
            "reasoning": self.reasoning,
            "current_violation": self.current_violation,
        }


DEPENDENCY_SYSTEM_PROMPT = """You are an expert in probabilistic reasoning and prediction markets. Your task is to identify logical and probabilistic dependencies between prediction market questions.

A dependency exists when the resolution of one market mathematically constrains the possible resolution of another market. This includes both STRICT logical constraints and STRONG probabilistic relationships.

Types of dependencies to identify:

1. SUBSET: Market A's outcome is a subset of Market B's outcome
   - Example: "Will the 49ers win the Super Bowl?" (A) vs "Will a California team win the Super Bowl?" (B)
   - If 49ers win (A=true), then a California team wins (B=true)
   - Constraint: P(B) >= P(A)
   - Probability factor: 1.0 (certain)

2. IMPLICATION: If A is true, B must be true (but not vice versa)
   - Example: "Will Team X win the semifinals?" (A) vs "Will Team X be in the finals?" (B)
   - If A=true, then B=true (they made the finals by winning)
   - Constraint: P(B) >= P(A)
   - Probability factor: 1.0 (certain)

3. MUTUAL_EXCLUSION: A and B cannot both be true
   - Example: "Will Bitcoin be above $100K on Dec 31?" (A) vs "Will Bitcoin be below $50K on Dec 31?" (B)
   - A and B cannot both be true
   - Constraint: P(A) + P(B) <= 1
   - Probability factor: 1.0 (certain)

4. CONDITIONAL: If A is true, B is very likely true (>= 80% probability)
   - Example: "Will UW graduation be moved indoors?" (A) vs "Will it rain in Seattle tomorrow?" (B)
   - If A=true (indoors), there's ~95% chance B=true (rain caused it)
   - Constraint: P(B) >= P(A) * 0.95
   - Probability factor: 0.95 (the conditional probability P(B|A))

   Another example: "Will the Fed raise rates?" (A) vs "Will mortgage rates increase?" (B)
   - If A=true, there's ~90% chance B=true
   - Constraint: P(B) >= P(A) * 0.90
   - Probability factor: 0.90

5. INVERSE_CONDITIONAL: If A is true, B is very likely false (>= 80% probability)
   - Example: "Will there be a ceasefire?" (A) vs "Will there be a major offensive?" (B)
   - If A=true (ceasefire), there's ~90% chance B=false
   - Constraint: P(B) <= 1 - P(A) * 0.90
   - Probability factor: 0.90 (probability that B is false given A)

6. CORRELATED_BOUNDS: Markets that must move together within bounds
   - Example: "GDP growth > 3%?" (A) vs "Unemployment < 4%?" (B)
   - Strong historical correlation means they can't diverge too much
   - Constraint: |P(A) - P(B)| <= 0.30 (they shouldn't be more than 30% apart)
   - Probability factor: correlation strength

IMPORTANT: For CONDITIONAL and INVERSE_CONDITIONAL types, estimate the probability factor (how likely is B given A). Only flag if the probability factor is >= 0.80.

NOT a dependency (reject these):
- Weak correlations (< 80% conditional probability)
- Similar topics but independent outcomes
- Markets that COULD influence each other but the link is speculative

Flag dependencies where there's a clear logical or strong probabilistic link. Include your estimated probability factor in the constraint."""


DEPENDENCY_USER_PROMPT = """Analyze these two prediction markets for logical or probabilistic dependencies:

**Market A:**
- Title: {market_a_title}
- Description: {market_a_description}
- Platform: {market_a_platform}
- Current YES Price: ${market_a_price:.2f} (i.e., {market_a_pct:.0f}% probability)

**Market B:**
- Title: {market_b_title}
- Description: {market_b_description}
- Platform: {market_b_platform}
- Current YES Price: ${market_b_price:.2f} (i.e., {market_b_pct:.0f}% probability)

Analyze whether the resolution of Market A constrains Market B (or vice versa). Consider:
1. Strict logical constraints (if A then definitely B)
2. Strong probabilistic constraints (if A then B with >= 80% probability)
3. Mutual exclusion or bounds

Respond with ONLY a JSON object in this exact format:
{{
  "is_dependent": true/false,
  "dependency_type": "subset" | "implication" | "mutual_exclusion" | "conditional" | "inverse_conditional" | "correlated_bounds" | "none",
  "confidence": 0.0-1.0,
  "probability_factor": 0.0-1.0,
  "constraint": "mathematical constraint, e.g., P(B) >= P(A) * 0.95 or P(A) + P(B) <= 1",
  "direction": "a_to_b" | "b_to_a" | "bidirectional",
  "reasoning": "Brief explanation of why this dependency exists and your probability estimate",
  "current_violation": true/false,
  "violation_explanation": "If violated, explain how the current prices violate the constraint"
}}

For probability_factor:
- Use 1.0 for certain implications (subset, strict implication, mutual exclusion)
- Use your estimated P(B|A) for conditional dependencies (must be >= 0.80 to flag)
- Use correlation strength for correlated_bounds

Example: If "graduation indoors" (60%) implies "rain" with 95% probability, but "rain" is only at 20%:
- constraint: "P(rain) >= P(indoors) * 0.95"
- probability_factor: 0.95
- current_violation: true (20% < 60% * 0.95 = 57%)"""


class DependencyDetector:
    """
    Use Claude to detect logical dependencies between prediction markets.

    This is the core "Relationship Extraction Engine" that identifies
    semantic and logical relationships that pure math bots miss.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.api_key = api_key or settings.anthropic_api_key
        self.model = model or settings.claude_model
        self._client: Optional[AsyncAnthropic] = None

    def _get_client(self) -> AsyncAnthropic:
        """Get or create the Anthropic client."""
        if self._client is None:
            self._client = AsyncAnthropic(
                api_key=self.api_key,
                timeout=60.0,  # 60 second timeout per request
            )
        return self._client

    def _get_yes_price(self, market: Market) -> float:
        """Extract YES price from market data."""
        prices = market.current_prices
        if not prices:
            return 0.5  # Default to 50% if no price

        # Try common keys
        for key in ["yes", "Yes", "YES", "true", "True"]:
            if key in prices:
                price = prices[key]
                if isinstance(price, dict):
                    return price.get("price", 0.5)
                return price

        # If only one outcome, return its price
        if len(prices) == 1:
            return list(prices.values())[0]

        return 0.5

    async def analyze_pair(
        self,
        market_a: Market,
        market_b: Market,
    ) -> DependencyResult:
        """
        Analyze a pair of markets for logical dependencies.

        Args:
            market_a: First market
            market_b: Second market

        Returns:
            DependencyResult with analysis
        """
        client = self._get_client()

        # Prepare prompt
        price_a = self._get_yes_price(market_a)
        price_b = self._get_yes_price(market_b)

        user_prompt = DEPENDENCY_USER_PROMPT.format(
            market_a_title=market_a.title,
            market_a_description=market_a.description or "No description",
            market_a_platform=market_a.platform,
            market_a_price=price_a,
            market_a_pct=price_a * 100,
            market_b_title=market_b.title,
            market_b_description=market_b.description or "No description",
            market_b_platform=market_b.platform,
            market_b_price=price_b,
            market_b_pct=price_b * 100,
        )

        # Call Claude
        try:
            response = await client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=DEPENDENCY_SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": user_prompt}
                ],
            )
        except Exception as api_error:
            print(f"  [API ERROR] {type(api_error).__name__}: {api_error}", flush=True)
            return DependencyResult(
                market_a_id=market_a.id,
                market_b_id=market_b.id,
                is_dependent=False,
                dependency_type=DependencyType.NONE,
                confidence=0.0,
                constraint="",
                reasoning=f"API error: {str(api_error)}",
                raw_response={"error": str(api_error)},
            )

        # Parse response
        response_text = response.content[0].text

        try:
            # Extract JSON from response
            # Handle case where Claude adds markdown code blocks
            if "```json" in response_text:
                json_start = response_text.find("```json") + 7
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()
            elif "```" in response_text:
                json_start = response_text.find("```") + 3
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()

            result_data = json.loads(response_text)

            # Handle dependency type - map temporal to conditional for backwards compat
            dep_type_str = result_data.get("dependency_type", "none")
            if dep_type_str == "temporal":
                dep_type_str = "conditional"  # Legacy mapping

            try:
                dep_type = DependencyType(dep_type_str)
            except ValueError:
                dep_type = DependencyType.NONE

            return DependencyResult(
                market_a_id=market_a.id,
                market_b_id=market_b.id,
                is_dependent=result_data.get("is_dependent", False),
                dependency_type=dep_type,
                confidence=float(result_data.get("confidence", 0.0)),
                probability_factor=float(result_data.get("probability_factor", 1.0)),
                constraint=result_data.get("constraint", ""),
                reasoning=result_data.get("reasoning", ""),
                current_violation=result_data.get("current_violation", False),
                raw_response=result_data,
            )

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            # Return a "no dependency" result on parse error
            return DependencyResult(
                market_a_id=market_a.id,
                market_b_id=market_b.id,
                is_dependent=False,
                dependency_type=DependencyType.NONE,
                confidence=0.0,
                constraint="",
                reasoning=f"Parse error: {str(e)}. Response: {response_text[:200]}",
                raw_response={"error": str(e), "raw": response_text},
            )

    async def analyze_pairs(
        self,
        pairs: list[MarketPair],
        min_confidence: Optional[float] = None,
    ) -> list[DependencyResult]:
        """
        Analyze multiple market pairs for dependencies.

        Args:
            pairs: List of MarketPair objects to analyze
            min_confidence: Minimum confidence to include in results

        Returns:
            List of DependencyResult objects
        """
        min_confidence = min_confidence or settings.confidence_threshold
        results = []

        for i, pair in enumerate(pairs):
            print(f"Analyzing pair {i+1}/{len(pairs)}: {pair.market_a.title[:30]}... vs {pair.market_b.title[:30]}...", flush=True)

            result = await self.analyze_pair(pair.market_a, pair.market_b)

            # Filter by confidence
            if result.is_dependent and result.confidence >= min_confidence:
                results.append(result)
                print(f"  -> DEPENDENCY FOUND: {result.dependency_type.value} (confidence: {result.confidence:.2f})", flush=True)
            else:
                print(f"  -> No dependency (confidence: {result.confidence:.2f})", flush=True)

        return results

    async def batch_analyze(
        self,
        pairs: list[MarketPair],
        batch_size: int = 5,
    ) -> list[DependencyResult]:
        """
        Analyze pairs in batches with rate limiting.

        Args:
            pairs: List of MarketPair objects
            batch_size: Number of concurrent analyses

        Returns:
            List of DependencyResult objects
        """
        import asyncio

        results = []

        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]

            # Analyze batch concurrently
            batch_tasks = [
                self.analyze_pair(pair.market_a, pair.market_b)
                for pair in batch
            ]

            batch_results = await asyncio.gather(*batch_tasks)
            results.extend(batch_results)

            # Small delay between batches
            if i + batch_size < len(pairs):
                await asyncio.sleep(1.0)

        return results


# Pre-defined dependency patterns for quick matching
KNOWN_PATTERNS = [
    {
        "pattern": "team wins championship",
        "related": "region/conference team wins",
        "type": DependencyType.SUBSET,
        "probability_factor": 1.0,
        "example": ("49ers win Super Bowl", "NFC team wins Super Bowl"),
    },
    {
        "pattern": "wins round N",
        "related": "advances to round N+1",
        "type": DependencyType.IMPLICATION,
        "probability_factor": 1.0,
        "example": ("Team X wins semifinals", "Team X in finals"),
    },
    {
        "pattern": "price above X",
        "related": "price below Y where Y < X",
        "type": DependencyType.MUTUAL_EXCLUSION,
        "probability_factor": 1.0,
        "example": ("BTC > $100K", "BTC < $50K"),
    },
    {
        "pattern": "candidate wins state",
        "related": "candidate wins presidency",
        "type": DependencyType.IMPLICATION,
        "probability_factor": 1.0,
        "example": ("Candidate wins California", "Candidate wins presidency"),
    },
    {
        "pattern": "event moved indoors",
        "related": "bad weather",
        "type": DependencyType.CONDITIONAL,
        "probability_factor": 0.95,
        "example": ("Graduation moved indoors", "Rain in Seattle"),
    },
    {
        "pattern": "fed raises rates",
        "related": "mortgage rates increase",
        "type": DependencyType.CONDITIONAL,
        "probability_factor": 0.90,
        "example": ("Fed raises rates", "Mortgage rates > X%"),
    },
    {
        "pattern": "ceasefire",
        "related": "major offensive",
        "type": DependencyType.INVERSE_CONDITIONAL,
        "probability_factor": 0.90,
        "example": ("Ceasefire signed", "Major offensive launched"),
    },
    {
        "pattern": "recession declared",
        "related": "stock market crash",
        "type": DependencyType.CONDITIONAL,
        "probability_factor": 0.85,
        "example": ("Recession declared", "S&P 500 down > 20%"),
    },
]
