"""Tests for semantic clustering."""

import pytest
import numpy as np

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")

from src.reasoning.embeddings import EmbeddingGenerator
from src.reasoning.clustering import SemanticClusterer, MarketPair
from src.ingestion.polyrouter_client import Market


class TestEmbeddingGenerator:
    """Tests for embedding utilities."""

    def test_cosine_similarity_identical(self):
        """Identical vectors should have similarity 1.0."""
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.0, 2.0, 3.0])

        sim = EmbeddingGenerator.cosine_similarity(a, b)
        assert abs(sim - 1.0) < 0.001

    def test_cosine_similarity_orthogonal(self):
        """Orthogonal vectors should have similarity 0.0."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])

        sim = EmbeddingGenerator.cosine_similarity(a, b)
        assert abs(sim) < 0.001

    def test_cosine_similarity_opposite(self):
        """Opposite vectors should have similarity -1.0."""
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([-1.0, -2.0, -3.0])

        sim = EmbeddingGenerator.cosine_similarity(a, b)
        assert abs(sim - (-1.0)) < 0.001

    def test_batch_cosine_similarity(self):
        """Test batch similarity computation."""
        embeddings = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],  # Same as first
        ])

        sim_matrix = EmbeddingGenerator.batch_cosine_similarity(embeddings)

        assert sim_matrix.shape == (3, 3)
        assert abs(sim_matrix[0, 0] - 1.0) < 0.001  # Self similarity
        assert abs(sim_matrix[0, 1]) < 0.001  # Orthogonal
        assert abs(sim_matrix[0, 2] - 1.0) < 0.001  # Identical


class TestSemanticClusterer:
    """Tests for semantic clustering."""

    def setup_method(self):
        self.clusterer = SemanticClusterer(similarity_threshold=0.7)

        # Add some mock embeddings directly
        self.market_a = Market(
            id="market_a",
            platform="test",
            title="Will the 49ers win the Super Bowl?",
        )
        self.market_b = Market(
            id="market_b",
            platform="test",
            title="Will a California team win the Super Bowl?",
        )
        self.market_c = Market(
            id="market_c",
            platform="test",
            title="Will Bitcoin reach $100K?",
        )

        # Mock embeddings (in reality these come from OpenAI)
        self.clusterer._embeddings = {
            "market_a": np.array([0.9, 0.1, 0.0]),  # Similar to B
            "market_b": np.array([0.85, 0.15, 0.0]),  # Similar to A
            "market_c": np.array([0.0, 0.1, 0.9]),  # Different topic
        }
        self.clusterer._markets = {
            "market_a": self.market_a,
            "market_b": self.market_b,
            "market_c": self.market_c,
        }

    def test_get_similar_pairs_finds_related(self):
        """Should find similar pairs A-B but not A-C or B-C."""
        pairs = self.clusterer.get_similar_pairs(min_similarity=0.7)

        # A and B should be paired (similar topics)
        pair_ids = [(p.market_a.id, p.market_b.id) for p in pairs]

        assert any(
            (a == "market_a" and b == "market_b") or
            (a == "market_b" and b == "market_a")
            for a, b in pair_ids
        )

        # C should not be paired with A or B (different topic)
        assert not any(
            "market_c" in (a, b)
            for a, b in pair_ids
        )

    def test_get_similar_pairs_respects_threshold(self):
        """Higher threshold should return fewer pairs."""
        low_threshold_pairs = self.clusterer.get_similar_pairs(min_similarity=0.5)
        high_threshold_pairs = self.clusterer.get_similar_pairs(min_similarity=0.95)

        assert len(high_threshold_pairs) <= len(low_threshold_pairs)

    def test_clear_cache(self):
        """Cache clearing should remove all data."""
        assert self.clusterer.cached_market_count > 0

        self.clusterer.clear_cache()

        assert self.clusterer.cached_market_count == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
