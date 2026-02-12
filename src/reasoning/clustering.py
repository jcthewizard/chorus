"""Semantic clustering to reduce the number of market pairs sent to LLM."""

from typing import Optional
from dataclasses import dataclass, field
import numpy as np
from sklearn.cluster import AgglomerativeClustering

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from config.settings import settings
from src.ingestion.polyrouter_client import Market
from src.reasoning.embeddings import EmbeddingGenerator


@dataclass
class MarketPair:
    """A pair of potentially related markets."""
    market_a: Market
    market_b: Market
    similarity: float
    embedding_a: Optional[np.ndarray] = None
    embedding_b: Optional[np.ndarray] = None


@dataclass
class Cluster:
    """A cluster of semantically similar markets."""
    cluster_id: int
    markets: list[Market] = field(default_factory=list)
    centroid: Optional[np.ndarray] = None


class SemanticClusterer:
    """
    Cluster markets by semantic similarity to reduce LLM API calls.

    Instead of comparing all N^2 market pairs with the LLM,
    we first cluster semantically similar markets and only
    send pairs within or across related clusters for analysis.

    This can reduce costs by 100x while maintaining accuracy.
    """

    def __init__(
        self,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        similarity_threshold: Optional[float] = None,
    ):
        self.embedding_generator = embedding_generator or EmbeddingGenerator()
        self.similarity_threshold = similarity_threshold or settings.similarity_threshold
        self._embeddings: dict[str, np.ndarray] = {}
        self._markets: dict[str, Market] = {}

    async def compute_embeddings(self, markets: list[Market]) -> None:
        """
        Compute and cache embeddings for markets.

        Args:
            markets: List of markets to embed
        """
        # Filter out already computed
        new_markets = [m for m in markets if m.id not in self._embeddings]

        if not new_markets:
            return

        # Generate embeddings
        new_embeddings = await self.embedding_generator.embed_markets(new_markets)

        # Cache results
        self._embeddings.update(new_embeddings)
        for m in new_markets:
            self._markets[m.id] = m

    def get_similar_pairs(
        self,
        markets: Optional[list[Market]] = None,
        min_similarity: Optional[float] = None,
        max_pairs: int = 1000,
    ) -> list[MarketPair]:
        """
        Find pairs of markets that exceed the similarity threshold.

        Args:
            markets: Markets to compare (uses cached if None)
            min_similarity: Minimum similarity threshold
            max_pairs: Maximum number of pairs to return

        Returns:
            List of MarketPair objects sorted by similarity
        """
        min_similarity = min_similarity or self.similarity_threshold

        # Get market IDs and embeddings
        if markets:
            market_ids = [m.id for m in markets if m.id in self._embeddings]
        else:
            market_ids = list(self._embeddings.keys())

        if len(market_ids) < 2:
            return []

        # Get embeddings as matrix
        embeddings = np.array([self._embeddings[mid] for mid in market_ids])

        # Compute similarity matrix
        similarity_matrix = EmbeddingGenerator.batch_cosine_similarity(embeddings)

        # Find pairs above threshold
        pairs = []
        n = len(market_ids)

        for i in range(n):
            for j in range(i + 1, n):
                sim = similarity_matrix[i, j]
                if sim >= min_similarity:
                    market_a = self._markets[market_ids[i]]
                    market_b = self._markets[market_ids[j]]

                    pairs.append(MarketPair(
                        market_a=market_a,
                        market_b=market_b,
                        similarity=float(sim),
                        embedding_a=self._embeddings[market_ids[i]],
                        embedding_b=self._embeddings[market_ids[j]],
                    ))

        # Sort by similarity and limit
        pairs.sort(key=lambda p: p.similarity, reverse=True)
        return pairs[:max_pairs]

    def cluster_markets(
        self,
        n_clusters: Optional[int] = None,
        distance_threshold: float = 0.3,
    ) -> list[Cluster]:
        """
        Cluster markets using hierarchical clustering.

        Args:
            n_clusters: Number of clusters (auto if None)
            distance_threshold: Distance threshold for auto clustering

        Returns:
            List of Cluster objects
        """
        if len(self._embeddings) < 2:
            return []

        market_ids = list(self._embeddings.keys())
        embeddings = np.array([self._embeddings[mid] for mid in market_ids])

        # Use agglomerative clustering
        if n_clusters:
            clustering = AgglomerativeClustering(
                n_clusters=n_clusters,
                metric="cosine",
                linkage="average",
            )
        else:
            clustering = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=distance_threshold,
                metric="cosine",
                linkage="average",
            )

        labels = clustering.fit_predict(embeddings)

        # Group markets by cluster
        clusters_dict: dict[int, Cluster] = {}

        for mid, label in zip(market_ids, labels):
            if label not in clusters_dict:
                clusters_dict[label] = Cluster(cluster_id=label)
            clusters_dict[label].markets.append(self._markets[mid])

        # Compute centroids
        for label, cluster in clusters_dict.items():
            cluster_embeddings = [self._embeddings[m.id] for m in cluster.markets]
            cluster.centroid = np.mean(cluster_embeddings, axis=0)

        return list(clusters_dict.values())

    def get_cross_cluster_pairs(
        self,
        clusters: list[Cluster],
        min_similarity: Optional[float] = None,
        max_pairs_per_cluster: int = 10,
    ) -> list[MarketPair]:
        """
        Find similar pairs across different clusters.

        This catches relationships that span topic boundaries,
        like "49ers win Super Bowl" and "California team wins".

        Args:
            clusters: List of clusters to compare
            min_similarity: Minimum similarity threshold
            max_pairs_per_cluster: Max pairs to return per cluster pair

        Returns:
            List of MarketPair objects
        """
        min_similarity = min_similarity or (self.similarity_threshold - 0.1)
        pairs = []

        for i, cluster_a in enumerate(clusters):
            for j, cluster_b in enumerate(clusters):
                if i >= j:
                    continue

                # Find similar markets across clusters
                cluster_pairs = []

                for market_a in cluster_a.markets:
                    for market_b in cluster_b.markets:
                        if market_a.id not in self._embeddings or market_b.id not in self._embeddings:
                            continue

                        sim = EmbeddingGenerator.cosine_similarity(
                            self._embeddings[market_a.id],
                            self._embeddings[market_b.id],
                        )

                        if sim >= min_similarity:
                            cluster_pairs.append(MarketPair(
                                market_a=market_a,
                                market_b=market_b,
                                similarity=sim,
                            ))

                # Take top pairs from this cluster combination
                cluster_pairs.sort(key=lambda p: p.similarity, reverse=True)
                pairs.extend(cluster_pairs[:max_pairs_per_cluster])

        return pairs

    def get_candidate_pairs(
        self,
        markets: list[Market],
        max_total_pairs: int = 500,
    ) -> list[MarketPair]:
        """
        Get candidate market pairs for dependency analysis.

        This is the main entry point that combines:
        1. High-similarity pairs within clusters
        2. Cross-cluster pairs that might have hidden dependencies

        Args:
            markets: List of markets to analyze
            max_total_pairs: Maximum total pairs to return

        Returns:
            List of MarketPair objects ready for LLM analysis
        """
        # Ensure embeddings are computed
        # Note: This should be called after compute_embeddings

        # Get within-cluster similar pairs
        within_pairs = self.get_similar_pairs(
            markets=markets,
            max_pairs=max_total_pairs // 2,
        )

        # Get clusters
        clusters = self.cluster_markets()

        # Get cross-cluster pairs
        cross_pairs = self.get_cross_cluster_pairs(
            clusters=clusters,
            max_pairs_per_cluster=5,
        )

        # Combine and deduplicate
        seen = set()
        all_pairs = []

        for pair in within_pairs + cross_pairs:
            pair_key = tuple(sorted([pair.market_a.id, pair.market_b.id]))
            if pair_key not in seen:
                seen.add(pair_key)
                all_pairs.append(pair)

        # Sort by similarity and return
        all_pairs.sort(key=lambda p: p.similarity, reverse=True)
        return all_pairs[:max_total_pairs]

    def clear_cache(self) -> None:
        """Clear cached embeddings and markets."""
        self._embeddings.clear()
        self._markets.clear()

    @property
    def cached_market_count(self) -> int:
        """Number of markets with cached embeddings."""
        return len(self._embeddings)
