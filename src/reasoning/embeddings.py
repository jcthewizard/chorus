"""Embedding generation for semantic similarity comparison."""

import asyncio
from typing import Optional
import numpy as np

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from config.settings import settings
from src.ingestion.polyrouter_client import Market


class EmbeddingGenerator:
    """
    Generate embeddings for market titles and descriptions.

    Supports two providers:
    - 'local': Free, uses sentence-transformers (runs on CPU/GPU locally)
    - 'openai': Uses OpenAI's embedding API (costs money)
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        batch_size: int = 100,
        api_key: Optional[str] = None,
    ):
        self.provider = provider or settings.embedding_provider
        self.model = model or settings.embedding_model
        self.batch_size = batch_size
        self.api_key = api_key or settings.openai_api_key

        # Lazy-loaded clients
        self._openai_client = None
        self._local_model = None

        # Auto-select model based on provider if not specified
        if model is None:
            if self.provider == "local":
                self.model = "all-MiniLM-L6-v2"  # Fast, good quality
            else:
                self.model = "text-embedding-3-small"

    def _get_openai_client(self):
        """Get or create the OpenAI client."""
        if self._openai_client is None:
            from openai import AsyncOpenAI
            self._openai_client = AsyncOpenAI(api_key=self.api_key)
        return self._openai_client

    def _get_local_model(self):
        """Get or create the local sentence-transformers model."""
        if self._local_model is None:
            from sentence_transformers import SentenceTransformer
            print(f"Loading local embedding model: {self.model}...")
            self._local_model = SentenceTransformer(self.model)
            print("Model loaded.")
        return self._local_model

    def _prepare_text(self, market: Market) -> str:
        """
        Prepare market text for embedding.

        Combines title and description into a single text representation.
        """
        parts = [market.title]

        if market.description:
            # Truncate description to avoid token limits
            desc = market.description[:500]
            parts.append(desc)

        # Add outcomes if available
        if market.outcomes:
            outcomes_str = ", ".join(market.outcomes[:5])
            parts.append(f"Outcomes: {outcomes_str}")

        return " | ".join(parts)

    async def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Numpy array of embedding values
        """
        if self.provider == "local":
            return await self._generate_embedding_local(text)
        else:
            return await self._generate_embedding_openai(text)

    async def _generate_embedding_local(self, text: str) -> np.ndarray:
        """Generate embedding using local sentence-transformers model."""
        model = self._get_local_model()
        # Run in executor to avoid blocking
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None, lambda: model.encode(text, convert_to_numpy=True)
        )
        return embedding

    async def _generate_embedding_openai(self, text: str) -> np.ndarray:
        """Generate embedding using OpenAI API."""
        client = self._get_openai_client()
        response = await client.embeddings.create(
            model=self.model,
            input=text,
        )
        return np.array(response.data[0].embedding)

    async def generate_embeddings_batch(
        self,
        texts: list[str],
    ) -> list[np.ndarray]:
        """
        Generate embeddings for multiple texts in batches.

        Args:
            texts: List of texts to embed

        Returns:
            List of numpy arrays
        """
        if self.provider == "local":
            return await self._generate_embeddings_batch_local(texts)
        else:
            return await self._generate_embeddings_batch_openai(texts)

    async def _generate_embeddings_batch_local(
        self,
        texts: list[str],
    ) -> list[np.ndarray]:
        """Generate embeddings using local model (free, runs locally)."""
        model = self._get_local_model()

        # Run in executor to avoid blocking the event loop
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, lambda: model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        )

        return [emb for emb in embeddings]

    async def _generate_embeddings_batch_openai(
        self,
        texts: list[str],
    ) -> list[np.ndarray]:
        """Generate embeddings using OpenAI API (costs money)."""
        client = self._get_openai_client()
        all_embeddings = []

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]

            response = await client.embeddings.create(
                model=self.model,
                input=batch,
            )

            # Sort by index to maintain order
            sorted_data = sorted(response.data, key=lambda x: x.index)
            embeddings = [np.array(d.embedding) for d in sorted_data]
            all_embeddings.extend(embeddings)

            # Small delay between batches to avoid rate limits
            if i + self.batch_size < len(texts):
                await asyncio.sleep(0.1)

        return all_embeddings

    async def embed_markets(
        self,
        markets: list[Market],
    ) -> dict[str, np.ndarray]:
        """
        Generate embeddings for a list of markets.

        Args:
            markets: List of Market objects

        Returns:
            Dictionary mapping market IDs to embeddings
        """
        # Prepare texts
        texts = [self._prepare_text(m) for m in markets]

        # Generate embeddings
        embeddings = await self.generate_embeddings_batch(texts)

        # Map to market IDs
        return {m.id: emb for m, emb in zip(markets, embeddings)}

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.

        Args:
            a: First embedding vector
            b: Second embedding vector

        Returns:
            Cosine similarity score (0-1)
        """
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return float(dot_product / (norm_a * norm_b))

    @staticmethod
    def batch_cosine_similarity(
        embeddings: np.ndarray,
    ) -> np.ndarray:
        """
        Calculate pairwise cosine similarities for a batch of embeddings.

        Args:
            embeddings: 2D array of shape (n_samples, n_features)

        Returns:
            2D similarity matrix of shape (n_samples, n_samples)
        """
        # Normalize embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        normalized = embeddings / norms

        # Compute similarity matrix
        return np.dot(normalized, normalized.T)
