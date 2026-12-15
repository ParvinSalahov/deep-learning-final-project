import time
import faiss
import numpy as np
from pathlib import Path


class FaissRetriever:
    """Manages FAISS index construction and top-K candidate retrieval."""

    def __init__(
        self,
        embed_dim: int = 128,
        index_type: str = "flat",
        nlist: int = 100,
        nprobe: int = 20,
        hnsw_m: int = 32,
        hnsw_ef_search: int = 128,
    ):
        self.embed_dim = embed_dim
        self.index_type = index_type
        self.nlist = nlist
        self.nprobe = nprobe
        self.hnsw_m = hnsw_m
        self.hnsw_ef_search = hnsw_ef_search
        self.index = None

    def build(self, item_embeddings: np.ndarray) -> None:
        """
        Builds a FAISS inner-product index over catalog items.
        Note: Index 0 is PAD, so item_embeddings has shape [num_items + 1, embed_dim].
        """
        emb = np.ascontiguousarray(item_embeddings, dtype=np.float32)
        faiss.normalize_L2(emb)
        emb[0] = 0.0  # Ensure PAD (index 0) is never retrieved

        if self.index_type == "flat":
            self.index = faiss.IndexFlatIP(self.embed_dim)
            self.index.add(emb)
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatIP(self.embed_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.embed_dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
            self.index.train(emb)
            self.index.add(emb)
            self.index.nprobe = self.nprobe
        elif self.index_type == "hnsw":
            self.index = faiss.IndexHNSWFlat(self.embed_dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = 128
            self.index.hnsw.efSearch = self.hnsw_ef_search
            self.index.add(emb)
        else:
            raise ValueError(f"Unsupported index_type: {self.index_type}")

    def search(self, shopper_embeddings: np.ndarray, top_k: int = 200):
        """Returns (scores, candidate_item_indices, elapsed_seconds)."""
        queries = np.ascontiguousarray(shopper_embeddings, dtype=np.float32)
        faiss.normalize_L2(queries)

        t0 = time.perf_counter()
        scores, indices = self.index.search(queries, top_k)
        elapsed = time.perf_counter() - t0
        return scores, indices, elapsed

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))

    def load(self, path: str, *, expected_items: int | None = None) -> None:
        index = faiss.read_index(str(path))
        if expected_items is not None:
            expected_type = {"flat": faiss.IndexFlat, "hnsw": faiss.IndexHNSW, "ivf": faiss.IndexIVF}
            if not isinstance(index, expected_type[self.index_type]) or index.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise ValueError(f"Expected a {self.index_type} inner-product FAISS index at {path}")
            if index.d != self.embed_dim or index.ntotal != expected_items:
                raise ValueError(f"FAISS index dimensions or catalog size do not match at {path}")
        self.index = index
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = self.nprobe
        if hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = self.hnsw_ef_search
