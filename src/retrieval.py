import time
import faiss
import numpy as np
from pathlib import Path


class FaissRetriever:
    """Manages FAISS index construction and top-K candidate retrieval."""

    def __init__(self, embed_dim: int = 128, index_type: str = "flat", nlist: int = 100, nprobe: int = 10):
        self.embed_dim = embed_dim
        self.index_type = index_type
        self.nlist = nlist
        self.nprobe = nprobe
        self.index = None

    def build(self, item_embeddings: np.ndarray) -> None:
        """
        Builds a FAISS inner-product index over catalog items.
        Note: Index 0 is PAD, so item_embeddings has shape [num_items + 1, embed_dim].
        """
        emb = np.ascontiguousarray(item_embeddings, dtype=np.float32)
        faiss.normalize_L2(emb)
        # Zero out PAD embedding (index 0) so it is never retrieved
        emb[0] = 0.0

        if self.index_type == "flat":
            self.index = faiss.IndexFlatIP(self.embed_dim)
            self.index.add(emb)
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatIP(self.embed_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.embed_dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
            self.index.train(emb)
            self.index.add(emb)
            self.index.nprobe = self.nprobe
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

    def load(self, path: str) -> None:
        self.index = faiss.read_index(str(path))
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = self.nprobe


if __name__ == "__main__":
    # Standalone test on realistic catalog size (105,543 x 128) and 1,000 shoppers
    rng = np.random.default_rng(42)
    items = rng.standard_normal((105543, 128)).astype(np.float32)
    queries = rng.standard_normal((1000, 128)).astype(np.float32)

    exact = FaissRetriever(embed_dim=128, index_type="flat")
    exact.build(items)
    _, exact_idx, t_exact = exact.search(queries, top_k=200)

    approx = FaissRetriever(embed_dim=128, index_type="ivf", nlist=100, nprobe=10)
    approx.build(items)
    _, approx_idx, t_approx = approx.search(queries, top_k=200)

    # Measure overlap (recall of IVF relative to Exact search)
    overlaps = [len(set(exact_idx[i]) & set(approx_idx[i])) / 200.0 for i in range(len(queries))]
    print(f"Exact search (1000 queries): {t_exact*1000:.2f} ms")
    print(f"IVF search   (1000 queries): {t_approx*1000:.2f} ms | Approx-vs-Exact Recall@200: {np.mean(overlaps):.4f}")
