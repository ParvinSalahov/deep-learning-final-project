"""Unified warm and cold-start recommendation inference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

if __package__:
    from .cold_start_baseline import category_matching_items, trending_items
    from .model_loading import checkpoint_sha256, load_retrieval_models
    from .preference_encoder import PreferenceEncoder, encode_selected_styles
    from .prepare_data import METADATA, Purchases, load_contract, to_day
    from .reranker import load_reranker, rerank_candidates
    from .retrieval import FaissRetriever
    from .shopper_tower import ShopperTower
else:  # Keep the training and evaluation scripts runnable as python src/<script>.py.
    from cold_start_baseline import category_matching_items, trending_items
    from model_loading import checkpoint_sha256, load_retrieval_models
    from preference_encoder import PreferenceEncoder, encode_selected_styles
    from prepare_data import METADATA, Purchases, load_contract, to_day
    from reranker import load_reranker, rerank_candidates
    from retrieval import FaissRetriever
    from shopper_tower import ShopperTower

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShopperRequest:
    """Request IDs are catalog article IDs; history is ordered oldest to newest."""

    recent_purchases: Sequence[int] = ()
    selected_styles: Mapping[str, str | Sequence[str]] | None = None
    favorites: Sequence[int] = ()
    age_norm: float = 0.0
    status_idx: int = 0


class UnifiedRecommender:
    """Route requests through the appropriate shopper encoder and retrieval path."""

    def __init__(
        self,
        *,
        item_tower: torch.nn.Module,
        shopper_tower: ShopperTower,
        preference_encoder: PreferenceEncoder | None,
        retriever: FaissRetriever,
        reranker: torch.nn.Module | None,
        article_to_idx: Mapping[str, int],
        idx_to_article: np.ndarray,
        item_features: np.ndarray,
        feature_vocabularies: Mapping[str, Sequence[str]],
        purchases: Purchases,
        cutoff: int,
        item_embeddings: np.ndarray,
        max_seq_len: int = 20,
        top_k: int = 200,
        device: torch.device | None = None,
        preference_metadata: dict | None = None,
    ):
        if max_seq_len < 1 or top_k < 1:
            raise ValueError("max_seq_len and top_k must be positive")
        if idx_to_article.ndim != 1 or len(idx_to_article) != len(item_features):
            raise ValueError("item mapping and item feature rows must have the same item count")
        if item_embeddings.shape[0] != len(idx_to_article):
            raise ValueError("item embedding count does not match the item mapping")

        self.item_tower = item_tower.eval()
        self.shopper_tower = shopper_tower.eval()
        self.preference_encoder = preference_encoder.eval() if preference_encoder else None
        self.preference_metadata = preference_metadata
        self.retriever = retriever
        self.reranker = reranker.eval() if reranker else None
        self.article_to_idx = {str(key): int(value) for key, value in article_to_idx.items()}
        self.idx_to_article = np.asarray(idx_to_article, dtype=np.int64)
        self.item_features = np.asarray(item_features)
        self.feature_vocabularies = feature_vocabularies
        self.purchases = purchases
        self.cutoff = int(cutoff)
        self.item_embeddings = np.asarray(item_embeddings, dtype=np.float32)
        self.max_seq_len = max_seq_len
        self.top_k = top_k
        self.device = device or next(self.item_tower.parameters()).device
        self.trending = trending_items(purchases, cutoff, days=7, k=top_k)
        recent = purchases.window(cutoff - 7, cutoff)
        self.recent_purchase_counts = np.bincount(
            purchases.item[recent], minlength=len(self.idx_to_article)
        ).astype(np.float32)

    @classmethod
    def from_artifacts(
        cls,
        split: str = "test",
        tower_kind: str = "hybrid",
        reranker_path: str | Path = "runs/reranker/reranker.pt",
        preference_path: str | Path | None = None,
        top_k: int = 200,
        device: torch.device | None = None,
        index_type: str = "exact",
        hnsw_ef_search: int = 128,
        artifact_root: str | Path | None = None,
    ) -> "UnifiedRecommender":
        """Load the split's exact or HNSW index. Exact is the offline evaluation default."""
        if index_type not in ("exact", "hnsw"):
            raise ValueError("index_type must be 'exact' or 'hnsw'")
        if index_type == "hnsw" and hnsw_ef_search < 1:
            raise ValueError("hnsw_ef_search must be positive")
        root = Path(artifact_root or ".")
        contract = load_contract(str(root / "configs/contract.yaml")) if artifact_root else load_contract()
        if split not in contract["cutoffs"]:
            raise ValueError(f"Unknown split: {split}")
        processed = root / contract["processed_dir"]
        retrieval_dir = root / "runs/retrieval" / split / tower_kind
        selected_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        index_path = retrieval_dir / f"faiss_{index_type}.index"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing {index_type} FAISS index: {index_path}")
        item_tower, shopper_tower, _ = load_retrieval_models(
            retrieval_dir / "two_tower_checkpoint.pt",
            processed,
            selected_device,
            expected_split=split,
            expected_tower_kind=tower_kind,
        )

        retriever = FaissRetriever(
            embed_dim=contract["embed_dim"],
            index_type="flat" if index_type == "exact" else "hnsw",
            hnsw_ef_search=hnsw_ef_search,
        )
        item_embeddings = np.load(retrieval_dir / "item_embeddings.npy")
        retriever.load(str(index_path), expected_items=len(item_embeddings))

        mapping = json.loads((processed / "article_mapping.json").read_text(encoding="utf-8"))
        item_features = np.load(processed / "item_features.npy")
        vocabularies = json.loads((processed / "item_features.json").read_text(encoding="utf-8"))
        purchases = Purchases.load(processed / "purchases.npz")

        preference_encoder = None
        preference_metadata = None
        selected_preference_path = Path(preference_path) if preference_path else (
            root / "runs/preference_encoder" / split / "preference_encoder.pt"
        )
        if selected_preference_path.is_file():
            checkpoint = torch.load(selected_preference_path, map_location="cpu", weights_only=True)
            if checkpoint["split"] != split or checkpoint["tower_kind"] != tower_kind:
                raise ValueError("Preference encoder and item tower artifacts use different split/tower settings")
            if checkpoint["cutoff"] != contract["cutoffs"][split]:
                raise ValueError("Preference encoder cutoff does not match the requested split")
            if "retrieval_sha256" in checkpoint:
                actual = checkpoint_sha256(retrieval_dir / "two_tower_checkpoint.pt")
                if checkpoint["retrieval_sha256"] != actual:
                    raise ValueError("Preference encoder was trained with a different retrieval checkpoint")
            preference_encoder = PreferenceEncoder(
                checkpoint["field_sizes"],
                embed_dim=checkpoint["embed_dim"],
                field_dim=checkpoint["field_dim"],
                hidden_dim=checkpoint["hidden_dim"],
            )
            preference_encoder.load_state_dict(checkpoint["model_state"])
            preference_encoder.to(selected_device).eval()
            preference_metadata = {
                key: checkpoint[key] for key in ("training_pairs", "training_settings", "retrieval_sha256")
                if key in checkpoint
            }
        else:
            logger.warning(
                "Preference encoder artifact %s is missing; preference requests will use baseline adapters",
                selected_preference_path,
            )

        ranker = None
        reranker_path = root / reranker_path
        if reranker_path.is_file():
            ranker = load_reranker(reranker_path, selected_device)
        else:
            logger.warning("Reranker artifact %s is missing; retrieval scores will rank candidates", reranker_path)

        return cls(
            item_tower=item_tower,
            shopper_tower=shopper_tower,
            preference_encoder=preference_encoder,
            preference_metadata=preference_metadata,
            retriever=retriever,
            reranker=ranker,
            article_to_idx=mapping["article_to_idx"],
            idx_to_article=np.load(processed / "idx_to_article.npy"),
            item_features=item_features,
            feature_vocabularies=vocabularies,
            purchases=purchases,
            cutoff=to_day(contract["cutoffs"][split]),
            item_embeddings=item_embeddings,
            max_seq_len=contract["max_seq_len"],
            top_k=top_k,
            device=selected_device,
        )

    def recommend(self, request: ShopperRequest) -> list[int]:
        """Return up to 12 catalog article IDs in ranked order."""
        details = self.recommend_with_details(request)
        return self._to_article_ids(details["ranked_indices"])

    def _encode_request(self, request: ShopperRequest) -> tuple[str, np.ndarray | None, list[int]]:
        """Share the same query construction between serving and paired index comparisons."""
        history = self._internal_items(request.recent_purchases)
        favorite_ids = self._internal_items(request.favorites)
        styles = request.selected_styles or {}
        self._validate_profile(request)

        if history:
            return "shopper_tower", self._warm_query(history, request.age_norm, request.status_idx), history
        if styles or favorite_ids:
            route = "preference_encoder" if self.preference_encoder is not None else "preference_fallback"
            return route, self._cold_query(styles, favorite_ids), []
        return "trending", None, []

    def recommend_with_details(self, request: ShopperRequest) -> dict:
        """Return internal candidate/ranking indices and per-stage elapsed milliseconds."""
        timings = {"encoder_ms": 0.0, "faiss_ms": 0.0, "reranker_ms": 0.0}
        started = perf_counter()
        route, query, affinity_history = self._encode_request(request)
        if query is None:
            candidates = self.trending[:self.top_k].copy()
            return {
                "route": "trending",
                "candidate_indices": candidates,
                "ranked_indices": candidates[:12],
                "timings": timings,
            }
        timings["encoder_ms"] = (perf_counter() - started) * 1000

        started = perf_counter()
        scores, candidate_ids = self.retriever.search(query, top_k=self.top_k)[:2]
        timings["faiss_ms"] = (perf_counter() - started) * 1000
        scores = np.asarray(scores[0], dtype=np.float32)
        candidate_ids = np.asarray(candidate_ids[0], dtype=np.int64)
        valid = (
            (candidate_ids > 0)
            & (candidate_ids < len(self.idx_to_article))
            & np.isfinite(scores)
        )
        candidates, scores = candidate_ids[valid], scores[valid]
        if not len(candidates):
            logger.warning("FAISS returned no valid candidates; using pre-cutoff trending fallback")
            fallback = self.trending[:self.top_k].copy()
            return {
                "route": "trending_fallback",
                "candidate_indices": fallback,
                "ranked_indices": fallback[:12],
                "timings": timings,
            }

        if self.reranker is not None:
            counts = self._purchase_counts()
            candidate_counts = counts[candidates]
            affinity = self._category_affinity(affinity_history, candidates)
            started = perf_counter()
            ranked = rerank_candidates(self.reranker, candidates, scores, candidate_counts, affinity)
            timings["reranker_ms"] = (perf_counter() - started) * 1000
        else:
            ranked = candidates[np.argsort(-scores, kind="stable")[:12]].tolist()
        return {
            "route": route,
            "candidate_indices": candidates,
            "ranked_indices": np.asarray(ranked, dtype=np.int64),
            "timings": timings,
        }

    def recommend_batch(self, requests: Sequence[ShopperRequest]) -> tuple[list[list[int]], dict[str, float]]:
        """Recommend for a batch and return mean stage time per request."""
        if not requests:
            raise ValueError("requests cannot be empty")
        results, stage_totals = [], {"encoder_ms": 0.0, "faiss_ms": 0.0, "reranker_ms": 0.0}
        for request in requests:
            details = self.recommend_with_details(request)
            results.append(self._to_article_ids(details["ranked_indices"]))
            for stage, elapsed in details["timings"].items():
                stage_totals[stage] += elapsed
        return results, {stage: total / len(requests) for stage, total in stage_totals.items()}

    def _warm_query(self, history: list[int], age_norm: float, status_idx: int) -> np.ndarray:
        sequence = np.zeros((1, self.max_seq_len), dtype=np.int64)
        recent = history[-self.max_seq_len:]
        sequence[0, -len(recent):] = recent
        seq_tensor = torch.as_tensor(sequence, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            item_vectors = self.item_tower(seq_tensor)
            query = self.shopper_tower(
                item_vectors,
                seq_tensor != 0,
                torch.tensor([age_norm], dtype=torch.float32, device=self.device),
                torch.tensor([status_idx], dtype=torch.long, device=self.device),
            )
        return query.cpu().numpy().astype(np.float32)

    def _cold_query(
        self,
        styles: Mapping[str, str | Sequence[str]],
        favorite_ids: list[int],
    ) -> np.ndarray:
        if self.preference_encoder is not None:
            style_codes = None
            if styles:
                encoded = encode_selected_styles(styles, self.feature_vocabularies, list(METADATA))
                style_codes = torch.as_tensor(encoded[None, ...], dtype=torch.long, device=self.device)
            favorite_vectors = None
            if favorite_ids:
                favorite_vectors = torch.as_tensor(
                    self.item_embeddings[favorite_ids][None, ...],
                    dtype=torch.float32,
                    device=self.device,
                )
            with torch.inference_mode():
                query = self.preference_encoder(style_codes, favorite_vectors)
            return query.cpu().numpy().astype(np.float32)

        if styles and not favorite_ids:
            matched = category_matching_items(
                self.purchases,
                self.cutoff,
                self.item_features,
                self.feature_vocabularies,
                styles,
                days=7,
                k=self.top_k,
            )
            if len(matched):
                return self._as_query(matched[:self.top_k])
            logger.warning("No pre-cutoff popular item matches selected styles; using item metadata fallback")
            style_codes = encode_selected_styles(styles, self.feature_vocabularies, list(METADATA))
            matched = self._metadata_matches(style_codes)
            if not len(matched):
                raise ValueError("No catalog items match the selected styles")
            return self._as_query(matched)

        favorite_query = self._as_query(np.asarray(favorite_ids, dtype=np.int64))
        if not styles:
            return favorite_query

        style_codes = encode_selected_styles(styles, self.feature_vocabularies, list(METADATA))
        matched = self._metadata_matches(style_codes)
        if not len(matched):
            return favorite_query
        combined = favorite_query[0] + self.item_embeddings[matched].mean(axis=0, keepdims=True)
        norm = np.linalg.norm(combined, axis=1, keepdims=True).clip(min=1e-12)
        return (combined / norm).astype(np.float32)

    def _as_query(self, item_ids: np.ndarray) -> np.ndarray:
        vectors = self.item_embeddings[item_ids]
        query = vectors.mean(axis=0, keepdims=True)
        return (query / np.linalg.norm(query, axis=1, keepdims=True).clip(min=1e-12)).astype(np.float32)

    def _metadata_matches(self, style_codes: np.ndarray) -> np.ndarray:
        feature_codes = self.item_features[:, :len(METADATA)]
        matched = np.zeros(len(feature_codes), dtype=bool)
        for selected in style_codes:
            field = int(np.flatnonzero(selected)[0])
            matched |= feature_codes[:, field] == selected[field]
        matched[0] = False
        return np.flatnonzero(matched)

    def _category_matches(self, styles: Mapping[str, str | Sequence[str]]) -> np.ndarray:
        return category_matching_items(
            self.purchases,
            self.cutoff,
            self.item_features,
            self.feature_vocabularies,
            styles,
            days=7,
            k=self.top_k,
        )

    def _purchase_counts(self) -> np.ndarray:
        return self.recent_purchase_counts

    def _category_affinity(self, history: list[int], candidates: np.ndarray) -> np.ndarray:
        if not history:
            return np.zeros(len(candidates), dtype=np.float32)
        group_column = list(METADATA).index("product_group_name")
        groups = self.item_features[:, group_column]
        history_groups = groups[np.asarray(history, dtype=np.int64)]
        valid_groups = history_groups[history_groups > 0]
        if not len(valid_groups):
            return np.zeros(len(candidates), dtype=np.float32)
        group_counts = np.bincount(valid_groups, minlength=int(groups.max()) + 1)
        return (group_counts[groups[candidates]] / len(history)).astype(np.float32)

    def _internal_items(self, article_ids: Sequence[int]) -> list[int]:
        result = []
        for article_id in article_ids:
            try:
                index = self.article_to_idx[str(int(article_id))]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Unknown catalog article ID: {article_id!r}") from exc
            result.append(index)
        return result

    def _to_article_ids(self, item_indices: np.ndarray) -> list[int]:
        return [int(self.idx_to_article[index]) for index in item_indices if 0 < index < len(self.idx_to_article)]

    @staticmethod
    def _validate_profile(request: ShopperRequest) -> None:
        if not np.isfinite(request.age_norm):
            raise ValueError("age_norm must be finite")
        if request.status_idx not in (0, 1, 2, 3):
            raise ValueError("status_idx must be one of 0, 1, 2, or 3")


__all__ = ["ShopperRequest", "UnifiedRecommender"]
