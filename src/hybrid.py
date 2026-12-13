"""Reciprocal Rank Fusion (RRF) hibrit arama ve güven eşiği (Confidence Threshold) katmanı (M04)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .bm25 import BM25Retriever
from .vector_index import DenseRetriever

ConfidenceLevel = Literal["high", "medium", "low"]


@dataclass
class HybridHit:
    parca_id: str
    standart_ad: str
    kategori: str
    alt_kategori: str
    rrf_score: float
    dense_rank: int
    dense_score: float
    bm25_rank: int
    bm25_score: float
    best_matched_tarif: str
    hirdavatci_cumlesi: str
    kisa_tanim: str
    olcu_ve_secim_notu: str
    karistirilan_parcalar: list[str]


@dataclass
class HybridSearchResult:
    query: str
    hits: list[HybridHit]
    confidence_level: ConfidenceLevel
    confidence_score: float
    top1_top2_margin: float
    needs_clarification: bool
    clarification_reason: str


class HybridRetriever:
    """BİLGE Embedding 1B (Dense) + Türkçe BM25 sonuçlarını RRF ile birleştirir.

    Formül:
        RRF(p) = w_dense / (rrf_k + rank_dense(p)) + w_bm25 / (rrf_k + rank_bm25(p))

    Ayrıca top-1 / top-2 farkı, yoğun-sözcüksel sıra uyumu ve `karistirilan_parcalar`
    ilişkisine bakarak M05 (Information Gain ayırt edici soru motoru) için güven kararı üretir.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
        dense_weight: float = 0.65,
        bm25_weight: float = 0.35,
        high_conf_margin: float = 0.12,
        high_conf_dense_min: float = 0.45,
        medium_conf_margin: float = 0.04,
    ) -> None:
        if dense_retriever.part_ids != bm25_retriever.part_ids:
            raise ValueError("Dense ve BM25 indekslerinin parça kimlik sırası eşleşmiyor!")

        self.dense = dense_retriever
        self.bm25 = bm25_retriever
        self.part_ids = dense_retriever.part_ids
        self.parts_by_id = dense_retriever.parts_by_id

        self.rrf_k = int(rrf_k)
        self.dense_weight = float(dense_weight)
        self.bm25_weight = float(bm25_weight)
        self.high_conf_margin = float(high_conf_margin)
        self.high_conf_dense_min = float(high_conf_dense_min)
        self.medium_conf_margin = float(medium_conf_margin)

    @staticmethod
    def _scores_to_ranks(scores: np.ndarray) -> np.ndarray:
        """Yüksek skordan düşüğe 1-tabanlı sıra dizisi döndürür."""
        order = np.argsort(-scores)
        ranks = np.empty_like(order, dtype=np.int32)
        ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int32)
        return ranks

    def _assess_confidence(
        self,
        top1: HybridHit,
        top2: HybridHit | None,
    ) -> tuple[ConfidenceLevel, float, float, bool, str]:
        if top2 is None:
            return "high", 1.0, 1.0, False, ""

        # Göreli RRF marjı (0..1 aralığında)
        rel_margin = (top1.rrf_score - top2.rrf_score) / max(top1.rrf_score, 1e-9)
        both_agree_top1 = (top1.dense_rank == 1) and (top1.bm25_rank == 1)
        is_confusable_pair = top2.parca_id in top1.karistirilan_parcalar

        # Normalize güven puanı [0, 1]
        agreement_bonus = 0.25 if both_agree_top1 else (0.10 if max(top1.dense_rank, top1.bm25_rank) <= 3 else 0.0)
        conf_score = min(1.0, max(0.0, 0.55 * min(1.0, rel_margin / 0.20) + 0.20 * max(0.0, top1.dense_score) + agreement_bonus))
        if is_confusable_pair:
            conf_score = max(0.0, conf_score - 0.15)

        if both_agree_top1 and not is_confusable_pair and rel_margin >= self.high_conf_margin and top1.dense_score >= self.high_conf_dense_min:
            return "high", round(conf_score, 4), round(rel_margin, 4), False, ""

        if is_confusable_pair:
            return (
                "medium",
                round(conf_score, 4),
                round(rel_margin, 4),
                True,
                f"İlk iki aday ({top1.standart_ad} ve {top2.standart_ad}) sık karıştırılan parçalar.",
            )

        if rel_margin >= self.medium_conf_margin and (top1.dense_rank <= 2 or top1.bm25_rank <= 2):
            return (
                "medium",
                round(conf_score, 4),
                round(rel_margin, 4),
                True,
                "İlk adaylar birbirine yakın skor aldı; tek ayırt edici soruyla kesinleştirilebilir.",
            )

        return (
            "low",
            round(conf_score, 4),
            round(rel_margin, 4),
            True,
            "Sorgu birden fazla parçayla zayıf veya eşit düzeyde eşleşti; ayırt edici soru önerilir.",
        )

    def search(self, query: str, top_k: int = 5) -> HybridSearchResult:
        d_scores, _, _, d_tarifs = self.dense.score_all_parts(query)
        b_scores, _, _, b_tarifs = self.bm25.score_all_parts(query)

        d_ranks = self._scores_to_ranks(d_scores)
        b_ranks = self._scores_to_ranks(b_scores)

        # BM25 hiç eşleşme bulamadıysa (tüm skorlar 0), BM25 katkısını sıfırla ki gürültü eklemesin
        bm25_active = float(np.max(b_scores)) > 0.0
        w_d = self.dense_weight
        w_b = self.bm25_weight if bm25_active else 0.0

        rrf_scores = (w_d / (self.rrf_k + d_ranks)) + (w_b / (self.rrf_k + b_ranks))
        k = min(top_k, len(self.part_ids))
        top_indices = np.argsort(-rrf_scores)[:k]

        hits: list[HybridHit] = []
        for idx in top_indices:
            i = int(idx)
            pid = self.part_ids[i]
            part = self.parts_by_id[pid]
            matched_tarif = d_tarifs[i] if d_scores[i] >= b_scores[i] or not b_tarifs[i] else b_tarifs[i]
            hits.append(
                HybridHit(
                    parca_id=pid,
                    standart_ad=part["standart_ad"],
                    kategori=part["kategori"],
                    alt_kategori=part["alt_kategori"],
                    rrf_score=float(rrf_scores[i]),
                    dense_rank=int(d_ranks[i]),
                    dense_score=float(d_scores[i]),
                    bm25_rank=int(b_ranks[i]),
                    bm25_score=float(b_scores[i]),
                    best_matched_tarif=matched_tarif,
                    hirdavatci_cumlesi=part["hirdavatci_cumlesi"],
                    kisa_tanim=part["kisa_tanim"],
                    olcu_ve_secim_notu=part["olcu_ve_secim_notu"],
                    karistirilan_parcalar=list(part["karistirilan_parcalar"]),
                )
            )

        level, conf_score, margin, needs_clarif, reason = self._assess_confidence(
            hits[0], hits[1] if len(hits) > 1 else None
        )
        return HybridSearchResult(
            query=query,
            hits=hits,
            confidence_level=level,
            confidence_score=conf_score,
            top1_top2_margin=margin,
            needs_clarification=needs_clarif,
            clarification_reason=reason,
        )
