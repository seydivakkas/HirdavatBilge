"""HirdavatTR-Retrieval (M08) standart bilgi erişim (IR) metrikleri ve katmanlı değerlendirme motoru."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .bm25 import BM25Retriever
from .clarifier import CANDIDATE_CHOICE_ATTR, UNKNOWN_OPTION_VALUE, ClarificationEngine
from .db import CatalogDB
from .hybrid import HybridRetriever
from .vector_index import DenseRetriever


@dataclass
class QueryOutcome:
    tarif_id: str
    parca_id: str
    kategori: str
    tarif_tipi: str
    zorluk: str
    tarif: str
    top10_ids: list[str]
    rank: int | None  # 1-tabanlı sıra (Top-10 içindeyse), yoksa None
    latency_ms: float
    questions_asked: int = 0


def aggregate_metrics(outcomes: list[QueryOutcome]) -> dict[str, Any]:
    n = len(outcomes)
    if n == 0:
        return {}
    r1 = sum(1 for o in outcomes if o.rank is not None and o.rank <= 1) / n
    r3 = sum(1 for o in outcomes if o.rank is not None and o.rank <= 3) / n
    r5 = sum(1 for o in outcomes if o.rank is not None and o.rank <= 5) / n
    r10 = sum(1 for o in outcomes if o.rank is not None and o.rank <= 10) / n
    mrr10 = sum((1.0 / o.rank) for o in outcomes if o.rank is not None and o.rank <= 10) / n
    ndcg10 = sum((1.0 / math.log2(o.rank + 1)) for o in outcomes if o.rank is not None and o.rank <= 10) / n
    lats = np.asarray([o.latency_ms for o in outcomes], dtype=np.float64)
    avg_q = sum(o.questions_asked for o in outcomes) / n

    return {
        "n_queries": n,
        "recall_at_1": round(r1, 4),
        "recall_at_3": round(r3, 4),
        "recall_at_5": round(r5, 4),
        "recall_at_10": round(r10, 4),
        "mrr_at_10": round(mrr10, 4),
        "ndcg_at_10": round(ndcg10, 4),
        "avg_questions": round(avg_q, 3),
        "latency_mean_ms": round(float(np.mean(lats)), 2),
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
    }


def stratified_breakdown(outcomes: list[QueryOutcome], field: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[QueryOutcome]] = defaultdict(list)
    for o in outcomes:
        groups[getattr(o, field)].append(o)
    return {k: aggregate_metrics(groups[k]) for k in sorted(groups.keys())}


def evaluate_ranker(
    test_rows: list[dict[str, Any]],
    rank_fn: Callable[[str], tuple[list[str], int]],
) -> list[QueryOutcome]:
    outcomes: list[QueryOutcome] = []
    for row in test_rows:
        t0 = time.perf_counter()
        top10, q_asked = rank_fn(row["tarif"])
        ms = (time.perf_counter() - t0) * 1000.0
        gold = row["parca_id"]
        rank = (top10.index(gold) + 1) if gold in top10 else None
        outcomes.append(
            QueryOutcome(
                tarif_id=row["tarif_id"],
                parca_id=gold,
                kategori=row["kategori"],
                tarif_tipi=row["tarif_tipi"],
                zorluk=row["zorluk"],
                tarif=row["tarif"],
                top10_ids=top10[:10],
                rank=rank,
                latency_ms=ms,
                questions_asked=q_asked,
            )
        )
    return outcomes


def extract_error_analysis(
    outcomes: list[QueryOutcome],
    parts_by_id: dict[str, dict[str, Any]],
    limit: int = 25,
) -> dict[str, Any]:
    misses = [o for o in outcomes if o.rank != 1]
    confusable_hits = 0
    same_subcat_hits = 0
    same_cat_hits = 0
    samples: list[dict[str, Any]] = []

    for o in misses:
        gold_p = parts_by_id[o.parca_id]
        pred1_id = o.top10_ids[0] if o.top10_ids else None
        pred1_p = parts_by_id[pred1_id] if pred1_id else None
        if pred1_p:
            if pred1_id in gold_p.get("karistirilan_parcalar", []):
                confusable_hits += 1
            if pred1_p["alt_kategori"] == gold_p["alt_kategori"]:
                same_subcat_hits += 1
            if pred1_p["kategori"] == gold_p["kategori"]:
                same_cat_hits += 1
        if len(samples) < limit:
            samples.append(
                {
                    "tarif_id": o.tarif_id,
                    "tarif": o.tarif,
                    "tarif_tipi": o.tarif_tipi,
                    "gold_id": o.parca_id,
                    "gold_ad": gold_p["standart_ad"],
                    "pred1_id": pred1_id,
                    "pred1_ad": pred1_p["standart_ad"] if pred1_p else None,
                    "gold_rank": o.rank,
                }
            )

    total_misses = len(misses)
    return {
        "top1_misses": total_misses,
        "miss_is_confusable_pair_pct": round(confusable_hits / max(1, total_misses), 4),
        "miss_same_alt_kategori_pct": round(same_subcat_hits / max(1, total_misses), 4),
        "miss_same_kategori_pct": round(same_cat_hits / max(1, total_misses), 4),
        "sample_misses": samples,
    }


def _apply_ig_oracle(
    engine: ClarificationEngine,
    parts_by_id: dict[str, dict[str, Any]],
    query: str,
    scored: list[tuple[str, float]],
    gold_id: str,
    allow_pairwise: bool = True,
) -> tuple[list[str], int]:
    gold_part = parts_by_id[gold_id]
    sess = engine.start_session(query, scored, top_n=12)
    q_count = 0
    while engine.should_ask(sess):
        q = engine.select_next_question(sess)
        if q is None:
            break
        if q.is_pairwise_fallback and not allow_pairwise:
            break
        q_count += 1
        if q.attribute == CANDIDATE_CHOICE_ATTR:
            valid = {o.value for o in q.options}
            ans = gold_id if gold_id in valid else UNKNOWN_OPTION_VALUE
        else:
            ans = gold_part[q.attribute]
        engine.apply_answer(sess, q.attribute, ans)
    return [c.parca_id for c in sess.candidates[:10]], q_count


def run_benchmark_suite(
    db_path: str | Path,
    bm25: BM25Retriever,
    modes: list[str],
    dense: DenseRetriever | None = None,
    hybrid: HybridRetriever | None = None,
    max_questions: int = 2,
) -> dict[str, Any]:
    with CatalogDB(db_path) as db:
        test_rows = db.get_tarifler(split="test")
        index_rows = db.get_tarifler(split="index")

    # Sıfır veri sızıntısı doğrulaması
    test_ids = {r["tarif_id"] for r in test_rows}
    index_ids = {r["tarif_id"] for r in index_rows}
    assert test_ids.isdisjoint(index_ids), "Index ve test split çakışması!"
    assert test_ids.isdisjoint(set(bm25.tarif_ids)), "BM25 indeksinde test sızıntısı!"
    if dense is not None:
        assert test_ids.isdisjoint(set(dense.tarif_ids)), "Dense indeksinde test sızıntısı!"

    engine = ClarificationEngine(bm25.parts_by_id, max_questions=max_questions)
    results_by_mode: dict[str, Any] = {}

    for mode in modes:
        if mode == "bm25":
            outcomes = evaluate_ranker(
                test_rows,
                lambda q: ([h.parca_id for h in bm25.search(q, top_k=10)], 0),
            )
        elif mode == "bm25_ig_attr":
            outcomes = []
            for row in test_rows:
                t0 = time.perf_counter()
                hits = bm25.search(row["tarif"], top_k=12)
                top10, q_cnt = _apply_ig_oracle(
                    engine, bm25.parts_by_id, row["tarif"],
                    [(h.parca_id, h.score) for h in hits], row["parca_id"], allow_pairwise=False,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                rank = (top10.index(row["parca_id"]) + 1) if row["parca_id"] in top10 else None
                outcomes.append(
                    QueryOutcome(row["tarif_id"], row["parca_id"], row["kategori"], row["tarif_tipi"], row["zorluk"], row["tarif"], top10, rank, ms, q_cnt)
                )
        elif mode == "bm25_ig":
            outcomes = []
            for row in test_rows:
                t0 = time.perf_counter()
                hits = bm25.search(row["tarif"], top_k=12)
                top10, q_cnt = _apply_ig_oracle(
                    engine, bm25.parts_by_id, row["tarif"],
                    [(h.parca_id, h.score) for h in hits], row["parca_id"], allow_pairwise=True,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                rank = (top10.index(row["parca_id"]) + 1) if row["parca_id"] in top10 else None
                outcomes.append(
                    QueryOutcome(row["tarif_id"], row["parca_id"], row["kategori"], row["tarif_tipi"], row["zorluk"], row["tarif"], top10, rank, ms, q_cnt)
                )
        elif mode == "dense":
            if dense is None:
                raise ValueError("`dense` modu için DenseRetriever gerekli.")
            outcomes = evaluate_ranker(
                test_rows,
                lambda q: ([h.parca_id for h in dense.search(q, top_k=10)], 0),
            )
        elif mode == "hybrid":
            if hybrid is None:
                raise ValueError("`hybrid` modu için HybridRetriever gerekli.")
            outcomes = evaluate_ranker(
                test_rows,
                lambda q: ([h.parca_id for h in hybrid.search(q, top_k=10).hits], 0),
            )
        elif mode == "hybrid_ig":
            if hybrid is None:
                raise ValueError("`hybrid_ig` modu için HybridRetriever gerekli.")
            outcomes = []
            for row in test_rows:
                t0 = time.perf_counter()
                res = hybrid.search(row["tarif"], top_k=12)
                top10, q_cnt = _apply_ig_oracle(
                    engine, bm25.parts_by_id, row["tarif"],
                    [(h.parca_id, h.rrf_score) for h in res.hits], row["parca_id"], allow_pairwise=True,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                rank = (top10.index(row["parca_id"]) + 1) if row["parca_id"] in top10 else None
                outcomes.append(
                    QueryOutcome(row["tarif_id"], row["parca_id"], row["kategori"], row["tarif_tipi"], row["zorluk"], row["tarif"], top10, rank, ms, q_cnt)
                )
        else:
            raise ValueError(f"Bilinmeyen benchmark modu: {mode}")

        results_by_mode[mode] = {
            "overall": aggregate_metrics(outcomes),
            "by_kategori": stratified_breakdown(outcomes, "kategori"),
            "by_tarif_tipi": stratified_breakdown(outcomes, "tarif_tipi"),
            "by_zorluk": stratified_breakdown(outcomes, "zorluk"),
            "error_analysis": extract_error_analysis(outcomes, bm25.parts_by_id, limit=20),
        }

    return {
        "benchmark_name": "HirdavatTR-Retrieval",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_parts": len(bm25.part_ids),
        "index_tarif_count": len(index_rows),
        "test_query_count": len(test_rows),
        "zero_leakage_verified": True,
        "modes": results_by_mode,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# {report['benchmark_name']} — Değerlendirme Raporu (M08)",
        "",
        f"- **Tarih (UTC)**: `{report['evaluated_at_utc']}`",
        f"- **Katalog**: {report['catalog_parts']} parça | **İndeks Tarif**: {report['index_tarif_count']} | **Test Sorgusu**: {report['test_query_count']} (`split == 'test'`, sıfır veri sızıntısı doğrulandı)",
        "",
        "## Genel Karşılaştırma",
        "",
        "| Mod | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | Ort. Soru | Ort. Süre (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, data in report["modes"].items():
        m = data["overall"]
        lines.append(
            f"| `{mode}` | {m['recall_at_1']*100:.2f}% | {m['recall_at_3']*100:.2f}% | "
            f"{m['recall_at_5']*100:.2f}% | {m['recall_at_10']*100:.2f}% | "
            f"{m['mrr_at_10']:.4f} | {m['ndcg_at_10']:.4f} | "
            f"{m['avg_questions']:.2f} | {m['latency_mean_ms']:.2f} |"
        )

    # Birincil mod için kategori, tarif tipi ve hata analizi dökümü
    primary_mode = list(report["modes"].keys())[0]
    p_data = report["modes"][primary_mode]

    lines += [
        "",
        f"## Kategori Bazlı Sonuçlar (`{primary_mode}`)",
        "",
        "| Kategori | Sorgu | R@1 | R@5 | R@10 | MRR@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat, m in p_data["by_kategori"].items():
        lines.append(
            f"| {cat} | {m['n_queries']} | {m['recall_at_1']*100:.2f}% | "
            f"{m['recall_at_5']*100:.2f}% | {m['recall_at_10']*100:.2f}% | {m['mrr_at_10']:.4f} |"
        )

    lines += [
        "",
        f"## Tarif Tipi ve Zorluk Kırılımı (`{primary_mode}`)",
        "",
        "| Kırılım | Sorgu | R@1 | R@5 | MRR@10 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for tip, m in p_data["by_tarif_tipi"].items():
        lines.append(
            f"| tip: `{tip}` | {m['n_queries']} | {m['recall_at_1']*100:.2f}% | "
            f"{m['recall_at_5']*100:.2f}% | {m['mrr_at_10']:.4f} |"
        )
    for zor, m in p_data["by_zorluk"].items():
        lines.append(
            f"| zorluk: `{zor}` | {m['n_queries']} | {m['recall_at_1']*100:.2f}% | "
            f"{m['recall_at_5']*100:.2f}% | {m['mrr_at_10']:.4f} |"
        )

    err = p_data["error_analysis"]
    lines += [
        "",
        f"## Hata Analizi (`{primary_mode}`)",
        "",
        f"- **Top-1 Hatası**: {err['top1_misses']} / {report['test_query_count']}",
        f"- **Aynı kategori içinde kalan hatalar**: %{err['miss_same_kategori_pct']*100:.1f}",
        f"- **Aynı alt kategori içinde kalan hatalar**: %{err['miss_same_alt_kategori_pct']*100:.1f}",
        f"- **Doğrudan `karistirilan_parcalar` çifti olan hatalar**: %{err['miss_is_confusable_pair_pct']*100:.1f}",
        "",
    ]
    return "\n".join(lines)
