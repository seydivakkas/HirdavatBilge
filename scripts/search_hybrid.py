#!/usr/bin/env python3
"""M04 BM25 + BİLGE Embedding 1B (RRF) hibrit arama test ve indeksleme CLI aracı."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bm25 import BM25Retriever
from src.embedder import MODEL_ID, PROMPT_MODES, BilgeEmbedder, DeterministicTestEmbedder
from src.hybrid import HybridRetriever
from src.vector_index import DenseRetriever


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HirdavatBilge M04 BM25 + RRF hibrit arama CLI")
    p.add_argument("query", nargs="?", help="Günlük Türkçe parça tarifi (boşsa etkileşimli mod)")
    p.add_argument("--db", default="data/hirdavat_bilge.db")
    p.add_argument("--index-dir", default="data/index")
    p.add_argument("--bm25-index", default="data/index/bm25_index.json.gz")
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--prompt-mode", default="custom_hirdavat", choices=list(PROMPT_MODES.keys()))
    p.add_argument("--device", default="auto")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--dense-weight", type=float, default=0.65)
    p.add_argument("--bm25-weight", type=float, default=0.35)
    p.add_argument("--bm25-only", action="store_true", help="Yalnızca Türkçe BM25 ile ara")
    p.add_argument("--rebuild-bm25", action="store_true", help="BM25 indeksini yeniden oluştur")
    p.add_argument("--dry-run-mock", action="store_true", help="Dense tarafında çevrimdışı test gömücüsü kullan")
    return p.parse_args()


def load_or_build_bm25(db_path: str, bm25_path: str, rebuild: bool) -> BM25Retriever:
    p = Path(bm25_path)
    if p.exists() and not rebuild:
        return BM25Retriever.load(db_path, p)
    bm25 = BM25Retriever(db_path).fit_from_db()
    bm25.save(p)
    print(f"[BM25] İndeks oluşturuldu ve kaydedildi -> {p}")
    return bm25


def run_query(query: str, bm25: BM25Retriever, hybrid: HybridRetriever | None, top_k: int) -> None:
    t0 = time.perf_counter()
    if hybrid is None:
        hits = bm25.search(query, top_k=top_k)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n[BM25] Sorgu: {query!r} ({ms:.1f} ms)")
        print("-" * 76)
        for rank, h in enumerate(hits, 1):
            print(f"{rank}. [{h.parca_id}] {h.standart_ad} (bm25={h.score:.4f} | kat={h.catalog_score:.2f} | tarif={h.tarif_score:.2f})")
            print(f"   Hırdavatçı cümlesi: {h.hirdavatci_cumlesi}")
        return

    res = hybrid.search(query, top_k=top_k)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[HİBRİT RRF] Sorgu: {query!r} ({ms:.1f} ms)")
    print(
        f"Güven: {res.confidence_level.upper()} (skor={res.confidence_score:.3f}, "
        f"marj={res.top1_top2_margin:.3f}, soru_gerekli={res.needs_clarification})"
    )
    if res.clarification_reason:
        print(f"Not: {res.clarification_reason}")
    print("-" * 76)
    for rank, h in enumerate(res.hits, 1):
        print(
            f"{rank}. [{h.parca_id}] {h.standart_ad} "
            f"(RRF={h.rrf_score:.5f} | Dense=#{h.dense_rank} [{h.dense_score:.3f}] | BM25=#{h.bm25_rank} [{h.bm25_score:.3f}])"
        )
        print(f"   Hırdavatçı cümlesi: {h.hirdavatci_cumlesi}")


def main() -> None:
    args = parse_args()
    bm25 = load_or_build_bm25(args.db, args.bm25_index, args.rebuild_bm25)

    hybrid = None
    if not args.bm25_only:
        embedder = (
            DeterministicTestEmbedder()
            if args.dry_run_mock
            else BilgeEmbedder(model_id=args.model_id, prompt_mode=args.prompt_mode, device=args.device)
        )
        dense = DenseRetriever(args.db, args.index_dir, embedder)
        hybrid = HybridRetriever(
            dense_retriever=dense,
            bm25_retriever=bm25,
            rrf_k=args.rrf_k,
            dense_weight=args.dense_weight,
            bm25_weight=args.bm25_weight,
        )

    if args.query:
        run_query(args.query, bm25, hybrid, args.top_k)
        return

    print("Etkileşimli hibrit arama modu (çıkmak için 'q'):")
    while True:
        try:
            q = input("\nParçayı tarif edin > ").strip()
        except EOFError:
            break
        if not q or q.lower() in {"q", "quit", "exit"}:
            break
        run_query(q, bm25, hybrid, args.top_k)


if __name__ == "__main__":
    main()
