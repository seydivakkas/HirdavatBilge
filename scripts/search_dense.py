#!/usr/bin/env python3
"""M03 BİLGE Embedding 1B yoğun vektör araması için komut satırı test aracı."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.embedder import MODEL_ID, PROMPT_MODES, BilgeEmbedder, DeterministicTestEmbedder
from src.vector_index import DenseRetriever


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HirdavatBilge M03 yoğun (dense) arama testi")
    p.add_argument("query", nargs="?", help="Günlük Türkçe parça tarifi (boş bırakılırsa etkileşimli mod)")
    p.add_argument("--db", default="data/hirdavat_bilge.db", help="SQLite veritabanı yolu")
    p.add_argument("--index-dir", default="data/index", help="Vektör indeks klasörü")
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--prompt-mode", default="custom_hirdavat", choices=list(PROMPT_MODES.keys()))
    p.add_argument("--device", default="auto")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--tarif-weight", type=float, default=0.65)
    p.add_argument("--dry-run-mock", action="store_true")
    return p.parse_args()


def print_hits(query: str, retriever: DenseRetriever, top_k: int) -> None:
    t0 = time.perf_counter()
    hits = retriever.search(query, top_k=top_k)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"\nSorgu: {query!r} ({ms:.1f} ms)")
    print("-" * 72)
    for rank, h in enumerate(hits, start=1):
        print(
            f"{rank}. [{h.parca_id}] {h.standart_ad} "
            f"(skor={h.score:.4f} | katalog={h.catalog_score:.4f} | tarif={h.tarif_score:.4f})"
        )
        print(f"   Kategori: {h.kategori} > {h.alt_kategori}")
        print(f"   Hırdavatçı cümlesi: {h.hirdavatci_cumlesi}")
        print(f"   En yakın tarif: {h.best_matched_tarif}")


def main() -> None:
    args = parse_args()
    embedder = (
        DeterministicTestEmbedder()
        if args.dry_run_mock
        else BilgeEmbedder(model_id=args.model_id, prompt_mode=args.prompt_mode, device=args.device)
    )
    retriever = DenseRetriever(
        db_path=args.db,
        index_dir=args.index_dir,
        embedder=embedder,
        tarif_weight=args.tarif_weight,
    )

    if args.query:
        print_hits(args.query, retriever, args.top_k)
        return

    print("Etkileşimli arama modu (çıkmak için boş enter veya 'q'):")
    while True:
        try:
            q = input("\nParçayı tarif edin > ").strip()
        except EOFError:
            break
        if not q or q.lower() in {"q", "quit", "exit"}:
            break
        print_hits(q, retriever, args.top_k)


if __name__ == "__main__":
    main()
