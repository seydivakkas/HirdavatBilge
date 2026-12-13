#!/usr/bin/env python3
"""HirdavatTR-Retrieval (M08) 1.500 görünmeyen test sorgusu değerlendirme CLI aracı."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark import render_markdown_report, run_benchmark_suite
from src.bm25 import BM25Retriever
from src.embedder import MODEL_ID, PROMPT_MODES, BilgeEmbedder, DeterministicTestEmbedder
from src.hybrid import HybridRetriever
from src.vector_index import DenseRetriever


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HirdavatTR-Retrieval (M08) benchmark çalıştırıcı")
    p.add_argument("--db", default="data/hirdavat_bilge.db")
    p.add_argument("--bm25-index", default="data/index/bm25_index.json.gz")
    p.add_argument("--index-dir", default="data/index")
    p.add_argument(
        "--modes",
        nargs="+",
        default=["bm25", "bm25_ig_attr", "bm25_ig"],
        choices=["bm25", "bm25_ig_attr", "bm25_ig", "dense", "hybrid", "hybrid_ig"],
        help="Çalıştırılacak değerlendirme modları",
    )
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--prompt-mode", default="custom_hirdavat", choices=list(PROMPT_MODES.keys()))
    p.add_argument("--device", default="auto")
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--dense-weight", type=float, default=0.65)
    p.add_argument("--bm25-weight", type=float, default=0.35)
    p.add_argument("--max-questions", type=int, default=2)
    p.add_argument("--dry-run-mock", action="store_true")
    p.add_argument("--json-out", default="benchmarks/benchmark_results.json")
    p.add_argument("--md-out", default="benchmarks/BENCHMARK_REPORT.md")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    bm25_path = Path(args.bm25_index)
    bm25 = (
        BM25Retriever.load(args.db, bm25_path)
        if bm25_path.exists()
        else BM25Retriever(args.db).fit_from_db()
    )

    needs_dense = any(m in args.modes for m in ("dense", "hybrid", "hybrid_ig"))
    dense = None
    hybrid = None
    if needs_dense:
        embedder = (
            DeterministicTestEmbedder()
            if args.dry_run_mock
            else BilgeEmbedder(model_id=args.model_id, prompt_mode=args.prompt_mode, device=args.device)
        )
        dense = DenseRetriever(args.db, args.index_dir, embedder)
        hybrid = HybridRetriever(
            dense,
            bm25,
            rrf_k=args.rrf_k,
            dense_weight=args.dense_weight,
            bm25_weight=args.bm25_weight,
        )

    report = run_benchmark_suite(
        db_path=args.db,
        bm25=bm25,
        modes=args.modes,
        dense=dense,
        hybrid=hybrid,
        max_questions=args.max_questions,
    )

    json_out = Path(args.json_out)
    md_out = Path(args.md_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)

    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_markdown_report(report)
    md_out.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"\n[SAVED] JSON -> {json_out} | Markdown -> {md_out}")


if __name__ == "__main__":
    main()
