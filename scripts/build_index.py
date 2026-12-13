#!/usr/bin/env python3
"""SQLite veritabanı ve BİLGE Embedding 1B vektör indeksini tek komutla oluşturur (M03)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import build_sqlite_db
from src.embedder import MODEL_ID, PROMPT_MODES, BilgeEmbedder, DeterministicTestEmbedder
from src.vector_index import VectorIndexBuilder


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HirdavatBilge M03 SQLite + BİLGE vektör indeks oluşturucu")
    p.add_argument("--catalog", default="data/hirdavat_tr_500_catalog.jsonl", help="M01 katalog JSONL yolu")
    p.add_argument("--tarifler", default="data/hirdavat_tr_500_tarifler.jsonl", help="M02 tarifler JSONL yolu")
    p.add_argument("--db", default="data/hirdavat_bilge.db", help="Çıktı SQLite veritabanı yolu")
    p.add_argument("--index-dir", default="data/index", help="Vektör indeks klasörü")
    p.add_argument("--model-id", default=MODEL_ID, help="Hugging Face model kimliği")
    p.add_argument(
        "--prompt-mode",
        default="custom_hirdavat",
        choices=list(PROMPT_MODES.keys()),
        help="Sorgu yönerge modu",
    )
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--batch-size", type=int, default=32, help="Kodlama yığın boyutu")
    p.add_argument("--dtype", default="float16", choices=["float16", "float32"], help="Disk depolama veri tipi")
    p.add_argument("--skip-db", action="store_true", help="Mevcut SQLite veritabanını yeniden oluşturma")
    p.add_argument(
        "--dry-run-mock",
        action="store_true",
        help="Model indirmeden 2048 boyutlu deterministik test gömücüsü ile hattı doğrula",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    if not args.skip_db:
        counts = build_sqlite_db(args.catalog, args.tarifler, args.db, overwrite=True)
        print(
            f"[DB] {args.db} oluşturuldu -> {counts['parts']} parça, "
            f"{counts['tarifler_total']} tarif (index={counts['tarifler_index']}, test={counts['tarifler_test']})"
        )

    if args.dry_run_mock:
        embedder = DeterministicTestEmbedder()
        print("[EMBEDDER] Çevrimdışı deterministik test gömücüsü kullanılıyor (2048 boyut).")
    else:
        embedder = BilgeEmbedder(
            model_id=args.model_id,
            prompt_mode=args.prompt_mode,
            device=args.device,
        )
        print(
            f"[EMBEDDER] {embedder.model_id} yüklendi "
            f"(device={embedder.device}, prompt_mode={embedder.prompt_mode})"
        )

    builder = VectorIndexBuilder(args.db, embedder)
    manifest = builder.build(args.index_dir, batch_size=args.batch_size, storage_dtype=args.dtype)
    elapsed = time.perf_counter() - t0
    print(
        f"[INDEX] {args.index_dir} hazır ({elapsed:.2f} sn) -> "
        f"katalog={manifest['catalog_count']}x{manifest['embedding_dim']}, "
        f"tarif_index={manifest['tarif_index_count']}x{manifest['embedding_dim']}, "
        f"dtype={manifest['storage_dtype']}"
    )


if __name__ == "__main__":
    main()
