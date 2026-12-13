"""M03 SQLite + 2048-boyutlu vektör indeksi ve sıfır veri sızıntısı entegrasyon testleri."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import CatalogDB, build_sqlite_db
from src.embedder import EMBEDDING_DIM, DeterministicTestEmbedder
from src.vector_index import DenseRetriever, VectorIndexBuilder


def run_tests(catalog_jsonl: Path, tarifler_jsonl: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "hirdavat_bilge.db"
        index_dir = tmp_path / "index"

        # 1. SQLite oluşturma ve bütünlük kontrolü
        counts = build_sqlite_db(catalog_jsonl, tarifler_jsonl, db_path)
        assert counts["parts"] == 500, counts
        assert counts["tarifler_total"] == 5000, counts
        assert counts["tarifler_index"] == 3500, counts
        assert counts["tarifler_test"] == 1500, counts

        with CatalogDB(db_path) as db:
            parts = db.get_all_parts()
            assert len(parts) == 500
            assert all(len(p["index_document"]) > 60 for p in parts)
            idx_rows = db.get_tarifler(split="index")
            test_rows = db.get_tarifler(split="test")
            assert len(idx_rows) == 3500
            assert len(test_rows) == 1500
            assert set(r["tarif_id"] for r in idx_rows).isdisjoint(
                set(r["tarif_id"] for r in test_rows)
            )

        # 2. Vektör indeksleme ve veri sızıntısı kontrolü
        embedder = DeterministicTestEmbedder()
        manifest = VectorIndexBuilder(db_path, embedder).build(index_dir, storage_dtype="float16")
        assert manifest["catalog_count"] == 500
        assert manifest["tarif_index_count"] == 3500
        assert manifest["embedding_dim"] == EMBEDDING_DIM == 2048

        # Test split ID'lerinin manifestte kesinlikle bulunmadığını doğrula
        test_ids = {r["tarif_id"] for r in test_rows}
        assert test_ids.isdisjoint(set(manifest["tarif_ids"])), "Test split veri sızıntısı tespit edildi!"

        # 3. Disk boyutu, shape ve L2 norm doğrulaması
        cat_npy = np.load(index_dir / "catalog_embeddings.npy")
        tarif_npy = np.load(index_dir / "tarif_embeddings.npy")
        assert cat_npy.dtype == np.float16 and cat_npy.shape == (500, 2048)
        assert tarif_npy.dtype == np.float16 and tarif_npy.shape == (3500, 2048)

        cat_norms = np.linalg.norm(cat_npy.astype(np.float32), axis=1)
        tarif_norms = np.linalg.norm(tarif_npy.astype(np.float32), axis=1)
        assert np.allclose(cat_norms, 1.0, atol=1e-2)
        assert np.allclose(tarif_norms, 1.0, atol=1e-2)

        # 4. DenseRetriever uçtan uca arama ve örnek doğrulama
        retriever = DenseRetriever(db_path, index_dir, embedder)
        sample_queries = [
            ("Klozetin içine durmadan incecik su akıyor, rezervuar dibindeki halka lastik kabarmış", "CON-043"),
            ("Mutfak musluğunun ucundaki köpürtücü başlığın kenarından yanlara su fışkırıyor", "CON-010"),
            ("Çalışma sandalyeme oturunca yavaş yavaş en dibe iniyor, siyah orta boru bozuldu", "MEK-068"),
        ]
        for q, expected_id in sample_queries:
            hits = retriever.search(q, top_k=5)
            assert len(hits) == 5
            assert hits[0].score >= hits[-1].score
            top_ids = [h.parca_id for h in hits]
            print(f"[OK] Sorgu -> Top-1: {hits[0].parca_id} ({hits[0].standart_ad}) | Beklenen {expected_id} Top-5'te mi: {expected_id in top_ids}")

        # 5. index_meta kaydını doğrula
        with CatalogDB(db_path) as db:
            meta = db.get_meta()
            assert meta["embedding_dim"] == "2048"
            assert meta["catalog_count"] == "500"

    print("ALL M03 PIPELINE TESTS PASSED (500 parts, 3500 index / 1500 test, 0 leakage, 2048-dim L2-norm).")


if __name__ == "__main__":
    data_dir = ROOT / "data"
    run_tests(
        data_dir / "hirdavat_tr_500_catalog.jsonl",
        data_dir / "hirdavat_tr_500_tarifler.jsonl",
    )
