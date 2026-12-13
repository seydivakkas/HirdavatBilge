"""M04 BM25 + RRF hibrit arama ve 1.500 görünmeyen test sorgusu değerlendirme paketi."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bm25 import BM25Retriever, tokenize_tr
from src.db import CatalogDB
from src.embedder import DeterministicTestEmbedder
from src.hybrid import HybridRetriever
from src.vector_index import DenseRetriever, VectorIndexBuilder


def run_tests(db_path: Path) -> None:
    # 1. Türkçe belirteçleme ve yumuşama/ASCII-katlama testi
    toks = tokenize_tr("Mutfak musluğunun ucundaki perlatör contası kaçırıyor 3/4")
    assert "musluk" in toks, toks
    assert "perlator" in toks, toks
    assert "conta" in toks, toks
    assert "3/4" in toks, toks

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        bm25_file = tmp_path / "bm25_index.json.gz"
        vec_dir = tmp_path / "vec_index"

        # 2. BM25 oluşturma, diske kaydetme ve geri yükleme testi
        t0 = time.perf_counter()
        bm25 = BM25Retriever(db_path).fit_from_db()
        bm25.save(bm25_file)
        bm25_loaded = BM25Retriever.load(db_path, bm25_file)
        build_s = time.perf_counter() - t0
        assert len(bm25_loaded.part_ids) == 500
        assert len(bm25_loaded.tarif_ids) == 3500
        print(f"[BM25] Build+Save+Load OK ({build_s:.2f}s, size={bm25_file.stat().st_size / 1024:.1f} KB)")

        # 3. 1.500 görünmeyen `test` sorgusu üzerinde gerçek BM25 taban (baseline) ölçümü
        with CatalogDB(db_path) as db:
            test_rows = db.get_tarifler(split="test")
        assert len(test_rows) == 1500
        test_ids = {r["tarif_id"] for r in test_rows}
        assert test_ids.isdisjoint(set(bm25_loaded.tarif_ids)), "BM25 indeksinde test sızıntısı!"

        r1 = r3 = r5 = r10 = 0
        mrr10 = 0.0
        t_eval = time.perf_counter()
        for row in test_rows:
            hits = bm25_loaded.search(row["tarif"], top_k=10)
            pred_ids = [h.parca_id for h in hits]
            gold = row["parca_id"]
            if gold in pred_ids:
                rank = pred_ids.index(gold) + 1
                if rank <= 1:
                    r1 += 1
                if rank <= 3:
                    r3 += 1
                if rank <= 5:
                    r5 += 1
                if rank <= 10:
                    r10 += 1
                    mrr10 += 1.0 / rank
        eval_s = time.perf_counter() - t_eval
        avg_ms = (eval_s / len(test_rows)) * 1000.0
        print(
            f"[BM25 REAL TEST-1500] R@1={r1/1500:.4f} ({r1}/1500) | "
            f"R@3={r3/1500:.4f} | R@5={r5/1500:.4f} | R@10={r10/1500:.4f} | "
            f"MRR@10={mrr10/1500:.4f} | avg={avg_ms:.2f} ms/sorgu"
        )

        # 4. RRF Hibrit + Confidence Threshold uçtan uca entegrasyon testi
        embedder = DeterministicTestEmbedder()
        VectorIndexBuilder(db_path, embedder).build(vec_dir, storage_dtype="float16")
        dense = DenseRetriever(db_path, vec_dir, embedder)
        hybrid = HybridRetriever(dense, bm25_loaded)

        res1 = hybrid.search("Klozetin içine durmadan incecik su akıyor, rezervuar dibindeki halka lastik kabarmış", top_k=5)
        assert res1.hits[0].parca_id == "CON-043", res1.hits[0]
        assert res1.confidence_level in ("high", "medium", "low")
        print(
            f"[HYBRID OK] Top-1: {res1.hits[0].parca_id} ({res1.hits[0].standart_ad}) | "
            f"conf={res1.confidence_level} ({res1.confidence_score:.3f}), needs_clarif={res1.needs_clarification}"
        )

        # Karıştırılan parça / belirsiz sorgu güven testi
        res2 = hybrid.search("kapı lastiği arıyorum soğuk geliyor", top_k=5)
        assert res2.needs_clarification is True, res2
        print(
            f"[CLARIFY HOOK OK] Belirsiz sorgu -> conf={res2.confidence_level}, "
            f"needs_clarif={res2.needs_clarification}, sebep={res2.clarification_reason}"
        )

        # Sıfır BM25 eşleşmesi (anlamsız/nadir token) durumunda RRF çökmeme testi
        res3 = hybrid.search("zzzzxxxxqqqq", top_k=5)
        assert len(res3.hits) == 5

    print("ALL M04 BM25 & HYBRID RRF TESTS PASSED.")


if __name__ == "__main__":
    db_file = ROOT / "data" / "hirdavat_bilge.db"
    run_tests(db_file)
