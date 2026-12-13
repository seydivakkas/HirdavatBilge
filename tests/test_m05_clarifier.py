"""M05 Information Gain ayırt edici soru motoru birim + 1.500 test sorgusu simülasyon testi."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bm25 import BM25Retriever
from src.clarifier import CANDIDATE_CHOICE_ATTR, UNKNOWN_OPTION_VALUE, ClarificationEngine, shannon_entropy
from src.db import CatalogDB


def run_tests(db_path: Path, bm25_path: Path) -> None:
    bm25 = BM25Retriever.load(db_path, bm25_path)
    engine = ClarificationEngine(bm25.parts_by_id, max_questions=2)

    # 1. Entropi matematiksel doğrulaması
    assert abs(shannon_entropy([0.5, 0.5]) - 1.0) < 1e-6
    assert abs(shannon_entropy([1.0, 0.0]) - 0.0) < 1e-6

    # 2. Belirsiz sorgu akışı + "Emin değilim" dayanıklılık testi
    hits = bm25.search("kapı lastiği arıyorum soğuk geliyor", top_k=12)
    sess = engine.start_session("kapı lastiği arıyorum soğuk geliyor", [(h.parca_id, h.score) for h in hits])
    q1 = engine.select_next_question(sess)
    assert q1 is not None and q1.info_gain > 0.0
    print(f"[Q1 OK] attr={q1.attribute} | IG={q1.info_gain:.4f} | Soru: {q1.question_text}")
    for opt in q1.options:
        print(f"   - {opt.label} (aday={opt.candidate_count})")

    # Kullanıcı "Emin değilim" derse bir sonraki en yüksek IG sorusuna geçmeli
    engine.apply_answer(sess, q1.attribute, UNKNOWN_OPTION_VALUE)
    q2 = engine.select_next_question(sess)
    assert q2 is not None and q2.attribute != q1.attribute
    print(f"[UNKNOWN FALLBACK OK] Sonraki soru attr={q2.attribute} | IG={q2.info_gain:.4f}")

    # 3. 1.500 görünmeyen `test` sorgusunda gerçek Oracle simülasyonu
    #    (Yalnızca yapısal nitelik soruları sayılır; pairwise candidate_choice kapalı tutularak saf IG ölçülür!)
    with CatalogDB(db_path) as db:
        test_rows = db.get_tarifler(split="test")

    r1_before = 0
    r1_after_attr_only = 0
    r1_after_with_pairwise = 0
    total_q_attr = 0
    total_q_all = 0
    asked_queries = 0

    for row in test_rows:
        gold_id = row["parca_id"]
        gold_part = bm25.parts_by_id[gold_id]
        hits = bm25.search(row["tarif"], top_k=12)
        if hits[0].parca_id == gold_id:
            r1_before += 1

        # A) Yalnızca yapısal nitelik IG soruları (max 2 soru)
        s_attr = engine.start_session(row["tarif"], [(h.parca_id, h.score) for h in hits])
        q_cnt = 0
        while engine.should_ask(s_attr):
            q = engine.select_next_question(s_attr)
            if q is None or q.is_pairwise_fallback:
                break
            q_cnt += 1
            ans_val = gold_part[q.attribute]
            engine.apply_answer(s_attr, q.attribute, ans_val)
        if q_cnt > 0:
            asked_queries += 1
            total_q_attr += q_cnt
        if s_attr.candidates[0].parca_id == gold_id:
            r1_after_attr_only += 1

        # B) Yapısal IG + ikiz parça fallback (max 2 soru)
        s_all = engine.start_session(row["tarif"], [(h.parca_id, h.score) for h in hits])
        while engine.should_ask(s_all):
            q = engine.select_next_question(s_all)
            if q is None:
                break
            total_q_all += 1
            if q.attribute == CANDIDATE_CHOICE_ATTR:
                valid_vals = {o.value for o in q.options}
                ans_val = gold_id if gold_id in valid_vals else UNKNOWN_OPTION_VALUE
            else:
                ans_val = gold_part[q.attribute]
            engine.apply_answer(s_all, q.attribute, ans_val)
        if s_all.candidates[0].parca_id == gold_id:
            r1_after_with_pairwise += 1

    n = len(test_rows)
    print(
        f"[M05 SIM TEST-1500] Başlangıç BM25 R@1={r1_before/n:.4f} ({r1_before}/{n}) -> "
        f"Saf Nitelik IG sonrası R@1={r1_after_attr_only/n:.4f} ({r1_after_attr_only}/{n}, ort. {total_q_attr/n:.2f} soru) -> "
        f"İkiz-Seçim Fallback dahil R@1={r1_after_with_pairwise/n:.4f} ({r1_after_with_pairwise}/{n}, ort. {total_q_all/n:.2f} soru)"
    )
    assert r1_after_attr_only > r1_before, "Saf nitelik IG soruları R@1'i artırmalı!"
    assert r1_after_with_pairwise >= r1_after_attr_only
    print("ALL M05 INFORMATION GAIN TESTS PASSED.")


if __name__ == "__main__":
    run_tests(ROOT / "data" / "hirdavat_bilge.db", ROOT / "data" / "index" / "bm25_index.json.gz")
