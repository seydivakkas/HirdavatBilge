#!/usr/bin/env python3
"""M04 + M05 etkileşimli arama ve Information Gain ayırt edici soru CLI demosu."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bm25 import BM25Retriever
from src.clarifier import ClarificationEngine
from src.embedder import MODEL_ID, PROMPT_MODES, BilgeEmbedder, DeterministicTestEmbedder
from src.hybrid import HybridRetriever
from src.vector_index import DenseRetriever


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HirdavatBilge M05 etkileşimli ayırt edici soru demosu")
    p.add_argument("--db", default="data/hirdavat_bilge.db")
    p.add_argument("--index-dir", default="data/index")
    p.add_argument("--bm25-index", default="data/index/bm25_index.json.gz")
    p.add_argument("--bm25-only", action="store_true", help="Yalnızca BM25 + M05 ile çalıştır")
    p.add_argument("--dry-run-mock", action="store_true")
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--prompt-mode", default="custom_hirdavat", choices=list(PROMPT_MODES.keys()))
    p.add_argument("--device", default="auto")
    p.add_argument("--max-questions", type=int, default=3)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    bm25_path = Path(args.bm25_index)
    bm25 = (
        BM25Retriever.load(args.db, bm25_path)
        if bm25_path.exists()
        else BM25Retriever(args.db).fit_from_db()
    )

    hybrid = None
    if not args.bm25_only:
        embedder = (
            DeterministicTestEmbedder()
            if args.dry_run_mock
            else BilgeEmbedder(model_id=args.model_id, prompt_mode=args.prompt_mode, device=args.device)
        )
        dense = DenseRetriever(args.db, args.index_dir, embedder)
        hybrid = HybridRetriever(dense, bm25)

    engine = ClarificationEngine(bm25.parts_by_id, max_questions=args.max_questions)
    print("Hırdavatçıya Ne Diyeceğim? (M05 Etkileşimli Mod — çıkmak için 'q')")

    while True:
        try:
            q = input("\nParçayı tarif edin > ").strip()
        except EOFError:
            break
        if not q or q.lower() in {"q", "quit", "exit"}:
            break

        if hybrid is not None:
            res = hybrid.search(q, top_k=12)
            scored = [(h.parca_id, h.rrf_score) for h in res.hits]
        else:
            hits = bm25.search(q, top_k=12)
            scored = [(h.parca_id, h.score) for h in hits]

        session = engine.start_session(q, scored, top_n=12)

        while engine.should_ask(session):
            question = engine.select_next_question(session)
            if question is None:
                break
            print(f"\n[Soru | IG={question.info_gain:.3f} bit | H={question.current_entropy:.3f}] {question.question_text}")
            for idx, opt in enumerate(question.options, 1):
                print(f"  {idx}) {opt.label}")
            ans = input("Seçiminiz (numara) > ").strip()
            if not ans.isdigit() or not (1 <= int(ans) <= len(question.options)):
                break
            chosen = question.options[int(ans) - 1]
            engine.apply_answer(session, question.attribute, chosen.value)

        print("\nEn olası sonuçlar:")
        for rank, cand in enumerate(session.candidates[:3], 1):
            p = cand.part_data
            print(f"  {rank}. [{cand.parca_id}] {cand.standart_ad} (olasılık=%{cand.prob * 100:.1f})")
            print(f"     Hırdavatçıya ne diyeceksin: \"{p['hirdavatci_cumlesi']}\"")
            print(f"     Ölçü / seçim notu: {p['olcu_ve_secim_notu']}")


if __name__ == "__main__":
    main()
