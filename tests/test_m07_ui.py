"""M07 arayüz servisi, HTML kart üretimi, etkileşimli soru akışı ve app.py sözdizimi testleri."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app_service import EXAMPLE_QUERIES, HirdavatAppService


def run_tests(db_path: Path, assets_dir: Path, bm25_path: Path, manifest_path: Path) -> None:
    # 1. app.py sözdizimi (AST) doğrulaması
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    ast.parse(app_src)
    print("[AST OK] app.py geçerli Python sözdizimine sahip.")

    # 2. Servis başlatma ve arama + HTML kart doğrulaması
    svc = HirdavatAppService(
        db_path=db_path,
        assets_dir=assets_dir,
        bm25_index_path=bm25_path,
        manifest_path=manifest_path,
    )
    assert len(svc.categories) == 6

    for q in EXAMPLE_QUERIES:
        st = svc.search_and_init(q)
        assert st.session is not None and len(st.session.candidates) >= 3
        html_out = svc.render_results_html(st, top_k=3)
        assert "Hırdavatçıya Ne Diyeceksin?" in html_out
        assert any(
            prefix in html_out
            for prefix in (
                "data:image/webp;base64,",
                "data:image/png;base64,",
                "data:image/jpeg;base64,",
                "data:image/svg+xml;base64,",
            )
        )

    # 3. Belirsiz sorgu -> IG sorusu -> cevaplama -> daraltma akışı
    st_amb = svc.search_and_init("kapı lastiği arıyorum soğuk geliyor")
    assert st_amb.active_question is not None
    q_first = st_amb.active_question
    st_next = svc.answer_question(st_amb, q_first.options[0].label)
    assert st_next.session is not None
    assert len(st_next.session.history) == 1
    assert st_next.session.candidates[0].prob > 0.0
    print(
        f"[UI FLOW OK] Soru: '{q_first.question_text}' -> Cevap: '{q_first.options[0].label}' "
        f"-> Top-1: {st_next.session.candidates[0].standart_ad} (%{st_next.session.candidates[0].prob*100:.1f})"
    )

    # 4. Katalog tarama sekmesi testi
    grid_parts = svc.browse_catalog("Conta ve sızdırmazlık elemanları", "klozet")
    assert len(grid_parts) >= 3
    grid_html = svc.render_catalog_grid_html(grid_parts)
    assert "CON-043" in grid_html

    print("ALL M07 UI SERVICE & APP SYNTAX TESTS PASSED.")


if __name__ == "__main__":
    run_tests(
        ROOT / "data" / "hirdavat_bilge.db",
        ROOT / "assets",
        ROOT / "data" / "index" / "bm25_index.json.gz",
        ROOT / "data" / "image_manifest.json",
    )
