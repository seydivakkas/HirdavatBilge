#!/usr/bin/env python3
"""Hırdavatçıya Ne Diyeceğim? — Yerel Gradio Kullanıcı Arayüzü (M07).

Sıfır üretici LLM: Tüm arama sonuçları, ayırt edici sorular ve hırdavatçı cümleleri
doğrulanmış HirdavatTR-500 kataloğu + BİLGE Embedding 1B + BM25 RRF + Information Gain ile üretilir.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import gradio as gr

from src.app_service import EXAMPLE_QUERIES, HirdavatAppService, UIState
from src.embedder import MODEL_ID, BilgeEmbedder, DeterministicTestEmbedder


def create_service(
    db_path: str,
    assets_dir: str,
    bm25_index: str,
    vector_index_dir: str,
    manifest_path: str,
    use_bilge: bool = True,
    dry_run_mock: bool = False,
    device: str = "auto",
) -> HirdavatAppService:
    embedder = None
    vdir = Path(vector_index_dir)
    has_vectors = (vdir / "catalog_embeddings.npy").exists() and (vdir / "index_manifest.json").exists()

    if has_vectors:
        if dry_run_mock:
            embedder = DeterministicTestEmbedder()
        elif use_bilge:
            try:
                embedder = BilgeEmbedder(model_id=MODEL_ID, prompt_mode="custom_hirdavat", device=device)
            except Exception as exc:
                print(f"[UYARI] BİLGE Embedding 1B yüklenemedi ({exc}). Yalnızca Türkçe BM25 moduyla devam ediliyor.")
                embedder = None

    return HirdavatAppService(
        db_path=db_path,
        assets_dir=assets_dir,
        bm25_index_path=bm25_index,
        vector_index_dir=vector_index_dir if embedder is not None else None,
        embedder=embedder,
        manifest_path=manifest_path,
    )


def _make_theme():
    return gr.themes.Soft(primary_hue="teal", neutral_hue="slate")


def _is_gradio_6_plus() -> bool:
    try:
        return int(str(gr.__version__).split(".", 1)[0]) >= 6
    except Exception:
        return False


def build_demo(service: HirdavatAppService) -> gr.Blocks:
    blocks_kwargs: dict[str, object] = {"title": "Hırdavatçıya Ne Diyeceğim?"}
    if not _is_gradio_6_plus():
        blocks_kwargs["theme"] = _make_theme()
    with gr.Blocks(**blocks_kwargs) as demo:
        state_var = gr.State(UIState(mode_label=service.engine_mode))

        gr.HTML(
            f"""
            <div style="padding:18px 22px;border-radius:16px;background:linear-gradient(135deg,#0F172A,#134E4A);color:#F8FAFC;margin-bottom:10px;">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
                <div>
                  <h1 style="margin:0;font-size:26px;color:#FFFFFF;">Hırdavatçıya Ne Diyeceğim?</h1>
                  <p style="margin:4px 0 0 0;font-size:14.5px;color:#CCFBF1;">Adını bilmiyorsan tarif et. · 500 Parça · Sıfır Üretici LLM</p>
                </div>
                <div style="padding:6px 12px;border-radius:999px;background:rgba(255,255,255,0.14);font-size:12.5px;font-weight:600;color:#E2E8F0;">
                  Motor: {service.engine_mode}
                </div>
              </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Parça Bul"):
                with gr.Row():
                    query_box = gr.Textbox(
                        label="Parçayı kendi sözlerinle tarif et",
                        placeholder="Örn: Mutfak musluğunun ucundaki süzgecin kenarından su fışkırıyor...",
                        lines=2,
                        scale=4,
                    )
                    category_dd = gr.Dropdown(
                        choices=["Tümü"] + service.categories,
                        value="Tümü",
                        label="Kategori filtresi (isteğe bağlı)",
                        scale=1,
                    )
                with gr.Row():
                    search_btn = gr.Button("Parçayı Bul", variant="primary", scale=2)
                    clear_btn = gr.Button("Temizle", variant="secondary", scale=1)

                gr.Examples(
                    examples=[[q] for q in EXAMPLE_QUERIES],
                    inputs=[query_box],
                    label="Örnek günlük tarifler (tek tıkla dene)",
                )

                with gr.Group(visible=False) as clarif_group:
                    clarif_md = gr.Markdown()
                    clarif_radio = gr.Radio(choices=[], label="Seçiminiz")
                    with gr.Row():
                        answer_btn = gr.Button("Cevapla ve Sonucu Daralt", variant="primary")
                        skip_btn = gr.Button("Emin Değilim / Soruyu Atla", variant="secondary")

                results_html = gr.HTML(value=service.render_results_html(UIState()))

                def _format_question_ui(st: UIState):
                    if st.active_question is None:
                        return (
                            gr.update(visible=False),
                            "",
                            gr.update(choices=[], value=None),
                            service.render_results_html(st, top_k=3),
                            st,
                        )
                    q = st.active_question
                    md = (
                        f"### Ayırt Edici Soru (Information Gain: `{q.info_gain:.2f} bit`)\n"
                        f"**{q.question_text}**"
                    )
                    labels = [o.label for o in q.options]
                    return (
                        gr.update(visible=True),
                        md,
                        gr.update(choices=labels, value=labels[0] if labels else None),
                        service.render_results_html(st, top_k=3),
                        st,
                    )

                def on_search(q: str, cat: str):
                    st = service.search_and_init(q, category_filter=cat)
                    return _format_question_ui(st)

                def on_answer(st: UIState, chosen_label: str | None):
                    st2 = service.answer_question(st, chosen_label)
                    return _format_question_ui(st2)

                def on_skip(st: UIState):
                    st2 = service.answer_question(st, None)
                    return _format_question_ui(st2)

                def on_clear():
                    empty = UIState(mode_label=service.engine_mode)
                    return (
                        "",
                        "Tümü",
                        gr.update(visible=False),
                        "",
                        gr.update(choices=[], value=None),
                        service.render_results_html(empty),
                        empty,
                    )

                search_btn.click(
                    on_search,
                    inputs=[query_box, category_dd],
                    outputs=[clarif_group, clarif_md, clarif_radio, results_html, state_var],
                )
                query_box.submit(
                    on_search,
                    inputs=[query_box, category_dd],
                    outputs=[clarif_group, clarif_md, clarif_radio, results_html, state_var],
                )
                answer_btn.click(
                    on_answer,
                    inputs=[state_var, clarif_radio],
                    outputs=[clarif_group, clarif_md, clarif_radio, results_html, state_var],
                )
                skip_btn.click(
                    on_skip,
                    inputs=[state_var],
                    outputs=[clarif_group, clarif_md, clarif_radio, results_html, state_var],
                )
                clear_btn.click(
                    on_clear,
                    outputs=[query_box, category_dd, clarif_group, clarif_md, clarif_radio, results_html, state_var],
                )

            with gr.Tab("Katalogda Gezin (500 Parça)"):
                with gr.Row():
                    browse_cat = gr.Dropdown(
                        choices=["Tümü"] + service.categories,
                        value="Tümü",
                        label="Kategori",
                    )
                    browse_q = gr.Textbox(
                        label="Parça adı, halk adı veya kod ara",
                        placeholder="Örn: CON-043, minifiks, perlatör...",
                    )
                browse_html = gr.HTML(
                    value=service.render_catalog_grid_html(service.browse_catalog("Tümü", "", limit=24))
                )

                def on_browse(cat: str, q: str):
                    return service.render_catalog_grid_html(service.browse_catalog(cat, q, limit=30))

                browse_cat.change(on_browse, inputs=[browse_cat, browse_q], outputs=[browse_html])
                browse_q.change(on_browse, inputs=[browse_cat, browse_q], outputs=[browse_html])

            with gr.Tab("Mimari (Sıfır LLM)"):
                gr.Markdown(
                    """
                    ### Nasıl Çalışır?
                    Bu uygulama **hiçbir üretici büyük dil modeli (LLM)** kullanmaz; halüsinasyon riski olmadan tüm yanıtları doğrulanmış 500 parçalık **HirdavatTR-500** kataloğundan getirir:

                    1. **BİLGE Embedding 1B (`BILGEM-AI/Bilge-embedding-1B`)**: Günlük Türkçe tarifinizi 2048 boyutlu anlamsal vektöre çevirir.
                    2. **Türkçe Okapi BM25**: Eklemeli Türkçe kelimeleri ve ölçüleri (`1/2`, `3/4`, `35 mm`) milisaniyeler içinde eşler.
                    3. **Reciprocal Rank Fusion (RRF)**: Yoğun ve sözcüksel sıralamaları birleştirir; güven eşiği düşükse veya ilk iki aday sık karıştırılan parçalarsa ayırt edici soru mekanizmasını açar.
                    4. **Information Gain (Shannon Entropi Azalımı)**: Katalog nitelikleri üzerinden en yüksek bilgi kazancını veren soruyu seçer ve cevabınıza göre sıralamayı anında daraltır.
                    """
                )

    return demo


def main() -> None:
    p = argparse.ArgumentParser(description="Hırdavatçıya Ne Diyeceğim? Gradio Arayüzü (M07)")
    p.add_argument("--db", default=os.environ.get("HIRDAVAT_DB", "data/hirdavat_bilge.db"))
    p.add_argument("--assets-dir", default=os.environ.get("HIRDAVAT_ASSETS", "assets"))
    p.add_argument("--bm25-index", default=os.environ.get("HIRDAVAT_BM25", "data/index/bm25_index.json.gz"))
    p.add_argument("--index-dir", default=os.environ.get("HIRDAVAT_INDEX_DIR", "data/index"))
    p.add_argument("--manifest", default=os.environ.get("HIRDAVAT_MANIFEST", "data/image_manifest.json"))
    p.add_argument("--bm25-only", action="store_true", help="BİLGE modelini yüklemeden yalnızca BM25 ile başlat")
    p.add_argument("--dry-run-mock", action="store_true", help="Test gömücüsü ile hibrit modu dene")
    p.add_argument("--device", default="auto")
    p.add_argument("--host", default="0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    args = p.parse_args()

    service = create_service(
        db_path=args.db,
        assets_dir=args.assets_dir,
        bm25_index=args.bm25_index,
        vector_index_dir=args.index_dir,
        manifest_path=args.manifest,
        use_bilge=not args.bm25_only,
        dry_run_mock=args.dry_run_mock,
        device=args.device,
    )
    demo = build_demo(service)
    launch_kwargs: dict[str, object] = {
        "server_name": args.host,
        "server_port": args.port,
        "share": args.share,
    }
    if _is_gradio_6_plus():
        launch_kwargs["theme"] = _make_theme()
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
