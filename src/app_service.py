"""M07 Gradio arayüzü için durum yönetimi ve HTML kart oluşturucu servis katmanı.

UI mantığını Gradio'dan ayrıştırarak sıfır-Gradio ortamlarında bile uçtan uca test edilmesini sağlar.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .bm25 import BM25Retriever
from .clarifier import (
    UNKNOWN_OPTION_VALUE,
    ClarificationEngine,
    ClarificationSession,
    ClarifyingQuestion,
)
from .hybrid import HybridRetriever
from .media import MediaResolver
from .vector_index import DenseRetriever


EXAMPLE_QUERIES: list[str] = [
    "Klozetin içine durmadan incecik su akıyor, rezervuar dibindeki halka lastik kabarmış",
    "Mutfak musluğunun ucundaki köpürtücü başlığın kenarından yanlara su fışkırıyor",
    "Çalışma sandalyeme oturunca yavaş yavaş en dibe iniyor, siyah orta boru bozuldu",
    "İKEA dolabını kurarken yuvarlak deliğe oturan ve tornavidayla çeyrek tur sıkılan metal parça",
    "Kapı lastiği arıyorum, kışın soğuk hava giriyor",
    "Alçıpan duvara ağır raf asacağım, normal plastik dübel tutmuyor",
]


@dataclass
class UIState:
    session: ClarificationSession | None = None
    active_question: ClarifyingQuestion | None = None
    confidence_level: str = "high"
    clarification_reason: str = ""
    mode_label: str = ""


class HirdavatAppService:
    """Arama (Hibrit RRF veya BM25), M05 Information Gain ve M06 Medya katmanlarını tek serviste birleştirir."""

    def __init__(
        self,
        db_path: str | Path,
        assets_dir: str | Path,
        bm25_index_path: str | Path | None = None,
        vector_index_dir: str | Path | None = None,
        embedder: Any | None = None,
        manifest_path: str | Path | None = None,
        max_questions: int = 3,
    ) -> None:
        self.db_path = Path(db_path)
        if bm25_index_path and Path(bm25_index_path).exists():
            self.bm25 = BM25Retriever.load(self.db_path, bm25_index_path)
        else:
            self.bm25 = BM25Retriever(self.db_path).fit_from_db()

        self.parts_by_id = self.bm25.parts_by_id
        self.categories = sorted({p["kategori"] for p in self.parts_by_id.values()})
        self.media = MediaResolver(assets_dir, manifest_path)
        self.clarifier = ClarificationEngine(self.parts_by_id, max_questions=max_questions)

        self.hybrid: HybridRetriever | None = None
        self.engine_mode = "Yalnızca Türkçe BM25 (BİLGE .npy indeksi bulunamadı)"

        if vector_index_dir and embedder is not None:
            vdir = Path(vector_index_dir)
            if (vdir / "catalog_embeddings.npy").exists() and (vdir / "index_manifest.json").exists():
                dense = DenseRetriever(self.db_path, vdir, embedder)
                self.hybrid = HybridRetriever(dense, self.bm25)
                self.engine_mode = f"Hibrit RRF ({embedder.model_id} + Türkçe BM25)"

    def search_and_init(
        self,
        query: str,
        category_filter: str = "Tümü",
        top_n: int = 12,
    ) -> UIState:
        cleaned = query.strip()
        if not cleaned:
            return UIState(mode_label=self.engine_mode)

        if self.hybrid is not None:
            res = self.hybrid.search(cleaned, top_k=len(self.parts_by_id))
            scored = [
                (h.parca_id, h.rrf_score)
                for h in res.hits
                if category_filter == "Tümü" or h.kategori == category_filter
            ]
            conf_level = res.confidence_level
            reason = res.clarification_reason
            needs_clarif = res.needs_clarification
        else:
            hits = self.bm25.search(cleaned, top_k=len(self.parts_by_id))
            scored = [
                (h.parca_id, h.score)
                for h in hits
                if category_filter == "Tümü" or h.kategori == category_filter
            ]
            # BM25-only modda top-1/top-2 göreli marjına göre güven değerlendir
            if len(scored) >= 2 and scored[0][1] > 0:
                margin = (scored[0][1] - scored[1][1]) / scored[0][1]
                top1_p = self.parts_by_id[scored[0][0]]
                is_conf = scored[1][0] in top1_p.get("karistirilan_parcalar", [])
                needs_clarif = (margin < 0.18) or is_conf
                conf_level = "high" if not needs_clarif else ("medium" if margin >= 0.06 else "low")
                reason = (
                    f"İlk iki aday ({top1_p['standart_ad']} ve {self.parts_by_id[scored[1][0]]['standart_ad']}) sık karıştırılan parçalar."
                    if is_conf
                    else ("İlk adaylar birbirine yakın; ayırt edici soruyla kesinleştirebilirsiniz." if needs_clarif else "")
                )
            else:
                conf_level, reason, needs_clarif = "low", "Yeterli eşleşme bulunamadı.", False

        session = self.clarifier.start_session(cleaned, scored, top_n=top_n)
        question = self.clarifier.select_next_question(session) if needs_clarif else None
        return UIState(
            session=session,
            active_question=question,
            confidence_level=conf_level,
            clarification_reason=reason,
            mode_label=self.engine_mode,
        )

    def answer_question(self, state: UIState, selected_label: str | None) -> UIState:
        if state.session is None or state.active_question is None:
            return state

        selected_value: Any = UNKNOWN_OPTION_VALUE
        if selected_label:
            for opt in state.active_question.options:
                if opt.label == selected_label:
                    selected_value = opt.value
                    break

        self.clarifier.apply_answer(state.session, state.active_question.attribute, selected_value)
        next_q = self.clarifier.select_next_question(state.session)
        new_conf = "high" if next_q is None else "medium"
        return UIState(
            session=state.session,
            active_question=next_q,
            confidence_level=new_conf,
            clarification_reason="" if next_q is None else "Sonuç daraltıldı; isterseniz bir soru daha yanıtlayabilirsiniz.",
            mode_label=self.engine_mode,
        )

    def browse_catalog(self, category: str = "Tümü", search_text: str = "", limit: int = 24) -> list[dict[str, Any]]:
        q = search_text.strip().lower()
        results: list[dict[str, Any]] = []
        for p in self.parts_by_id.values():
            if category != "Tümü" and p["kategori"] != category:
                continue
            if q:
                hay = f"{p['id']} {p['standart_ad']} {' '.join(p['diger_adlar'])} {p['alt_kategori']}".lower()
                if q not in hay:
                    continue
            results.append(p)
        results.sort(key=lambda x: x["id"])
        return results[:limit]

    def render_results_html(self, state: UIState, top_k: int = 3) -> str:
        if state.session is None or not state.session.candidates:
            return (
                '<div style="padding:24px;border:1px dashed #cbd5e1;border-radius:14px;'
                'text-align:center;color:#64748b;background:#f8fafc;">'
                'Yukarıdaki kutuya aradığınız parçayı günlük Türkçe ile tarif edin.'
                '</div>'
            )

        conf_colors = {
            "high": ("#065F46", "#D1FAE5", "Yüksek Güven"),
            "medium": ("#92400E", "#FEF3C7", "Orta Güven — Ayırt Edici Soru Önerilir"),
            "low": ("#991B1B", "#FEE2E2", "Düşük Güven — Ek Bilgi Önerilir"),
        }
        c_fg, c_bg, c_txt = conf_colors.get(state.confidence_level, ("#334155", "#E2E8F0", state.confidence_level))

        banner = (
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;'
            f'gap:8px;padding:10px 14px;border-radius:10px;background:{c_bg};color:{c_fg};'
            f'margin-bottom:14px;font-size:13.5px;font-weight:600;">'
            f'<span style="color:{c_fg};font-weight:700;">{html.escape(c_txt)}</span>'
            f'<span style="color:{c_fg};font-weight:500;">{html.escape(state.clarification_reason)}</span>'
            f'</div>'
        )

        cards: list[str] = [banner]
        for rank, cand in enumerate(state.session.candidates[:top_k], start=1):
            p = cand.part_data
            media = self.media.resolve(cand.parca_id)
            img_tag = (
                f'<img src="{media.to_data_uri()}" alt="{html.escape(p["standart_ad"])}" '
                f'style="width:100%;max-width:230px;aspect-ratio:1/1;object-fit:cover;border-radius:12px;border:1px solid #e2e8f0;display:block;background:#f8fafc;"/>'
                if media is not None
                else ""
            )
            diger = ", ".join(p.get("diger_adlar", []))
            karis = [
                f"{cid}: {self.parts_by_id[cid]['standart_ad']}"
                for cid in p.get("karistirilan_parcalar", [])
                if cid in self.parts_by_id
            ]
            karis_html = (
                f'<div style="margin-top:8px;font-size:12.5px;color:#475569;">'
                f'<strong style="color:#0F172A;">Sık karıştırılanlar:</strong> {html.escape(" · ".join(karis))}</div>'
                if karis
                else ""
            )
            border_color = "#0F766E" if rank == 1 else "#CBD5E1"
            cards.append(
                f'<div style="display:flex;flex-wrap:wrap;gap:16px;padding:16px;margin-bottom:14px;'
                f'border:2px solid {border_color};border-radius:14px;background:#ffffff;'
                f'box-shadow:0 1px 3px rgba(15,23,42,0.06);">'
                f'  <div style="flex:0 0 230px;">{img_tag}</div>'
                f'  <div style="flex:1 1 320px;min-width:260px;">'
                f'    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">'
                f'      <span style="font-size:12px;font-weight:700;color:#0F766E;background:#CCFBF1;padding:3px 10px;border-radius:999px;">'
                f'        #{rank} · {html.escape(p["id"])} · {html.escape(p["kategori"])}'
                f'      </span>'
                f'      <span style="font-size:12.5px;font-weight:700;color:#334155;">Eşleşme: %{cand.prob * 100:.1f}</span>'
                f'    </div>'
                f'    <h3 style="margin:8px 0 4px 0;font-size:20px;color:#0F172A;">{html.escape(p["standart_ad"])}</h3>'
                f'    <div style="font-size:13px;color:#475569;margin-bottom:10px;">'
                f'      <strong style="color:#0F172A;">Halk arasındaki adları:</strong> {html.escape(diger)}'
                f'    </div>'
                f'    <div style="padding:12px 14px;border-radius:10px;background:#F0FDFA;border-left:4px solid #0F766E;margin-bottom:10px;">'
                f'      <div style="font-size:11.5px;font-weight:700;color:#0F766E;text-transform:uppercase;letter-spacing:0.5px;">Hırdavatçıya Ne Diyeceksin?</div>'
                f'      <div style="font-size:15.5px;font-weight:600;color:#0F172A;margin-top:4px;">“{html.escape(p["hirdavatci_cumlesi"])}”</div>'
                f'    </div>'
                f'    <div style="font-size:13.5px;color:#334155;line-height:1.45;margin-bottom:6px;">{html.escape(p["kisa_tanim"])}</div>'
                f'    <div style="font-size:13px;color:#475569;"><strong style="color:#0F172A;">Ölçü / seçim notu:</strong> {html.escape(p["olcu_ve_secim_notu"])}</div>'
                f'    {karis_html}'
                f'  </div>'
                f'</div>'
            )
        return "\n".join(cards)

    def render_catalog_grid_html(self, parts: list[dict[str, Any]]) -> str:
        if not parts:
            return '<div style="padding:20px;color:#64748b;">Eşleşen parça bulunamadı.</div>'
        cards = []
        for p in parts:
            media = self.media.resolve(p["id"])
            img = (
                f'<img src="{media.to_data_uri()}" alt="{html.escape(p["standart_ad"])}" '
                f'style="width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:10px;border:1px solid #e2e8f0;background:#f8fafc;"/>'
                if media
                else ""
            )
            cards.append(
                f'<div style="border:1px solid #e2e8f0;border-radius:12px;padding:12px;background:#fff;">'
                f'{img}'
                f'<div style="font-size:11.5px;color:#0F766E;font-weight:700;margin-top:8px;">{html.escape(p["id"])} · {html.escape(p["alt_kategori"])}</div>'
                f'<div style="font-size:15px;font-weight:700;color:#0F172A;margin:3px 0;">{html.escape(p["standart_ad"])}</div>'
                f'<div style="font-size:12.5px;color:#475569;">“{html.escape(p["hirdavatci_cumlesi"])}”</div>'
                f'</div>'
            )
        return (
            '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px;">'
            + "".join(cards)
            + "</div>"
        )
