#!/usr/bin/env python3
"""500 parça için telifsiz teknik SVG kartları ve stüdyo fotoğraf prompt manifesti üretir (M06)."""

from __future__ import annotations

import argparse
import html
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import CatalogDB
from src.media import sync_media_manifest

MATERIAL_PALETTE: dict[str, tuple[str, str, str]] = {
    "metal": ("#334155", "#64748B", "#E2E8F0"),
    "plastik": ("#1D4ED8", "#3B82F6", "#DBEAFE"),
    "kauçuk_silikon": ("#B45309", "#D97706", "#FEF3C7"),
    "karma": ("#0F766E", "#14B8A6", "#CCFBF1"),
    "ahşap": ("#92400E", "#B45309", "#FDE68A"),
}

CATEGORY_SHORT: dict[str, str] = {
    "Kapı ve pencere donanımları": "KAPI & PENCERE",
    "Musluk ve bağlantı parçaları": "MUSLUK & TESİSAT",
    "Mobilya bağlantı elemanları": "MOBİLYA BAĞLANTI",
    "Vida, somun ve sabitleme elemanları": "VİDA & SABİTLEME",
    "Mobilya mekanizmaları": "MOBİLYA MEKANİZMA",
    "Conta ve sızdırmazlık elemanları": "CONTA & SIZDIRMAZLIK",
}

BAGLANTI_TR: dict[str, str] = {
    "vidali_disli": "Vidalı / Dişli",
    "gecmeli_klipsli": "Geçmeli / Klipsli",
    "sikistirmali": "Sıkıştırmalı",
    "yapistirmali": "Yapışkanlı",
    "mekanik_hareketli": "Mekanik Kollu",
}


def _icon_svg(alt_kategori: str, primary: str, accent: str) -> str:
    """29 alt kategori grubu için ayırt edici teknik vektör silueti döndürür."""
    ak = alt_kategori.lower()

    if "o-ring" in ak or "conta" in ak and "fitil" not in ak and "bant" not in ak:
        # Çift halkalı conta / O-ring kesiti
        return (
            f'<circle cx="110" cy="145" r="54" fill="none" stroke="{primary}" stroke-width="18"/>'
            f'<circle cx="110" cy="145" r="54" fill="none" stroke="{accent}" stroke-width="3" stroke-dasharray="8 6"/>'
            f'<line x1="45" y1="145" x2="175" y2="145" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="4 4"/>'
        )
    if "fitil" in ak or "fırça" in ak:
        # Profil / fırça fitil kesiti
        return (
            f'<rect x="52" y="158" width="116" height="18" rx="4" fill="{primary}"/>'
            f'<path d="M62 158 C62 102, 158 102, 158 158" fill="none" stroke="{accent}" stroke-width="14"/>'
            f'<line x1="68" y1="176" x2="68" y2="194" stroke="{primary}" stroke-width="4"/>'
            f'<line x1="90" y1="176" x2="90" y2="194" stroke="{primary}" stroke-width="4"/>'
            f'<line x1="112" y1="176" x2="112" y2="194" stroke="{primary}" stroke-width="4"/>'
            f'<line x1="134" y1="176" x2="134" y2="194" stroke="{primary}" stroke-width="4"/>'
            f'<line x1="152" y1="176" x2="152" y2="194" stroke="{primary}" stroke-width="4"/>'
        )
    if "teflon" in ak or "bant" in ak:
        # Rulo bant şeması
        return (
            f'<circle cx="102" cy="145" r="50" fill="{accent}" opacity="0.25" stroke="{primary}" stroke-width="6"/>'
            f'<circle cx="102" cy="145" r="22" fill="#FFFFFF" stroke="{primary}" stroke-width="5"/>'
            f'<path d="M102 195 L178 195" stroke="{primary}" stroke-width="8" stroke-linecap="round"/>'
        )
    if "kilit" in ak or "silindir" in ak:
        # Euro silindir barel kesiti
        return (
            f'<circle cx="110" cy="118" r="28" fill="{primary}"/>'
            f'<rect x="94" y="132" width="32" height="58" rx="14" fill="{primary}"/>'
            f'<circle cx="110" cy="118" r="8" fill="#FFFFFF"/>'
            f'<rect x="106" y="122" width="8" height="32" rx="3" fill="#FFFFFF"/>'
        )
    if "kol, rozet" in ak:
        # Kapı kolu + rozet
        return (
            f'<circle cx="80" cy="145" r="28" fill="{primary}"/>'
            f'<rect x="76" y="136" width="96" height="18" rx="9" fill="{accent}"/>'
            f'<circle cx="80" cy="145" r="7" fill="#FFFFFF"/>'
        )
    if "menteşe" in ak:
        # Yaprak / tas menteşe
        return (
            f'<rect x="54" y="96" width="44" height="98" rx="6" fill="{primary}"/>'
            f'<rect x="122" y="96" width="44" height="98" rx="6" fill="{accent}"/>'
            f'<rect x="100" y="90" width="20" height="110" rx="8" fill="#1E293B"/>'
            f'<circle cx="76" cy="120" r="6" fill="#FFFFFF"/>'
            f'<circle cx="76" cy="170" r="6" fill="#FFFFFF"/>'
            f'<circle cx="144" cy="120" r="6" fill="#FFFFFF"/>'
            f'<circle cx="144" cy="170" r="6" fill="#FFFFFF"/>'
        )
    if "ray" in ak or "makara" in ak:
        # Çekmece / sürgü rayı + bilya
        return (
            f'<rect x="46" y="126" width="128" height="38" rx="6" fill="{primary}"/>'
            f'<rect x="64" y="135" width="96" height="20" rx="4" fill="{accent}"/>'
            f'<circle cx="82" cy="145" r="5" fill="#FFFFFF"/>'
            f'<circle cx="110" cy="145" r="5" fill="#FFFFFF"/>'
            f'<circle cx="138" cy="145" r="5" fill="#FFFFFF"/>'
        )
    if "piston" in ak or "amortisör" in ak or "stoper" in ak:
        # Gazlı piston / amortisör
        return (
            f'<line x1="56" y1="178" x2="164" y2="112" stroke="{primary}" stroke-width="18" stroke-linecap="round"/>'
            f'<line x1="120" y1="138" x2="170" y2="108" stroke="{accent}" stroke-width="8" stroke-linecap="round"/>'
            f'<circle cx="54" cy="180" r="9" fill="#FFFFFF" stroke="{primary}" stroke-width="4"/>'
            f'<circle cx="170" cy="108" r="8" fill="#FFFFFF" stroke="{accent}" stroke-width="4"/>'
        )
    if "boru" in ak or "fleks" in ak or "sifon" in ak:
        # 90 derece tesisat dirseği / boru ek parçası
        return (
            f'<path d="M68 188 L68 130 Q68 106 92 106 L160 106" fill="none" stroke="{primary}" stroke-width="26" stroke-linecap="butt"/>'
            f'<rect x="50" y="176" width="36" height="14" rx="3" fill="{accent}"/>'
            f'<rect x="148" y="88" width="14" height="36" rx="3" fill="{accent}"/>'
        )
    if "batarya" in ak or "rezervuar" in ak:
        # Kartuş / batarya valfi
        return (
            f'<rect x="82" y="114" width="56" height="72" rx="10" fill="{primary}"/>'
            f'<rect x="98" y="88" width="24" height="30" rx="4" fill="{accent}"/>'
            f'<circle cx="98" cy="166" r="7" fill="#FFFFFF"/>'
            f'<circle cx="122" cy="166" r="7" fill="#FFFFFF"/>'
        )
    if "somun" in ak or "pul" in ak:
        # Altıgen somun
        return (
            f'<polygon points="110,92 156,118 156,172 110,198 64,172 64,118" fill="{primary}"/>'
            f'<circle cx="110" cy="145" r="24" fill="#FFFFFF" stroke="{accent}" stroke-width="5"/>'
        )
    if "vida" in ak or "civata" in ak or "dübel" in ak or "çivi" in ak:
        # Vida / cıvata / dübel dikey kesiti
        return (
            f'<rect x="80" y="92" width="60" height="20" rx="4" fill="{primary}"/>'
            f'<rect x="98" y="112" width="24" height="72" fill="{accent}"/>'
            f'<polygon points="98,184 122,184 110,202" fill="{accent}"/>'
            f'<line x1="94" y1="128" x2="126" y2="122" stroke="{primary}" stroke-width="3"/>'
            f'<line x1="94" y1="146" x2="126" y2="140" stroke="{primary}" stroke-width="3"/>'
            f'<line x1="94" y1="164" x2="126" y2="158" stroke="{primary}" stroke-width="3"/>'
        )
    if "köşebent" in ak or "gönye" in ak:
        # L köşebent
        return (
            f'<path d="M72 96 L72 184 L160 184" fill="none" stroke="{primary}" stroke-width="24" stroke-linejoin="miter"/>'
            f'<circle cx="72" cy="116" r="5" fill="#FFFFFF"/>'
            f'<circle cx="72" cy="148" r="5" fill="#FFFFFF"/>'
            f'<circle cx="116" cy="184" r="5" fill="#FFFFFF"/>'
            f'<circle cx="144" cy="184" r="5" fill="#FFFFFF"/>'
        )
    # Genel mobilya bağlantısı / tutucu şeması
    return (
        f'<rect x="62" y="102" width="96" height="86" rx="14" fill="{primary}" opacity="0.16" stroke="{primary}" stroke-width="5"/>'
        f'<circle cx="110" cy="145" r="24" fill="{accent}"/>'
        f'<circle cx="110" cy="145" r="9" fill="#FFFFFF"/>'
    )


def render_part_svg(part: dict) -> str:
    pid = part["id"]
    malzeme = part["malzeme"]
    primary, accent, soft_bg = MATERIAL_PALETTE.get(malzeme, ("#334155", "#64748B", "#E2E8F0"))
    cat_badge = CATEGORY_SHORT.get(part["kategori"], part["kategori"].upper())

    title_lines = textwrap.wrap(part["standart_ad"], width=24)[:2]
    sub_lines = textwrap.wrap(part["alt_kategori"], width=34)[:2]
    diger_str = ", ".join(part["diger_adlar"][:2])
    diger_lines = textwrap.wrap(diger_str, width=38)[:1]

    title_svg = "\n".join(
        f'<text x="236" y="{134 + i * 32}" font-family="DejaVu Sans, Arial, sans-serif" '
        f'font-size="24" font-weight="700" fill="#0F172A">{html.escape(line)}</text>'
        for i, line in enumerate(title_lines)
    )
    sub_y = 134 + len(title_lines) * 32 + 6
    sub_svg = "\n".join(
        f'<text x="236" y="{sub_y + i * 20}" font-family="DejaVu Sans, Arial, sans-serif" '
        f'font-size="14" fill="#475569">{html.escape(line)}</text>'
        for i, line in enumerate(sub_lines)
    )
    diger_svg = (
        f'<text x="236" y="{sub_y + len(sub_lines) * 20 + 18}" font-family="DejaVu Sans, Arial, sans-serif" '
        f'font-size="13" fill="#64748B">Halk adı: {html.escape(diger_lines[0])}</text>'
        if diger_lines
        else ""
    )

    badges = [
        f"Malzeme: {malzeme.replace('_', ' / ')}",
        BAGLANTI_TR.get(part["baglanti_tipi"], part["baglanti_tipi"]),
        "Su temaslı" if part["su_temasi"] else "Kuru kullanım",
        "Hareketli" if part["hareketli_mi"] else "Sabit",
    ]
    badge_elems = []
    bx = 236
    by = 292
    for b_text in badges:
        bw = max(86, len(b_text) * 7 + 20)
        if bx + bw > 616:
            bx = 236
            by += 32
        badge_elems.append(
            f'<rect x="{bx}" y="{by}" width="{bw}" height="24" rx="12" fill="{soft_bg}" stroke="{accent}" stroke-width="1"/>'
            f'<text x="{bx + bw / 2:.1f}" y="{by + 16}" text-anchor="middle" '
            f'font-family="DejaVu Sans, Arial, sans-serif" font-size="11.5" font-weight="600" fill="{primary}">'
            f'{html.escape(b_text)}</text>'
        )
        bx += bw + 8

    icon = _icon_svg(part["alt_kategori"], primary, accent)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="640" height="400" viewBox="0 0 640 400" role="img" aria-label="{html.escape(part['standart_ad'])}">
  <defs>
    <pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse">
      <path d="M 20 0 L 0 0 0 20" fill="none" stroke="#E2E8F0" stroke-width="0.8"/>
    </pattern>
  </defs>
  <rect width="640" height="400" rx="18" fill="#F8FAFC"/>
  <rect x="14" y="14" width="612" height="372" rx="14" fill="url(#grid)" stroke="#CBD5E1" stroke-width="1.5"/>
  <rect x="14" y="14" width="612" height="48" rx="14" fill="{primary}"/>
  <rect x="14" y="42" width="612" height="20" fill="{primary}"/>
  <text x="34" y="44" font-family="DejaVu Sans, Arial, sans-serif" font-size="13" font-weight="700" letter-spacing="1" fill="#F8FAFC">{html.escape(cat_badge)}</text>
  <rect x="520" y="25" width="90" height="26" rx="13" fill="#FFFFFF" opacity="0.18"/>
  <text x="565" y="43" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="13" font-weight="700" fill="#FFFFFF">{html.escape(pid)}</text>

  <rect x="30" y="82" width="180" height="270" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  {icon}
  <text x="120" y="330" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#64748B">TEKNİK ŞEMA KARTI</text>

  {title_svg}
  {sub_svg}
  {diger_svg}

  <line x1="236" y1="276" x2="604" y2="276" stroke="#CBD5E1" stroke-width="1"/>
  {"".join(badge_elems)}

  <text x="604" y="374" text-anchor="end" font-family="DejaVu Sans, Arial, sans-serif" font-size="10.5" fill="#94A3B8">Hırdavatçıya Ne Diyeceğim? · HirdavatTR-500</text>
</svg>
'''


def build_photo_prompt_record(part: dict) -> dict:
    return {
        "parca_id": part["id"],
        "standart_ad": part["standart_ad"],
        "kategori": part["kategori"],
        "alt_kategori": part["alt_kategori"],
        "target_filename": f"assets/photos/{part['id']}.webp",
        "studio_prompt_tr": (
            f"Beyaz stüdyo arka planında tek başına {part['standart_ad']} ({part['malzeme'].replace('_', ' ')} malzeme), "
            f"net ürün fotoğrafı, yumuşak gölge, yazısız, etiket yok, 1:1 kare kadraj."
        ),
        "wikimedia_query": f"{part['standart_ad']} OR {part['diger_adlar'][0]}" if part["diger_adlar"] else part["standart_ad"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="HirdavatBilge M06 500 teknik SVG kartı ve görsel manifesti üretici")
    p.add_argument("--db", default="data/hirdavat_bilge.db")
    p.add_argument("--assets-dir", default="assets")
    p.add_argument("--manifest", default="data/image_manifest.json")
    p.add_argument("--prompts-out", default="data/image_prompts_500.jsonl")
    args = p.parse_args()

    assets_dir = Path(args.assets_dir)
    svg_dir = assets_dir / "svg"
    photos_dir = assets_dir / "photos"
    svg_dir.mkdir(parents=True, exist_ok=True)
    photos_dir.mkdir(parents=True, exist_ok=True)
    (photos_dir / ".gitkeep").write_text("", encoding="utf-8")

    with CatalogDB(args.db) as db:
        parts = db.get_all_parts()

    prompts_path = Path(args.prompts_out)
    prompts_path.parent.mkdir(parents=True, exist_ok=True)

    with prompts_path.open("w", encoding="utf-8") as pf:
        for part in parts:
            svg_code = render_part_svg(part)
            (svg_dir / f"{part['id']}.svg").write_text(svg_code, encoding="utf-8")
            pf.write(json.dumps(build_photo_prompt_record(part), ensure_ascii=False) + "\n")

    manifest = sync_media_manifest(args.db, assets_dir, args.manifest)
    print(
        f"[M06 OK] {manifest['svg_card_count']} SVG kartı + {manifest['photo_count']} gerçek fotoğraf "
        f"(eksik={manifest['missing_count']}) -> {args.manifest}"
    )


if __name__ == "__main__":
    main()
