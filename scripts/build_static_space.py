#!/usr/bin/env python3
"""Ücretsiz Hugging Face Static Space (sdk: static) için veri paketi ve varlık derleyici."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import CatalogDB


def compact_bm25_core(core: dict) -> dict:
    return {
        "k1": core["k1"],
        "b": core["b"],
        "n_docs": core["n_docs"],
        "avgdl": round(float(core["avgdl"]), 4),
        "doc_lens": core["doc_lens"],
        "idf": {k: round(float(v), 4) for k, v in core["idf"].items()},
        "postings": core["postings"],
    }


def build_static_space(out_dir: Path) -> None:
    db_path = ROOT / "data" / "hirdavat_bilge.db"
    bm25_path = ROOT / "data" / "index" / "bm25_index.json.gz"
    svg_src_dir = ROOT / "assets" / "svg"

    out_dir.mkdir(parents=True, exist_ok=True)
    data_out = out_dir / "data"
    svg_out = out_dir / "assets" / "svg"
    data_out.mkdir(parents=True, exist_ok=True)
    svg_out.mkdir(parents=True, exist_ok=True)

    with CatalogDB(db_path) as db:
        parts = db.get_all_parts()

    clean_parts = []
    for p in parts:
        clean_parts.append(
            {
                "id": p["id"],
                "kategori": p["kategori"],
                "alt_kategori": p["alt_kategori"],
                "standart_ad": p["standart_ad"],
                "diger_adlar": p["diger_adlar"],
                "kisa_tanim": p["kisa_tanim"],
                "nerede_kullanilir": p["nerede_kullanilir"],
                "hirdavatci_cumlesi": p["hirdavatci_cumlesi"],
                "olcu_ve_secim_notu": p["olcu_ve_secim_notu"],
                "malzeme": p["malzeme"],
                "baglanti_tipi": p["baglanti_tipi"],
                "hareketli_mi": bool(p["hareketli_mi"]),
                "su_temasi": bool(p["su_temasi"]),
                "gorunur_mu": p["gorunur_mu"],
                "karistirilan_parcalar": p["karistirilan_parcalar"],
            }
        )

    with gzip.open(bm25_path, "rt", encoding="utf-8") as f:
        bm25_raw = json.load(f)

    part_id_to_idx = {pid: idx for idx, pid in enumerate(bm25_raw["part_ids"])}
    # Tarif satır indekslerini doğrudan parça indeksine haritala (daha kompakt)
    tarif_part_indices = [part_id_to_idx[pid] for pid in bm25_raw["tarif_parca_ids"]]

    bundle = {
        "version": "1.0",
        "part_count": len(clean_parts),
        "tarif_index_count": len(tarif_part_indices),
        "parts": clean_parts,
        "bm25": {
            "tarif_weight": bm25_raw["tarif_weight"],
            "tarif_top_m": bm25_raw["tarif_top_m"],
            "part_ids": bm25_raw["part_ids"],
            "tarif_part_indices": tarif_part_indices,
            "cat_bm25": compact_bm25_core(bm25_raw["cat_bm25"]),
            "tarif_bm25": compact_bm25_core(bm25_raw["tarif_bm25"]),
        },
    }

    bundle_path = data_out / "static_bundle.json"
    bundle_text = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    bundle_path.write_text(bundle_text, encoding="utf-8")

    # 500 SVG kartını ve mevcut gerçek fotoğrafları (.webp) kopyala
    svg_count = 0
    for svg_file in sorted(svg_src_dir.glob("*.svg")):
        shutil.copy2(svg_file, svg_out / svg_file.name)
        svg_count += 1

    photo_src_dir = ROOT / "assets" / "photos"
    photo_out = out_dir / "assets" / "photos"
    photo_out.mkdir(parents=True, exist_ok=True)
    photo_count = 0
    if photo_src_dir.exists():
        for ext in ("*.webp", "*.png", "*.jpg", "*.jpeg"):
            for img_file in sorted(photo_src_dir.glob(ext)):
                shutil.copy2(img_file, photo_out / img_file.name)
                photo_count += 1

    # Lisans dosyasını kopyala
    shutil.copy2(ROOT / "LICENSE", out_dir / "LICENSE")

    size_kb = bundle_path.stat().st_size / 1024.0
    print(f"[STATIC] bundle -> {bundle_path} ({size_kb:.1f} KB, {len(clean_parts)} parts, {len(tarif_part_indices)} index tarifs)")
    print(f"[STATIC] Photos copied -> {photo_count} | SVGs copied -> {svg_count}")


def main() -> None:
    p = argparse.ArgumentParser(description="HirdavatBilge Static Space veri derleyicisi")
    p.add_argument("--out-dir", default="../hf_static_space_HirdavatBilge")
    args = p.parse_args()
    build_static_space(Path(args.out_dir).resolve())


if __name__ == "__main__":
    main()
