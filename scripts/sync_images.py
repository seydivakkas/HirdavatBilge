#!/usr/bin/env python3
"""`assets/photos/` dizinine eklenen gerçek parça fotoğraflarını doğrular, manifesti ve SQLite'ı günceller."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.media import sync_media_manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Gerçek fotoğraf / SVG görsel manifest senkronizasyonu")
    p.add_argument("--db", default="data/hirdavat_bilge.db")
    p.add_argument("--assets-dir", default="assets")
    p.add_argument("--manifest", default="data/image_manifest.json")
    p.add_argument("--photo-license", default="All Rights Reserved")
    p.add_argument("--photo-attribution", default="Kullanıcı / Açık Lisans Fotoğraf")
    args = p.parse_args()

    manifest = sync_media_manifest(
        db_path=args.db,
        assets_dir=args.assets_dir,
        manifest_out=args.manifest,
        photo_license=args.photo_license,
        photo_attribution=args.photo_attribution,
    )
    print(
        f"[SYNC OK] Toplam={manifest['total_parts']} | Gerçek fotoğraf={manifest['photo_count']} | "
        f"SVG kart={manifest['svg_card_count']} | Eksik={manifest['missing_count']}"
    )


if __name__ == "__main__":
    main()
