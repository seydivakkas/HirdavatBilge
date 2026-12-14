"""M06 parça görselleri bütünlük, XML geçerliliği ve fotoğraf önceliği test paketi."""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.media import MediaResolver, sync_media_manifest


def run_tests(db_path: Path, assets_dir: Path, manifest_path: Path, prompts_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["total_parts"] == 500, manifest
    assert manifest["missing_count"] == 0, manifest
    assert manifest["svg_card_count"] + manifest["photo_count"] == 500

    # 1. Tüm 500 SVG dosyasının geçerli XML olduğunu doğrula
    svg_files = sorted((assets_dir / "svg").glob("*.svg"))
    assert len(svg_files) == 500, f"Expected 500 SVGs, got {len(svg_files)}"
    for sf in svg_files:
        tree = ET.parse(sf)
        root = tree.getroot()
        assert root.tag.endswith("svg"), sf

    # 2. Prompt manifesti 500 kayıt kontrolü
    prompt_lines = [l for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(prompt_lines) == 500

    # 3. SQLite `part_images` tablosu 500 kayıt kontrolü
    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM part_images").fetchone()[0]
    conn.close()
    assert count == 500, f"part_images expected 500, got {count}"

    # 4. Gerçek fotoğraf önceliği (override) testi
    with tempfile.TemporaryDirectory() as tmp:
        t_assets = Path(tmp) / "assets"
        shutil.copytree(assets_dir / "svg", t_assets / "svg")
        (t_assets / "photos").mkdir(parents=True, exist_ok=True)
        t_db = Path(tmp) / "test.db"
        shutil.copy2(db_path, t_db)
        t_manifest = Path(tmp) / "image_manifest.json"

        # CON-043 için örnek gerçek .png bırak ve SVG'yi ezdiğini doğrula
        (t_assets / "photos" / "CON-043.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")
        m2 = sync_media_manifest(t_db, t_assets, t_manifest)
        assert m2["photo_count"] == 1 and m2["svg_card_count"] == 499

        resolver = MediaResolver(t_assets, t_manifest)
        hit_photo = resolver.resolve("CON-043")
        hit_svg = resolver.resolve("KAP-001")
        assert hit_photo is not None and hit_photo.media_type == "photo"
        assert hit_svg is not None and hit_svg.media_type == "svg_card"
        assert hit_svg.to_data_uri().startswith("data:image/svg+xml;base64,")

    print("ALL M06 MEDIA TESTS PASSED (500/500 valid SVGs, 500 photo prompts, SQLite part_images=500, photo-override OK).")


if __name__ == "__main__":
    proj = ROOT
    out_db = proj / "data" / "hirdavat_bilge.db"
    run_tests(
        out_db,
        proj / "assets",
        proj / "data" / "image_manifest.json",
        proj / "data" / "image_prompts_500.jsonl",
    )
