"""Parça görselleri çözümleme, manifest ve SQLite `part_images` yönetimi (HirdavatBilge - M06)."""

from __future__ import annotations

import base64
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PHOTO_EXTENSIONS = (".webp", ".png", ".jpg", ".jpeg")

PART_IMAGES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS part_images (
    parca_id TEXT PRIMARY KEY,
    rel_path TEXT NOT NULL,
    media_type TEXT NOT NULL CHECK (media_type IN ('photo', 'svg_card')),
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    license TEXT NOT NULL,
    attribution TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    FOREIGN KEY (parca_id) REFERENCES parts(id)
);
"""


@dataclass
class PartMedia:
    parca_id: str
    path: Path
    rel_path: str
    media_type: str  # "photo" | "svg_card"
    license: str
    attribution: str

    def to_data_uri(self) -> str:
        raw = self.path.read_bytes()
        ext = self.path.suffix.lower()
        mime = {
            ".svg": "image/svg+xml",
            ".webp": "image/webp",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
        }.get(ext, "application/octet-stream")
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{b64}"


def ensure_part_images_table(db_path: str | Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(PART_IMAGES_SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


class MediaResolver:
    """Her parça için önce gerçek fotoğrafı (`assets/photos/`), yoksa teknik SVG kartı (`assets/svg/`) çözer."""

    def __init__(self, assets_dir: str | Path, manifest_path: str | Path | None = None) -> None:
        self.assets_dir = Path(assets_dir)
        self.photos_dir = self.assets_dir / "photos"
        self.svg_dir = self.assets_dir / "svg"
        self.manifest: dict[str, dict[str, Any]] = {}
        if manifest_path and Path(manifest_path).exists():
            data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            self.manifest = data.get("items", {})

    def resolve(self, parca_id: str) -> PartMedia | None:
        meta = self.manifest.get(parca_id, {})
        for ext in PHOTO_EXTENSIONS:
            candidate = self.photos_dir / f"{parca_id}{ext}"
            if candidate.exists():
                return PartMedia(
                    parca_id=parca_id,
                    path=candidate,
                    rel_path=f"assets/photos/{candidate.name}",
                    media_type="photo",
                    license=meta.get("license", "user-provided"),
                    attribution=meta.get("attribution", ""),
                )

        svg_path = self.svg_dir / f"{parca_id}.svg"
        if svg_path.exists():
            return PartMedia(
                parca_id=parca_id,
                path=svg_path,
                rel_path=f"assets/svg/{svg_path.name}",
                media_type="svg_card",
                license="CC0-1.0",
                attribution="HirdavatBilge Teknik Kart (Otomatik Vektör)",
            )
        return None


def sync_media_manifest(
    db_path: str | Path,
    assets_dir: str | Path,
    manifest_out: str | Path,
    photo_license: str = "All Rights Reserved",
    photo_attribution: str = "Kullanıcı / Açık Lisans Fotoğraf",
) -> dict[str, Any]:
    """`assets/photos/` ve `assets/svg/` dizinlerini tarayıp manifest + SQLite `part_images` tablosunu günceller."""
    ensure_part_images_table(db_path)
    resolver = MediaResolver(assets_dir)
    now = datetime.now(timezone.utc).isoformat()

    conn = sqlite3.connect(db_path)
    try:
        part_ids = [r[0] for r in conn.execute("SELECT id FROM parts ORDER BY id").fetchall()]
        items: dict[str, dict[str, Any]] = {}
        rows_to_upsert: list[tuple[Any, ...]] = []
        photo_count = 0
        svg_count = 0
        missing: list[str] = []

        for pid in part_ids:
            media = resolver.resolve(pid)
            if media is None:
                missing.append(pid)
                continue
            if media.media_type == "photo":
                photo_count += 1
                lic = photo_license
                attr = photo_attribution
                w, h = 512, 512
            else:
                svg_count += 1
                lic = "CC0-1.0"
                attr = "HirdavatBilge Teknik Kart"
                w, h = 640, 400

            items[pid] = {
                "parca_id": pid,
                "rel_path": media.rel_path,
                "media_type": media.media_type,
                "width": w,
                "height": h,
                "license": lic,
                "attribution": attr,
            }
            rows_to_upsert.append((pid, media.rel_path, media.media_type, w, h, lic, attr, now))

        conn.executemany(
            """
            INSERT OR REPLACE INTO part_images (
                parca_id, rel_path, media_type, width, height, license, attribution, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_upsert,
        )
        conn.commit()
    finally:
        conn.close()

    manifest = {
        "updated_at_utc": now,
        "total_parts": len(part_ids),
        "photo_count": photo_count,
        "svg_card_count": svg_count,
        "missing_count": len(missing),
        "missing_ids": missing,
        "items": items,
    }
    out = Path(manifest_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
