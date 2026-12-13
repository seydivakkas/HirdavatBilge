"""SQLite veritabanı oluşturma ve sorgulama katmanı (HirdavatBilge - M03)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS parts (
    id TEXT PRIMARY KEY,
    kategori TEXT NOT NULL,
    alt_kategori TEXT NOT NULL,
    standart_ad TEXT NOT NULL UNIQUE,
    diger_adlar_json TEXT NOT NULL,
    kisa_tanim TEXT NOT NULL,
    nerede_kullanilir TEXT NOT NULL,
    hirdavatci_cumlesi TEXT NOT NULL,
    olcu_ve_secim_notu TEXT NOT NULL,
    malzeme TEXT NOT NULL,
    baglanti_tipi TEXT NOT NULL,
    hareketli_mi INTEGER NOT NULL,
    su_temasi INTEGER NOT NULL,
    gorunur_mu TEXT NOT NULL,
    ayirt_edici_ozellikler_json TEXT NOT NULL,
    karistirilan_parcalar_json TEXT NOT NULL,
    index_document TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tarifler (
    tarif_id TEXT PRIMARY KEY,
    parca_id TEXT NOT NULL,
    kategori TEXT NOT NULL,
    tarif TEXT NOT NULL,
    tarif_tipi TEXT NOT NULL,
    zorluk TEXT NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('index', 'test')),
    standart_ad_geciyor_mu INTEGER NOT NULL,
    FOREIGN KEY (parca_id) REFERENCES parts(id)
);

CREATE INDEX IF NOT EXISTS idx_parts_kategori ON parts(kategori);
CREATE INDEX IF NOT EXISTS idx_parts_attrs ON parts(malzeme, baglanti_tipi, su_temasi, hareketli_mi);
CREATE INDEX IF NOT EXISTS idx_tarifler_parca_split ON tarifler(parca_id, split);
CREATE INDEX IF NOT EXISTS idx_tarifler_split ON tarifler(split);

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def build_part_document(part: dict[str, Any]) -> str:
    """BİLGE Embedding 1B belge (document) tarafı için zengin Türkçe metin üretir."""
    diger = ", ".join(part.get("diger_adlar", []))
    oz = part.get("ayirt_edici_ozellikler", {})
    hareket = "hareketli" if oz.get("hareketli_mi") else "sabit"
    su = "su temaslı" if oz.get("su_temasi") else "kuru kullanım"
    lines = [
        f"Parça: {part['standart_ad']}",
        f"Diğer adlar: {diger}" if diger else "",
        f"Kategori: {part['kategori']} > {part['alt_kategori']}",
        f"Tanım: {part['kisa_tanim']}",
        f"Kullanım yeri: {part['nerede_kullanilir']}",
        f"Özellikler: malzeme {oz.get('malzeme', '')}, bağlantı {oz.get('baglanti_tipi', '')}, {hareket}, {su}, görünürlük {oz.get('gorunur_mu', '')}",
        f"Ölçü ve seçim: {part['olcu_ve_secim_notu']}",
        f"Hırdavatçı cümlesi: {part['hirdavatci_cumlesi']}",
    ]
    return "\n".join(line for line in lines if line)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_sqlite_db(
    catalog_jsonl: str | Path,
    tarifler_jsonl: str | Path,
    db_path: str | Path,
    overwrite: bool = True,
) -> dict[str, int]:
    """M01 katalog ve M02 tarif dosyalarından SQLite veritabanını oluşturur."""
    catalog_path = Path(catalog_jsonl)
    tarifler_path = Path(tarifler_jsonl)
    out_db = Path(db_path)
    out_db.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and out_db.exists():
        out_db.unlink()

    parts = _read_jsonl(catalog_path)
    tarifler = _read_jsonl(tarifler_path)

    conn = sqlite3.connect(out_db)
    try:
        conn.executescript(SCHEMA_SQL)
        part_rows = []
        for p in parts:
            oz = p["ayirt_edici_ozellikler"]
            part_rows.append(
                (
                    p["id"],
                    p["kategori"],
                    p["alt_kategori"],
                    p["standart_ad"],
                    json.dumps(p["diger_adlar"], ensure_ascii=False),
                    p["kisa_tanim"],
                    p["nerede_kullanilir"],
                    p["hirdavatci_cumlesi"],
                    p["olcu_ve_secim_notu"],
                    oz["malzeme"],
                    oz["baglanti_tipi"],
                    1 if oz["hareketli_mi"] else 0,
                    1 if oz["su_temasi"] else 0,
                    oz["gorunur_mu"],
                    json.dumps(oz, ensure_ascii=False),
                    json.dumps(p["karistirilan_parcalar"], ensure_ascii=False),
                    build_part_document(p),
                )
            )
        conn.executemany(
            """
            INSERT INTO parts (
                id, kategori, alt_kategori, standart_ad, diger_adlar_json,
                kisa_tanim, nerede_kullanilir, hirdavatci_cumlesi, olcu_ve_secim_notu,
                malzeme, baglanti_tipi, hareketli_mi, su_temasi, gorunur_mu,
                ayirt_edici_ozellikler_json, karistirilan_parcalar_json, index_document
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            part_rows,
        )

        tarif_rows = [
            (
                t["tarif_id"],
                t["parca_id"],
                t["kategori"],
                t["tarif"],
                t["tarif_tipi"],
                t["zorluk"],
                t["split"],
                1 if t["standart_ad_geciyor_mu"] else 0,
            )
            for t in tarifler
        ]
        conn.executemany(
            """
            INSERT INTO tarifler (
                tarif_id, parca_id, kategori, tarif, tarif_tipi,
                zorluk, split, standart_ad_geciyor_mu
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            tarif_rows,
        )

        conn.executemany(
            "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
            [
                ("catalog_count", str(len(parts))),
                ("tarif_total_count", str(len(tarifler))),
                ("tarif_index_count", str(sum(1 for t in tarifler if t["split"] == "index"))),
                ("tarif_test_count", str(sum(1 for t in tarifler if t["split"] == "test"))),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "parts": len(parts),
        "tarifler_total": len(tarifler),
        "tarifler_index": sum(1 for t in tarifler if t["split"] == "index"),
        "tarifler_test": sum(1 for t in tarifler if t["split"] == "test"),
    }


class CatalogDB:
    """Salt okunur katalog ve tarif sorgulama yardımcısı."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "CatalogDB":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def get_all_parts(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM parts ORDER BY id").fetchall()
        return [self._hydrate_part(r) for r in rows]

    def get_parts_by_ids(self, part_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        ids = list(part_ids)
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT * FROM parts WHERE id IN ({placeholders})", ids
        ).fetchall()
        return {r["id"]: self._hydrate_part(r) for r in rows}

    def get_tarifler(self, split: str = "index") -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM tarifler WHERE split = ? ORDER BY tarif_id", (split,)
        ).fetchall()
        return [dict(r) for r in rows]

    def set_meta(self, items: dict[str, str]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
            list(items.items()),
        )
        self.conn.commit()

    def get_meta(self) -> dict[str, str]:
        rows = self.conn.execute("SELECT key, value FROM index_meta").fetchall()
        return {r["key"]: r["value"] for r in rows}

    @staticmethod
    def _hydrate_part(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["diger_adlar"] = json.loads(d.pop("diger_adlar_json"))
        d["ayirt_edici_ozellikler"] = json.loads(d.pop("ayirt_edici_ozellikler_json"))
        d["karistirilan_parcalar"] = json.loads(d.pop("karistirilan_parcalar_json"))
        d["hareketli_mi"] = bool(d["hareketli_mi"])
        d["su_temasi"] = bool(d["su_temasi"])
        return d
