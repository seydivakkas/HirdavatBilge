"""Çift katmanlı (katalog + günlük tarif) NumPy vektör indeksi ve kosinüs arama motoru (M03)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .db import CatalogDB
from .embedder import EmbedderProtocol, l2_normalize


@dataclass
class DenseSearchHit:
    parca_id: str
    standart_ad: str
    kategori: str
    alt_kategori: str
    score: float
    catalog_score: float
    tarif_score: float
    best_matched_tarif: str
    hirdavatci_cumlesi: str
    kisa_tanim: str


class VectorIndexBuilder:
    """500 katalog belgesi + 3.500 `index` tarifini vektörleştirip diske kaydeder.

    `split == 'test'` olan 1.500 tarif kesinlikle indekse dahil edilmez (sıfır veri sızıntısı).
    """

    def __init__(self, db_path: str | Path, embedder: EmbedderProtocol) -> None:
        self.db_path = Path(db_path)
        self.embedder = embedder

    def build(
        self,
        index_dir: str | Path,
        batch_size: int = 32,
        storage_dtype: str = "float16",
    ) -> dict[str, Any]:
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np_dtype = np.float16 if storage_dtype == "float16" else np.float32

        with CatalogDB(self.db_path) as db:
            parts = db.get_all_parts()
            index_tarifler = db.get_tarifler(split="index")

            part_ids = [p["id"] for p in parts]
            part_docs = [p["index_document"] for p in parts]

            tarif_ids = [t["tarif_id"] for t in index_tarifler]
            tarif_parca_ids = [t["parca_id"] for t in index_tarifler]
            tarif_texts = [t["tarif"] for t in index_tarifler]

            cat_vecs = l2_normalize(self.embedder.encode_documents(part_docs, batch_size=batch_size))
            tarif_vecs = l2_normalize(
                self.embedder.encode_documents(tarif_texts, batch_size=batch_size)
            )

            assert cat_vecs.shape == (len(parts), self.embedder.dim)
            assert tarif_vecs.shape == (len(index_tarifler), self.embedder.dim)

            np.save(out_dir / "catalog_embeddings.npy", cat_vecs.astype(np_dtype))
            np.save(out_dir / "tarif_embeddings.npy", tarif_vecs.astype(np_dtype))

            manifest = {
                "model_id": self.embedder.model_id,
                "prompt_mode": self.embedder.prompt_mode,
                "embedding_dim": int(self.embedder.dim),
                "storage_dtype": storage_dtype,
                "built_at_utc": datetime.now(timezone.utc).isoformat(),
                "catalog_count": len(part_ids),
                "tarif_index_count": len(tarif_ids),
                "part_ids": part_ids,
                "tarif_ids": tarif_ids,
                "tarif_parca_ids": tarif_parca_ids,
            }
            (out_dir / "index_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            db.set_meta(
                {
                    "embedding_model_id": self.embedder.model_id,
                    "embedding_prompt_mode": self.embedder.prompt_mode,
                    "embedding_dim": str(self.embedder.dim),
                    "embedding_storage_dtype": storage_dtype,
                    "index_built_at_utc": manifest["built_at_utc"],
                }
            )

        return manifest


class DenseRetriever:
    """Katalog + günlük tarif vektörleri üzerinde birleşik kosinüs benzerliği araması."""

    def __init__(
        self,
        db_path: str | Path,
        index_dir: str | Path,
        embedder: EmbedderProtocol,
        tarif_weight: float = 0.65,
        tarif_top_m: int = 2,
    ) -> None:
        self.db_path = Path(db_path)
        self.index_dir = Path(index_dir)
        self.embedder = embedder
        self.tarif_weight = float(tarif_weight)
        self.tarif_top_m = int(tarif_top_m)

        manifest_path = self.index_dir / "index_manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.part_ids: list[str] = self.manifest["part_ids"]
        self.tarif_ids: list[str] = self.manifest["tarif_ids"]
        self.tarif_parca_ids: list[str] = self.manifest["tarif_parca_ids"]
        self.part_id_to_idx = {pid: idx for idx, pid in enumerate(self.part_ids)}

        # RAM'de hızlı matris çarpımı için float32'ye açıp L2 normalize ediyoruz (~32 MB)
        self.cat_vecs = l2_normalize(np.load(self.index_dir / "catalog_embeddings.npy"))
        self.tarif_vecs = l2_normalize(np.load(self.index_dir / "tarif_embeddings.npy"))

        # Her parça için tarif satır indekslerini önceden grupla
        self.part_to_tarif_rows: list[np.ndarray] = []
        grouped: dict[int, list[int]] = {i: [] for i in range(len(self.part_ids))}
        for row_idx, pid in enumerate(self.tarif_parca_ids):
            grouped[self.part_id_to_idx[pid]].append(row_idx)
        for i in range(len(self.part_ids)):
            self.part_to_tarif_rows.append(np.asarray(grouped[i], dtype=np.int32))

        with CatalogDB(self.db_path) as db:
            self.parts_by_id = {p["id"]: p for p in db.get_all_parts()}
            self.tarif_text_by_id = {
                t["tarif_id"]: t["tarif"] for t in db.get_tarifler(split="index")
            }

    def score_all_parts(self, query: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Tüm 500 parça için (birleşik, katalog, tarif) kosinüs skorlarını döndürür."""
        q_vec = self.embedder.encode_queries([query])[0]  # (2048,)
        cat_scores = self.cat_vecs @ q_vec  # (500,)
        tarif_raw_scores = self.tarif_vecs @ q_vec  # (3500,)

        n_parts = len(self.part_ids)
        tarif_scores = np.zeros(n_parts, dtype=np.float32)
        best_tarif_texts: list[str] = [""] * n_parts

        for p_idx, rows in enumerate(self.part_to_tarif_rows):
            if rows.size == 0:
                continue
            vals = tarif_raw_scores[rows]
            best_local = int(np.argmax(vals))
            best_tarif_texts[p_idx] = self.tarif_text_by_id[self.tarif_ids[int(rows[best_local])]]
            if self.tarif_top_m <= 1 or vals.size == 1:
                tarif_scores[p_idx] = float(vals[best_local])
            else:
                m = min(self.tarif_top_m, vals.size)
                top_m_vals = np.partition(vals, -m)[-m:]
                tarif_scores[p_idx] = float(np.mean(top_m_vals))

        w = self.tarif_weight
        combined = w * tarif_scores + (1.0 - w) * cat_scores
        return combined, cat_scores, tarif_scores, best_tarif_texts

    def search(self, query: str, top_k: int = 5) -> list[DenseSearchHit]:
        combined, cat_scores, tarif_scores, best_tarifs = self.score_all_parts(query)
        k = min(top_k, len(self.part_ids))
        top_indices = np.argsort(-combined)[:k]

        hits: list[DenseSearchHit] = []
        for idx in top_indices:
            i = int(idx)
            pid = self.part_ids[i]
            part = self.parts_by_id[pid]
            hits.append(
                DenseSearchHit(
                    parca_id=pid,
                    standart_ad=part["standart_ad"],
                    kategori=part["kategori"],
                    alt_kategori=part["alt_kategori"],
                    score=float(combined[i]),
                    catalog_score=float(cat_scores[i]),
                    tarif_score=float(tarif_scores[i]),
                    best_matched_tarif=best_tarifs[i],
                    hirdavatci_cumlesi=part["hirdavatci_cumlesi"],
                    kisa_tanim=part["kisa_tanim"],
                )
            )
        return hits
