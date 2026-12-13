"""Türkçe odaklı Okapi BM25 indeksleyici ve arama motoru (HirdavatBilge - M04)."""

from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .db import CatalogDB

_TOKEN_RE = re.compile(r"[0-9a-zçğıöşü]+(?:/[0-9]+)?", re.IGNORECASE)

_TR_ASCII_MAP = str.maketrans(
    {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
    }
)

_STOPWORDS = frozenset(
    {
        "ve", "veya", "ile", "icin", "için", "ama", "fakat", "gibi", "daha",
        "çok", "cok", "bir", "bu", "şu", "su", "o", "da", "de", "mi", "mı",
        "mu", "mü", "ne", "var", "yok", "olan", "olarak", "abi", "usta",
        "hani", "ya", "lazım", "lazim", "arıyorum", "ariyorum", "istiyorum",
        "soruyorum", "hatırlıyorum", "hatirliyorum", "versene", "tane",
    }
)

# Yaygın Türkçe çekim ekleri (hafif kural tabanlı gövdeleme; en uzundan kısaya)
_SUFFIXES = (
    "larından", "lerinden", "larındaki", "lerindeki", "lardaki", "lerdeki",
    "larını", "lerini", "larına", "lerine", "lardan", "lerden", "larıyla",
    "leriyle", "sından", "sinden", "ndaki", "ndeki", "ındaki", "indeki",
    "undaki", "ündeki", "ları", "leri", "ndan", "nden", "sını", "sini",
    "sunu", "sünü", "sına", "sine", "daki", "deki", "taki", "teki",
    "ıyla", "iyle", "uyla", "üyle", "ların", "lerin", "ının", "inin",
    "unun", "ünün", "ndan", "nden", "dan", "den", "tan", "ten", "lar",
    "ler", "lık", "lik", "luk", "lük", "sız", "siz", "suz", "süz",
    "nın", "nin", "nun", "nün", "ını", "ini", "unu", "ünü", "ına",
    "ine", "una", "üne", "yla", "yle", "da", "de", "ta", "te", "ın",
    "in", "un", "ün", "sı", "si", "su", "sü", "yı", "yi", "yu", "yü",
    "ya", "ye", "na", "ne", "la", "le", "lı", "li", "lu", "lü",
)


def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def _light_stem_tr(token: str) -> str:
    """Türkçe eklemeli biçimbirimler için hafif, aşırı kesmeyen gövdeleme."""
    if len(token) < 5 or any(ch.isdigit() for ch in token):
        return token
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            stem = token[: -len(suf)]
            # Yumuşama normalizasyonu (musluğun -> musluk, kapağı -> kapak)
            if stem.endswith("ğ"):
                stem = stem[:-1] + "k"
            return stem
    return token


def tokenize_tr(text: str) -> list[str]:
    """Türkçe küçük harf, hafif gövdeleme ve ASCII-katlama destekli belirteçleyici."""
    lowered = tr_lower(text)
    raw_tokens = _TOKEN_RE.findall(lowered)
    out: list[str] = []
    for tok in raw_tokens:
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        stem = _light_stem_tr(tok)
        folded = stem.translate(_TR_ASCII_MAP)
        out.append(folded)
        # Uzun bileşik/orijinal kelimeyi de (farklıysa) koru
        tok_folded = tok.translate(_TR_ASCII_MAP)
        if tok_folded != folded and len(tok_folded) >= 4:
            out.append(tok_folded)
    return out


class _OkapiBM25Core:
    """Saf Python + NumPy Okapi BM25 çekirdeği."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.n_docs: int = 0
        self.avgdl: float = 0.0
        self.doc_lens: list[int] = []
        self.idf: dict[str, float] = {}
        self.postings: dict[str, list[tuple[int, int]]] = {}

    def fit(self, tokenized_docs: list[list[str]]) -> "_OkapiBM25Core":
        self.n_docs = len(tokenized_docs)
        self.doc_lens = [len(d) for d in tokenized_docs]
        self.avgdl = sum(self.doc_lens) / max(1, self.n_docs)
        df: Counter[str] = Counter()
        postings: dict[str, list[tuple[int, int]]] = {}

        for doc_idx, tokens in enumerate(tokenized_docs):
            tf = Counter(tokens)
            for term, freq in tf.items():
                df[term] += 1
                postings.setdefault(term, []).append((doc_idx, freq))

        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self.postings = postings
        return self

    def score_all(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not query_tokens or self.n_docs == 0:
            return scores

        k1 = self.k1
        b = self.b
        avgdl = self.avgdl or 1.0
        doc_lens = self.doc_lens

        for term, q_freq in Counter(query_tokens).items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[term]:
                dl = doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[doc_idx] += q_freq * idf * (tf * (k1 + 1.0)) / denom
        return scores

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "n_docs": self.n_docs,
            "avgdl": self.avgdl,
            "doc_lens": self.doc_lens,
            "idf": self.idf,
            "postings": self.postings,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "_OkapiBM25Core":
        obj = cls(k1=data["k1"], b=data["b"])
        obj.n_docs = int(data["n_docs"])
        obj.avgdl = float(data["avgdl"])
        obj.doc_lens = [int(x) for x in data["doc_lens"]]
        obj.idf = {k: float(v) for k, v in data["idf"].items()}
        obj.postings = {
            k: [(int(d), int(f)) for d, f in v] for k, v in data["postings"].items()
        }
        return obj


@dataclass
class BM25Hit:
    parca_id: str
    standart_ad: str
    kategori: str
    alt_kategori: str
    score: float
    catalog_score: float
    tarif_score: float
    best_matched_tarif: str
    hirdavatci_cumlesi: str


class BM25Retriever:
    """Çift katmanlı (500 katalog + 3.500 index tarif) Türkçe BM25 arama motoru."""

    def __init__(
        self,
        db_path: str | Path,
        k1: float = 1.5,
        b: float = 0.75,
        tarif_weight: float = 0.55,
        tarif_top_m: int = 2,
    ) -> None:
        self.db_path = Path(db_path)
        self.k1 = float(k1)
        self.b = float(b)
        self.tarif_weight = float(tarif_weight)
        self.tarif_top_m = int(tarif_top_m)

        self.part_ids: list[str] = []
        self.tarif_ids: list[str] = []
        self.tarif_parca_ids: list[str] = []
        self.part_id_to_idx: dict[str, int] = {}
        self.part_to_tarif_rows: list[np.ndarray] = []
        self.parts_by_id: dict[str, dict[str, Any]] = {}
        self.tarif_text_by_id: dict[str, str] = {}

        self.cat_bm25 = _OkapiBM25Core(k1=k1, b=b)
        self.tarif_bm25 = _OkapiBM25Core(k1=k1, b=b)

    def _hydrate_lookup_tables(self) -> None:
        self.part_id_to_idx = {pid: i for i, pid in enumerate(self.part_ids)}
        grouped: dict[int, list[int]] = {i: [] for i in range(len(self.part_ids))}
        for row_idx, pid in enumerate(self.tarif_parca_ids):
            grouped[self.part_id_to_idx[pid]].append(row_idx)
        self.part_to_tarif_rows = [
            np.asarray(grouped[i], dtype=np.int32) for i in range(len(self.part_ids))
        ]
        with CatalogDB(self.db_path) as db:
            self.parts_by_id = {p["id"]: p for p in db.get_all_parts()}
            self.tarif_text_by_id = {
                t["tarif_id"]: t["tarif"] for t in db.get_tarifler(split="index")
            }

    def fit_from_db(self) -> "BM25Retriever":
        """SQLite veritabanından yalnızca 500 parça ve 3.500 `index` tarifini indeksler."""
        with CatalogDB(self.db_path) as db:
            parts = db.get_all_parts()
            index_tarifler = db.get_tarifler(split="index")

        self.part_ids = [p["id"] for p in parts]
        self.tarif_ids = [t["tarif_id"] for t in index_tarifler]
        self.tarif_parca_ids = [t["parca_id"] for t in index_tarifler]

        # Alan ağırlıklandırması: standart_ad ve diger_adlar 2x tekrar ile vurgulanır
        cat_tokens: list[list[str]] = []
        for p in parts:
            boosted = (
                f"{p['standart_ad']} {p['standart_ad']} "
                f"{' '.join(p['diger_adlar'])} {' '.join(p['diger_adlar'])} "
                f"{p['index_document']}"
            )
            cat_tokens.append(tokenize_tr(boosted))

        tarif_tokens = [tokenize_tr(t["tarif"]) for t in index_tarifler]

        self.cat_bm25.fit(cat_tokens)
        self.tarif_bm25.fit(tarif_tokens)
        self._hydrate_lookup_tables()
        return self

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "tarif_weight": self.tarif_weight,
            "tarif_top_m": self.tarif_top_m,
            "part_ids": self.part_ids,
            "tarif_ids": self.tarif_ids,
            "tarif_parca_ids": self.tarif_parca_ids,
            "cat_bm25": self.cat_bm25.to_dict(),
            "tarif_bm25": self.tarif_bm25.to_dict(),
        }
        with gzip.open(out, "wt", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        return out

    @classmethod
    def load(cls, db_path: str | Path, index_path: str | Path) -> "BM25Retriever":
        with gzip.open(index_path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        obj = cls(
            db_path=db_path,
            k1=data["k1"],
            b=data["b"],
            tarif_weight=data["tarif_weight"],
            tarif_top_m=data["tarif_top_m"],
        )
        obj.part_ids = data["part_ids"]
        obj.tarif_ids = data["tarif_ids"]
        obj.tarif_parca_ids = data["tarif_parca_ids"]
        obj.cat_bm25 = _OkapiBM25Core.from_dict(data["cat_bm25"])
        obj.tarif_bm25 = _OkapiBM25Core.from_dict(data["tarif_bm25"])
        obj._hydrate_lookup_tables()
        return obj

    def score_all_parts(self, query: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        q_tokens = tokenize_tr(query)
        cat_raw = self.cat_bm25.score_all(q_tokens)
        tarif_raw = self.tarif_bm25.score_all(q_tokens)

        n_parts = len(self.part_ids)
        tarif_scores = np.zeros(n_parts, dtype=np.float32)
        best_tarifs: list[str] = [""] * n_parts

        for p_idx, rows in enumerate(self.part_to_tarif_rows):
            if rows.size == 0:
                continue
            vals = tarif_raw[rows]
            best_local = int(np.argmax(vals))
            if vals[best_local] > 0.0:
                best_tarifs[p_idx] = self.tarif_text_by_id[self.tarif_ids[int(rows[best_local])]]
            if self.tarif_top_m <= 1 or vals.size == 1:
                tarif_scores[p_idx] = float(vals[best_local])
            else:
                m = min(self.tarif_top_m, vals.size)
                top_m = np.partition(vals, -m)[-m:]
                tarif_scores[p_idx] = float(np.mean(top_m))

        # İki katmanı birleştirmeden önce sorgu içi max-normalizasyon uygula
        cat_max = float(np.max(cat_raw)) if cat_raw.size else 0.0
        tarif_max = float(np.max(tarif_scores)) if tarif_scores.size else 0.0
        cat_norm = cat_raw / cat_max if cat_max > 0.0 else cat_raw
        tarif_norm = tarif_scores / tarif_max if tarif_max > 0.0 else tarif_scores

        w = self.tarif_weight
        combined = w * tarif_norm + (1.0 - w) * cat_norm
        return combined, cat_raw, tarif_scores, best_tarifs

    def search(self, query: str, top_k: int = 5) -> list[BM25Hit]:
        combined, cat_raw, tarif_raw, best_tarifs = self.score_all_parts(query)
        k = min(top_k, len(self.part_ids))
        top_indices = np.argsort(-combined)[:k]

        hits: list[BM25Hit] = []
        for idx in top_indices:
            i = int(idx)
            pid = self.part_ids[i]
            part = self.parts_by_id[pid]
            hits.append(
                BM25Hit(
                    parca_id=pid,
                    standart_ad=part["standart_ad"],
                    kategori=part["kategori"],
                    alt_kategori=part["alt_kategori"],
                    score=float(combined[i]),
                    catalog_score=float(cat_raw[i]),
                    tarif_score=float(tarif_raw[i]),
                    best_matched_tarif=best_tarifs[i],
                    hirdavatci_cumlesi=part["hirdavatci_cumlesi"],
                )
            )
        return hits
