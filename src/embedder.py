"""BİLGE Embedding 1B (BILGEM-AI/Bilge-embedding-1B) sarmalayıcı modülü (M03)."""

from __future__ import annotations

import hashlib
import os
from typing import Literal, Protocol, Sequence

import numpy as np

MODEL_ID = "BILGEM-AI/Bilge-embedding-1B"
EMBEDDING_DIM = 2048  # MRL desteklemez; tam 2048 boyut kullanılmalıdır.

# Resmi model kartı (BILGEM-AI/Bilge-embedding-1B) yönerge şablonları:
PROMPT_MODES: dict[str, str] = {
    "default_query": "Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: ",
    "custom_hirdavat": (
        "Yönerge: Günlük Türkçe bir arıza veya görünüm tarifinden eşleşen "
        "hırdavat parçasını ve teknik açıklamasını getirin\nSorgu: "
    ),
    "sts": "Yönerge: Anlamsal olarak benzer metni getirin\nSorgu: ",
}

PromptMode = Literal["default_query", "custom_hirdavat", "sts"]


class EmbedderProtocol(Protocol):
    model_id: str
    dim: int
    prompt_mode: str

    def encode_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        ...

    def encode_queries(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Satır bazında float32 L2 normalizasyonu uygular."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class BilgeEmbedder:
    """TÜBİTAK BİLGEM Bilge-embedding-1B için Sentence Transformers sarmalayıcısı.

    Notlar:
    - Model kapalı (gated) bir Hugging Face deposudur. İlk kullanımdan önce
      https://huggingface.co/BILGEM-AI/Bilge-embedding-1B sayfasında lisansı onaylayın
      ve HF_TOKEN ortam değişkenini tanımlayın (veya `hf auth login` çalıştırın).
    - `transformers>=4.57.1,<5.2.0` ve `sentence-transformers>=5.0.0` önerilir.
    """

    def __init__(
        self,
        model_id: str = MODEL_ID,
        prompt_mode: PromptMode = "custom_hirdavat",
        device: str = "auto",
        hf_token: str | None = None,
        use_bfloat16: bool = True,
    ) -> None:
        if prompt_mode not in PROMPT_MODES:
            raise ValueError(f"Geçersiz prompt_mode: {prompt_mode}. Seçenekler: {list(PROMPT_MODES)}")

        self.model_id = model_id
        self.dim = EMBEDDING_DIM
        self.prompt_mode = prompt_mode
        self.query_prompt = PROMPT_MODES[prompt_mode]

        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "BilgeEmbedder için torch>=2.5.0, transformers>=4.57.1,<5.2.0 ve "
                "sentence-transformers>=5.0.0 gereklidir. `pip install -r requirements.txt` çalıştırın."
            ) from exc

        resolved_device = device
        if device == "auto":
            if torch.cuda.is_available():
                resolved_device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                resolved_device = "mps"
            else:
                resolved_device = "cpu"
        self.device = resolved_device

        model_kwargs: dict[str, object] = {}
        if use_bfloat16 and resolved_device in ("cuda", "mps"):
            model_kwargs["dtype"] = torch.bfloat16

        token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

        try:
            self.model = SentenceTransformer(
                model_id,
                device=resolved_device,
                trust_remote_code=True,
                token=token,
                model_kwargs=model_kwargs or None,
            )
        except Exception as exc:
            msg = str(exc)
            if "401" in msg or "403" in msg or "gated" in msg.lower():
                raise RuntimeError(
                    "BILGEM-AI/Bilge-embedding-1B erişimi reddedildi. "
                    "Hugging Face sayfasında bilge-community-1.0 lisansını onaylayıp "
                    "HF_TOKEN ortam değişkenini tanımlayın."
                ) from exc
            raise

    def encode_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Belge (katalog / index tarif) vektörlerini yönergesiz olarak üretir."""
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        if self.prompt_mode == "sts":
            embs = self.model.encode(
                list(texts),
                prompt_name="sts",
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=len(texts) >= 64,
                convert_to_numpy=True,
            )
        else:
            # Resmi model kartı: retrieval belgeleri yönergesiz (plain text) kodlanır.
            embs = self.model.encode_document(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=len(texts) >= 64,
                convert_to_numpy=True,
            )
        return l2_normalize(embs)

    def encode_queries(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Kullanıcı tarif sorgularını seçilen yönerge ile vektörleştirir."""
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        if self.prompt_mode == "default_query":
            embs = self.model.encode_query(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        elif self.prompt_mode == "sts":
            embs = self.model.encode(
                list(texts),
                prompt_name="sts",
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        else:
            embs = self.model.encode(
                list(texts),
                prompt=self.query_prompt,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return l2_normalize(embs)


class DeterministicTestEmbedder:
    """Çevrimdışı birim/entegrasyon testleri için 2048 boyutlu deterministik gömücü.

    Gerçek üretimde kullanılmaz; yalnızca GPU/HF_TOKEN olmadan indeksleme,
    L2 normalizasyon, float16 depolama ve kosinüs arama akışını doğrulamak içindir.
    """

    def __init__(self, dim: int = EMBEDDING_DIM, prompt_mode: str = "mock_char_ngram") -> None:
        self.model_id = "mock/deterministic-char-ngram-2048"
        self.dim = dim
        self.prompt_mode = prompt_mode

    @staticmethod
    def _tr_lower(text: str) -> str:
        return text.replace("I", "ı").replace("İ", "i").lower()

    def _encode_one(self, text: str) -> np.ndarray:
        norm = f" {self._tr_lower(text).strip()} "
        vec = np.zeros(self.dim, dtype=np.float32)
        for n in (3, 4):
            for i in range(max(0, len(norm) - n + 1)):
                gram = norm[i : i + n].encode("utf-8")
                digest = hashlib.blake2b(gram, digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                idx = val % self.dim
                sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
                vec[idx] += sign
        return vec

    def encode_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        mat = np.vstack([self._encode_one(t) for t in texts])
        return l2_normalize(mat)

    def encode_queries(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return self.encode_documents(texts, batch_size=batch_size)
