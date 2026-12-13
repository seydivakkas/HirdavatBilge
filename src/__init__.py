"""HirdavatBilge çekirdek paketi (M03 + M04 + M05 + M06)."""

from .bm25 import BM25Hit, BM25Retriever, tokenize_tr
from .clarifier import (
    ATTRIBUTE_QUESTIONS,
    CANDIDATE_CHOICE_ATTR,
    UNKNOWN_OPTION_VALUE,
    CandidateState,
    ClarificationEngine,
    ClarificationSession,
    ClarifyingQuestion,
    QuestionOption,
    shannon_entropy,
)
from .db import CatalogDB, build_part_document, build_sqlite_db
from .embedder import EMBEDDING_DIM, MODEL_ID, PROMPT_MODES, BilgeEmbedder, DeterministicTestEmbedder
from .hybrid import HybridHit, HybridRetriever, HybridSearchResult
from .media import MediaResolver, PartMedia, ensure_part_images_table, sync_media_manifest
from .vector_index import DenseRetriever, DenseSearchHit, VectorIndexBuilder

__all__ = [
    "CatalogDB",
    "build_part_document",
    "build_sqlite_db",
    "MODEL_ID",
    "EMBEDDING_DIM",
    "PROMPT_MODES",
    "BilgeEmbedder",
    "DeterministicTestEmbedder",
    "VectorIndexBuilder",
    "DenseRetriever",
    "DenseSearchHit",
    "BM25Retriever",
    "BM25Hit",
    "tokenize_tr",
    "HybridRetriever",
    "HybridHit",
    "HybridSearchResult",
    "ClarificationEngine",
    "ClarificationSession",
    "ClarifyingQuestion",
    "CandidateState",
    "QuestionOption",
    "ATTRIBUTE_QUESTIONS",
    "UNKNOWN_OPTION_VALUE",
    "CANDIDATE_CHOICE_ATTR",
    "shannon_entropy",
    "MediaResolver",
    "PartMedia",
    "ensure_part_images_table",
    "sync_media_manifest",
]
