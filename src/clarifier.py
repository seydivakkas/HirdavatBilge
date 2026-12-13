"""Information Gain (Shannon Entropi Azalımı) tabanlı akıllı ayırt edici soru motoru (M05).

Sıfır üretici LLM kullanır: tüm sorular, seçenek etiketleri ve karşılaştırmalar
doğrudan doğrulanmış katalog niteliklerinden deterministik olarak üretilir.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# Katalog sütunları -> Doğal Türkçe soru metinleri
ATTRIBUTE_QUESTIONS: dict[str, str] = {
    "kategori": "Bu parça evin veya işin hangi alanıyla ilgili?",
    "alt_kategori": "Parçanın kullanım grubu hangisine daha yakın?",
    "su_temasi": "Bu parça su veya tesisatla doğrudan temas ediyor mu?",
    "hareketli_mi": "Bu parça açılıp kapanan veya dönen hareketli bir mekanizma mı?",
    "malzeme": "Parçanın ana malzemesi neye benziyor?",
    "baglanti_tipi": "Parça yerine nasıl takılıyor / sabitleniyor?",
    "gorunur_mu": "Parça takılıyken dışarıdan görünüyor mu yoksa içeride gizli mi kalıyor?",
}

# Ham katalog değerleri -> Kullanıcı dostu Türkçe seçenek etiketleri
VALUE_LABELS: dict[str, dict[Any, str]] = {
    "su_temasi": {
        True: "Evet, su / tesisat ile temaslı",
        False: "Hayır, kuru ortamda kullanılıyor",
    },
    "hareketli_mi": {
        True: "Evet, hareketli (dönen, kayan, açılıp kapanan)",
        False: "Hayır, sabit duran bir parça",
    },
    "malzeme": {
        "metal": "Metal (çelik, pirinç, alüminyum, zamak)",
        "plastik": "Plastik / PVC / naylon",
        "kauçuk_silikon": "Kauçuk / lastik / silikon",
        "karma": "Karışık (metal + plastik veya metal + lastik)",
        "ahşap": "Ahşap",
    },
    "baglanti_tipi": {
        "vidali_disli": "Vidalı veya dişli (çevirerek / vidayla takılıyor)",
        "gecmeli_klipsli": "Geçmeli veya klipsli (bastırarak / kanala oturtarak)",
        "sikistirmali": "Sıkıştırmalı / baskılı (kelepçe, somun veya yay baskısı)",
        "yapistirmali": "Kendinden yapışkanlı (bant / şerit)",
        "mekanik_hareketli": "Mekanik kollu / mafsallı sistem",
    },
    "gorunur_mu": {
        "gorunur": "Dışarıdan tamamen görünüyor",
        "gizli": "İçeride veya arkada gizli kalıyor",
        "yari_gizli": "Kısmen görünüyor (kapak açılınca veya kenardan)",
    },
}

# Katalog niteliklerinin soru öncelik sırası (eşit IG durumunda daha kolay cevaplanana öncelik)
ATTRIBUTE_ORDER: tuple[str, ...] = (
    "su_temasi",
    "hareketli_mi",
    "malzeme",
    "baglanti_tipi",
    "gorunur_mu",
    "kategori",
    "alt_kategori",
)

UNKNOWN_OPTION_VALUE = "__UNKNOWN__"
CANDIDATE_CHOICE_ATTR = "__candidate_choice__"


@dataclass
class CandidateState:
    parca_id: str
    standart_ad: str
    base_score: float
    prob: float
    part_data: dict[str, Any]


@dataclass
class QuestionOption:
    value: Any
    label: str
    candidate_count: int
    prob_mass: float


@dataclass
class ClarifyingQuestion:
    attribute: str
    question_text: str
    options: list[QuestionOption]
    info_gain: float
    current_entropy: float
    is_pairwise_fallback: bool = False


@dataclass
class ClarificationSession:
    query: str
    candidates: list[CandidateState]
    asked_attributes: list[str] = field(default_factory=list)
    history: list[tuple[str, Any]] = field(default_factory=list)
    max_questions: int = 3


def _softmax(scores: list[float], temperature: float = 0.08) -> list[float]:
    if not scores:
        return []
    t = max(temperature, 1e-6)
    max_s = max(scores)
    exps = [math.exp((s - max_s) / t) for s in scores]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def shannon_entropy(probs: list[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    return h


class ClarificationEngine:
    """Aday havuzu üzerinde Information Gain ile en ayırt edici soruyu seçer ve sıralamayı günceller."""

    def __init__(
        self,
        parts_by_id: dict[str, dict[str, Any]],
        max_questions: int = 3,
        stop_prob_threshold: float = 0.72,
        stop_margin_threshold: float = 0.30,
        mismatch_penalty: float = 0.12,
        softmax_temperature: float = 0.08,
    ) -> None:
        self.parts_by_id = parts_by_id
        self.max_questions = int(max_questions)
        self.stop_prob_threshold = float(stop_prob_threshold)
        self.stop_margin_threshold = float(stop_margin_threshold)
        self.mismatch_penalty = float(mismatch_penalty)
        self.softmax_temperature = float(softmax_temperature)

    def start_session(
        self,
        query: str,
        scored_part_ids: list[tuple[str, float]],
        top_n: int = 12,
    ) -> ClarificationSession:
        """Arama motorundan gelen (parca_id, skor) çiftleriyle oturum başlatır."""
        sliced = scored_part_ids[:top_n]
        raw_scores = [float(s) for _, s in sliced]

        # RRF skorları çok küçük (0.005..0.016) olduğu için [0, 1] aralığına ölçekle
        if raw_scores:
            s_min = min(raw_scores)
            s_max = max(raw_scores)
            span = s_max - s_min
            norm_scores = [(s - s_min) / span if span > 1e-9 else 1.0 for s in raw_scores]
        else:
            norm_scores = []

        probs = _softmax(norm_scores, temperature=self.softmax_temperature)
        candidates = [
            CandidateState(
                parca_id=pid,
                standart_ad=self.parts_by_id[pid]["standart_ad"],
                base_score=float(score),
                prob=float(prob),
                part_data=self.parts_by_id[pid],
            )
            for (pid, score), prob in zip(sliced, probs)
        ]
        candidates.sort(key=lambda c: -c.prob)
        return ClarificationSession(
            query=query,
            candidates=candidates,
            max_questions=self.max_questions,
        )

    def should_ask(self, session: ClarificationSession) -> bool:
        """Oturumda ek ayırt edici soru sorulması gerekip gerekmediğini belirler."""
        if len(session.candidates) <= 1:
            return False
        if len(session.asked_attributes) >= session.max_questions:
            return False

        top1 = session.candidates[0]
        top2 = session.candidates[1]
        margin = top1.prob - top2.prob
        is_confusable = top2.parca_id in top1.part_data.get("karistirilan_parcalar", [])

        if top1.prob >= self.stop_prob_threshold and margin >= self.stop_margin_threshold and not is_confusable:
            return False
        return True

    @staticmethod
    def _format_option_label(attr: str, value: Any) -> str:
        mapping = VALUE_LABELS.get(attr)
        if mapping and value in mapping:
            return mapping[value]
        return str(value)

    def _compute_attribute_ig(
        self,
        candidates: list[CandidateState],
        attr: str,
    ) -> tuple[float, dict[Any, list[CandidateState]]]:
        total_h = shannon_entropy([c.prob for c in candidates])
        buckets: dict[Any, list[CandidateState]] = {}
        for c in candidates:
            val = c.part_data[attr]
            buckets.setdefault(val, []).append(c)

        if len(buckets) <= 1:
            return 0.0, buckets

        cond_h = 0.0
        for group in buckets.values():
            group_mass = sum(c.prob for c in group)
            if group_mass <= 1e-12:
                continue
            inner_probs = [c.prob / group_mass for c in group]
            cond_h += group_mass * shannon_entropy(inner_probs)

        ig = max(0.0, total_h - cond_h)
        return ig, buckets

    def select_next_question(self, session: ClarificationSession) -> ClarifyingQuestion | None:
        """Mevcut aday havuzunda en yüksek Information Gain sağlayan soruyu seçer."""
        if not self.should_ask(session):
            return None

        # Yalnızca anlamlı olasılık kütlesi taşıyan aktif adaylara odaklan
        active = [c for c in session.candidates if c.prob >= 0.02]
        if len(active) < 2:
            active = session.candidates[:2]

        # Aktif olasılıkları normalize et
        mass = sum(c.prob for c in active) or 1.0
        norm_active = [
            CandidateState(c.parca_id, c.standart_ad, c.base_score, c.prob / mass, c.part_data)
            for c in active
        ]
        current_h = shannon_entropy([c.prob for c in norm_active])

        best_attr: str | None = None
        best_score = -1.0
        best_ig = 0.0
        best_buckets: dict[Any, list[CandidateState]] = {}

        for attr in ATTRIBUTE_ORDER:
            if attr in session.asked_attributes:
                continue
            ig, buckets = self._compute_attribute_ig(norm_active, attr)
            if ig <= 1e-4 or len(buckets) < 2:
                continue
            # Çok fazla seçeneği (>5) olan alt_kategori için hafif seçenek cezası uygula
            option_penalty = 1.0 if len(buckets) <= 5 else (5.0 / len(buckets))
            effective_score = ig * option_penalty
            if effective_score > best_score:
                best_score = effective_score
                best_ig = ig
                best_attr = attr
                best_buckets = buckets

        if best_attr is not None:
            # Seçenekleri olasılık kütlesine göre sırala (en fazla 5 seçenek + Emin değilim)
            sorted_buckets = sorted(
                best_buckets.items(),
                key=lambda kv: -sum(c.prob for c in kv[1]),
            )[:5]
            options = [
                QuestionOption(
                    value=val,
                    label=self._format_option_label(best_attr, val),
                    candidate_count=len(grp),
                    prob_mass=round(sum(c.prob for c in grp), 4),
                )
                for val, grp in sorted_buckets
            ]
            options.append(
                QuestionOption(
                    value=UNKNOWN_OPTION_VALUE,
                    label="Emin değilim / başka bir soru sor",
                    candidate_count=len(norm_active),
                    prob_mass=0.0,
                )
            )
            return ClarifyingQuestion(
                attribute=best_attr,
                question_text=ATTRIBUTE_QUESTIONS[best_attr],
                options=options,
                info_gain=round(best_ig, 4),
                current_entropy=round(current_h, 4),
                is_pairwise_fallback=False,
            )

        # Fallback Seviye 2: Tüm yapısal nitelikler özdeşse (aynı alt kategorideki ikiz parçalar),
        # doğrulanmış katalog kullanım yeri / tanımı üzerinden doğrudan seçim sorusu üret.
        if CANDIDATE_CHOICE_ATTR in session.asked_attributes:
            return None

        top_cands = norm_active[:3]
        options = [
            QuestionOption(
                value=c.parca_id,
                label=f"{c.standart_ad} — {c.part_data['nerede_kullanilir']}",
                candidate_count=1,
                prob_mass=round(c.prob, 4),
            )
            for c in top_cands
        ]
        options.append(
            QuestionOption(
                value=UNKNOWN_OPTION_VALUE,
                label="Hiçbiri / emin değilim",
                candidate_count=len(norm_active),
                prob_mass=0.0,
            )
        )
        return ClarifyingQuestion(
            attribute=CANDIDATE_CHOICE_ATTR,
            question_text="En yakın adaylar aynı teknik özelliklere sahip. Hangisi kullanım yerinize daha çok uyuyor?",
            options=options,
            info_gain=round(current_h, 4),
            current_entropy=round(current_h, 4),
            is_pairwise_fallback=True,
        )

    def apply_answer(
        self,
        session: ClarificationSession,
        attribute: str,
        selected_value: Any,
    ) -> ClarificationSession:
        """Kullanıcı cevabına göre aday olasılıklarını yumuşak Bayes kuralıyla günceller."""
        if attribute not in session.asked_attributes:
            session.asked_attributes.append(attribute)
        session.history.append((attribute, selected_value))

        if selected_value == UNKNOWN_OPTION_VALUE:
            return session

        updated_weights: list[float] = []
        for c in session.candidates:
            if attribute == CANDIDATE_CHOICE_ATTR:
                match = c.parca_id == selected_value
            else:
                match = c.part_data.get(attribute) == selected_value
            mult = 1.0 if match else self.mismatch_penalty
            updated_weights.append(c.prob * mult)

        total = sum(updated_weights) or 1.0
        for c, w in zip(session.candidates, updated_weights):
            c.prob = w / total

        session.candidates.sort(key=lambda c: -c.prob)
        return session
