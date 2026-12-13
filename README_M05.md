# HirdavatBilge — M05: Information Gain Akıllı Ayırt Edici Soru Motoru

M05 aşaması, M04'te güven eşiği (`needs_clarification=True`) tetiklendiğinde **sıfır üretici LLM** ile en yüksek **Information Gain (Shannon Entropi Azalımı)** sağlayan ayırt edici soruyu seçip aday sıralamasını yumuşak Bayes güncellemesiyle daraltır.

## Nasıl Çalışır?

1. **Aday Olasılık Dağılımı**: Arama motorunun ilk 12 adayının skorları softmax ile olasılık dağılımına çevrilir ve mevcut Shannon entropisi `H(C)` hesaplanır.
2. **Information Gain Seçimi**: Katalogdaki 7 doğrulanmış nitelik (`su_temasi`, `hareketli_mi`, `malzeme`, `baglanti_tipi`, `gorunur_mu`, `kategori`, `alt_kategori`) üzerinden `IG(C, a) = H(C) - H(C | a)` hesaplanır ve en çok belirsizlik azaltan soru doğal Türkçe seçeneklerle sunulur.
3. **İkiz Parça Koruması (Fallback)**: İlk adaylar tüm yapısal niteliklerde özdeşse (ör. aynı alt kategorideki iki menteşe), katalogdaki doğrulanmış `nerede_kullanilir` açıklamalarından doğrudan seçim sorusu üretilir.
4. **Yumuşak Bayes Güncellemesi**: Kullanıcı cevabına uymayan adaylar sertçe silinmez, `0.12` katsayısıyla baskılanır; "Emin değilim" seçilirse bir sonraki en yüksek IG sorusuna geçilir (en fazla 3 soru).

## Çalıştırma

```bash
# BM25 + M05 etkileşimli demo
python scripts/interactive_clarify.py --bm25-only

# 1.500 görünmeyen test sorgusu simülasyonu
python tests/test_m05_clarifier.py
```
