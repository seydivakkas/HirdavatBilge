# HirdavatBilge — M04: Türkçe BM25 ve RRF Hibrit Arama

M04 aşaması, M03'teki BİLGE Embedding 1B yoğun arama motorunun yanına **sıfır harici bağımlılıklı Türkçe Okapi BM25**, **Reciprocal Rank Fusion (RRF)** birleştiricisi ve M05'i tetikleyen **Güven Eşiği (Confidence Threshold)** mekanizmasını ekler.

## Bileşenler

- **`src/bm25.py` (`BM25Retriever`)**:
  - Türkçe küçük harf (`I -> ı`, `İ -> i`), hafif çekim eki gövdeleme + yumuşama düzeltmesi (`musluğun -> musluk`), ASCII katlama (`perlatör`/`perlator`) ve ölçü token koruması (`1/2`, `3/4`).
  - Çift katmanlı Okapi BM25 (`k1=1.5, b=0.75`): 500 katalog belgesi (`standart_ad` ve `diger_adlar` 2x alan ağırlıklı) + yalnızca 3.500 `split == "index"` günlük tarifi (sıfır test sızıntısı).
  - Sıkıştırılmış indeks dosyası: `bm25_index.json.gz`.
- **`src/hybrid.py` (`HybridRetriever`)**:
  - Standart RRF birleştirmesi: `w_dense / (k + rank_dense) + w_bm25 / (k + rank_bm25)` (varsayılan `k=60`, `w_dense=0.65`, `w_bm25=0.35`).
  - Güven değerlendirmesi (`high` / `medium` / `low`): Top-1/Top-2 göreli RRF marjı, Dense–BM25 ilk sıra uyumu ve ilk iki adayın katalogdaki `karistirilan_parcalar` ilişkisi kontrol edilerek M05 ayırt edici soru motoruna `needs_clarification` sinyali üretilir.

## Kullanım

```bash
# Yalnızca BM25 ile hızlı arama (indeks yoksa otomatik oluşturur)
python scripts/search_hybrid.py "klozetin arkası koku yapıyor pimaş lastiği" --bm25-only

# Tam hibrit arama (BİLGE Embedding 1B + BM25 + RRF)
python scripts/search_hybrid.py "musluğun ucundaki süzgeç kenarından su fışkırıyor"

# 1.500 görünmeyen test sorgusu üzerinde BM25 ölçümü + RRF testleri
python tests/test_m04_hybrid.py
```
