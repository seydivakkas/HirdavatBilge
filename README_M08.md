# HirdavatBilge — M08: `HirdavatTR-Retrieval` Benchmark ve Değerlendirme

`HirdavatTR-Retrieval`, 500 parçalık katalog ve 3.500 `index` tarifi üzerinde **tamamen görünmeyen 1.500 `test` sorgusuyla** (parça başı 3 sorgu: `problem_odakli`, `gundelik_konusma`, `yanlis_hatirlama`) bilgi erişim performansını ölçer.

## Ölçülen Metrikler

- **Recall@1 / @3 / @5 / @10**, **MRR@10**, **nDCG@10**
- **Gecikme**: Ortalama, p50 ve p95 sorgu süresi (ms)
- **Katmanlı Kırılımlar**: 6 kategori, 3 tarif tipi ve `zor`/`orta` zorluk seviyeleri
- **Hata Analizi**: Top-1 hatalarının ne kadarının aynı kategori, aynı alt kategori veya doğrudan `karistirilan_parcalar` içinde kaldığı

## Çalıştırma

```bash
# 1) Türkçe BM25 + M05 Information Gain taban ölçümü (GPU gerekmez, ~10 sn)
python scripts/run_benchmark.py --modes bm25 bm25_ig_attr bm25_ig

# 2) BİLGE Embedding 1B + BM25 RRF + M05 tam ablasyon (build_index.py sonrası)
python scripts/run_benchmark.py --modes bm25 dense hybrid hybrid_ig --prompt-mode custom_hirdavat
```
