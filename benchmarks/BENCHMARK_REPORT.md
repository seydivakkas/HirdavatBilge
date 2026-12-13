# HirdavatTR-Retrieval — Değerlendirme Raporu (M08)

- **Tarih (UTC)**: `2026-12-13T15:40:45.478099+00:00`
- **Katalog**: 500 parça | **İndeks Tarif**: 3500 | **Test Sorgusu**: 1500 (`split == 'test'`, sıfır veri sızıntısı doğrulandı)

## Genel Karşılaştırma

| Mod | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | Ort. Soru | Ort. Süre (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 82.93% | 96.20% | 98.60% | 99.33% | 0.8969 | 0.9212 | 0.00 | 11.81 |
| `bm25_ig_attr` | 86.87% | 96.60% | 98.93% | 99.40% | 0.9187 | 0.9376 | 0.42 | 10.16 |
| `bm25_ig` | 88.27% | 96.60% | 98.93% | 99.40% | 0.9260 | 0.9430 | 0.65 | 10.91 |
| `dense` | 85.80% | 96.93% | 98.53% | 99.47% | 0.9152 | 0.9352 | 0.00 | 63.06 |
| `hybrid` | 88.73% | 98.53% | 99.53% | 99.87% | 0.9368 | 0.9526 | 0.00 | 42.13 |
| `hybrid_ig` | 97.00% | 99.00% | 99.60% | 99.87% | 0.9814 | 0.9857 | 1.06 | 42.53 |

## Kategori Bazlı Sonuçlar (`bm25`)

| Kategori | Sorgu | R@1 | R@5 | R@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conta ve sızdırmazlık elemanları | 150 | 91.33% | 100.00% | 100.00% | 0.9528 |
| Kapı ve pencere donanımları | 240 | 81.25% | 97.50% | 98.33% | 0.8832 |
| Mobilya bağlantı elemanları | 300 | 84.33% | 99.00% | 99.33% | 0.9098 |
| Mobilya mekanizmaları | 210 | 74.29% | 96.19% | 99.05% | 0.8346 |
| Musluk ve bağlantı parçaları | 300 | 79.67% | 99.00% | 99.67% | 0.8773 |
| Vida, somun ve sabitleme elemanları | 300 | 88.00% | 99.67% | 99.67% | 0.9302 |

## Tarif Tipi ve Zorluk Kırılımı (`bm25`)

| Kırılım | Sorgu | R@1 | R@5 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| tip: `gundelik_konusma` | 500 | 78.60% | 97.40% | 0.8665 |
| tip: `problem_odakli` | 500 | 81.00% | 98.80% | 0.8884 |
| tip: `yanlis_hatirlama` | 500 | 89.20% | 99.60% | 0.9359 |
| zorluk: `orta` | 500 | 89.20% | 99.60% | 0.9359 |
| zorluk: `zor` | 1000 | 79.80% | 98.10% | 0.8774 |

## Hata Analizi (`bm25`)

- **Top-1 Hatası**: 256 / 1500
- **Aynı kategori içinde kalan hatalar**: %76.2
- **Aynı alt kategori içinde kalan hatalar**: %50.0
- **Doğrudan `karistirilan_parcalar` çifti olan hatalar**: %41.0
