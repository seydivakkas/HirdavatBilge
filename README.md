---
title: Hırdavatçıya Ne Diyeceğim?
emoji: 🔧
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: other
short_description: Adını bilmiyorsan tarif et. BİLGE 1B + BM25 + IG (500 parça)
---

# Hırdavatçıya Ne Diyeceğim? (`HirdavatBilge`)

![License](https://img.shields.io/badge/license-All%20Rights%20Reserved-red?style=flat-square)

> **Adını bilmiyorsan tarif et.** · *Built with Bilge / Bilge ile geliştirilmiştir.*
>
> **Canlı Ücretsiz Demo (HF Static Space):** https://huggingface.co/spaces/seydieryilmazz/HirdavatBilge · **Veri Seti (HF Dataset):** https://huggingface.co/datasets/seydieryilmazz/HirdavatTR-500

**Hırdavatçıya Ne Diyeceğim?**, adını bilmediğiniz bir hırdavat parçasını günlük Türkçe ile tarif ettiğinizde doğru parçayı bulan, gerekirse en az sayıda akıllı ayırt edici soru soran ve size hırdavatçıda doğrudan söyleyeceğiniz cümleyi veren **sıfır üretici LLM** tabanlı bir anlamsal erişim uygulamasıdır.

## Temel Özellikler

- **Sıfır Üretici LLM (Halüsinasyonsuz)**: Tüm parça adları, teknik açıklamalar, ayırt edici sorular ve hırdavatçı cümleleri doğrulanmış 500 parçalık **HirdavatTR-500** kataloğundan gelir.
- **BİLGE Embedding 1B (`BILGEM-AI/Bilge-embedding-1B`)**: TÜBİTAK BİLGEM'in Türkçe odaklı 2048 boyutlu çift yönlü gömme modeliyle çift katmanlı (500 katalog + 3.500 `index` tarif) kosinüs araması.
- **Türkçe Okapi BM25 + RRF Hibrit Arama**: Eklemeli Türkçe gövdeleme, ASCII katlama ve ölçü koruması (`1/2`, `3/4`, `35 mm`) ile milisaniye düzeyinde hibrit sıralama.
- **Information Gain Ayırt Edici Sorular**: Güven eşiği düştüğünde veya ilk iki aday sık karıştırılan parçalarsa Shannon entropisini en çok azaltan soruyu sorar.
- **500 Parça Görseli**: 500/500 gerçek ürün fotoğrafı (`assets/photos/<ID>.webp`, 512×512 WebP) öncelikli gösterim + 500 teknik SVG yedek kartı (`assets/svg/<ID>.svg`).

## Hızlı Başlangıç (Yerel)

```bash
pip install -r requirements.txt

# 1) BİLGE modelini indirmeden hemen Türkçe BM25 + Information Gain + 500 SVG kartıyla çalıştır:
python app.py --bm25-only

# 2) Tam BİLGE Embedding 1B + BM25 RRF hibrit modu için:
#    (Önce https://huggingface.co/BILGEM-AI/Bilge-embedding-1B sayfasında lisansı onaylayın)
export HF_TOKEN="hf_..."
python scripts/build_index.py --device auto --prompt-mode custom_hirdavat --dtype float16
python app.py
```

## `HirdavatTR-Retrieval` Değerlendirme Sonuçları (1.500 Görünmeyen Test Sorgusu, RTX 4070 CUDA)

| Mod | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | Ort. Soru | Ort. Süre (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | %82,93 | %96,20 | %98,60 | %99,33 | 0,8969 | 0,9212 | 0,00 | 11,81 |
| `bm25_ig_attr` | %86,87 | %96,60 | %98,93 | %99,40 | 0,9187 | 0,9376 | 0,42 | 10,16 |
| `bm25_ig` | %88,27 | %96,60 | %98,93 | %99,40 | 0,9260 | 0,9430 | 0,65 | 10,91 |
| `dense` (**BİLGE 1B**) | %85,80 | %96,93 | %98,53 | %99,47 | 0,9152 | 0,9352 | 0,00 | 63,06 |
| `hybrid` (**BİLGE 1B + BM25 RRF**) | %88,73 | %98,53 | %99,53 | %99,87 | 0,9368 | 0,9526 | 0,00 | 42,13 |
| `hybrid_ig` (**BİLGE 1B + BM25 RRF + IG**) | **%97,00** | **%99,00** | **%99,60** | **%99,87** | **0,9814** | **0,9857** | **1,06** | **42,53** |

*(Tam rapor: `benchmarks/BENCHMARK_REPORT.md` · Ham metrikler: `benchmarks/benchmark_results.json` · Yeniden üretim: `python scripts/run_benchmark.py --modes bm25 bm25_ig_attr bm25_ig dense hybrid hybrid_ig --device cuda --prompt-mode custom_hirdavat`)*

## Hugging Face Yayını

```bash
export HF_TOKEN="hf_..."
# Önce deneme (dry-run):
python scripts/publish_hf.py --hf-user seydieryilmazz --dry-run
# Gerçek yayın (Dataset + Space):
python scripts/publish_hf.py --hf-user seydieryilmazz --push-dataset --push-space
```

## Lisans ve Atıf

- **Uygulama Kodu, HirdavatTR-500 Veri Seti & SVG Kartları**: ÖZEL LİSANS — TÜM HAKLAR SAKLIDIR (Telif Hakkı (c) 2026 Seydi Eryılmaz, `@seydivakkas`). Ayrıntılar için `LICENSE` dosyasına bakınız.
- **BİLGE Embedding 1B**: TÜBİTAK BİLGEM `bilge-community-1.0` lisansına tabidir (ağırlıklar bu repoda dağıtılmaz; Hugging Face Hub üzerinden kullanıcı onayıyla indirilir).
