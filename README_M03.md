# HirdavatBilge — M03: BİLGE Embedding 1B Entegrasyonu ve Vektör İndeksleme

Bu paket, **Hırdavatçıya Ne Diyeceğim?** projesinin M03 aşamasını (SQLite katalog/tarif veritabanı + TÜBİTAK BİLGEM `BILGEM-AI/Bilge-embedding-1B` vektör indeksleme + kosinüs benzerliği arama motoru) içerir.

## Mimari Özeti

- **Model**: `BILGEM-AI/Bilge-embedding-1B` (1.3B parametre, çift yönlü Türkçe kodlayıcı, **2048 boyut**, L2 normalize; MRL desteklemediği için tam 2048 boyut kullanılır).
- **Çift Katmanlı İndeks (Sıfır Veri Sızıntısı)**:
  - `catalog_embeddings.npy` (`500 × 2048`, `float16`, ~2.0 MB): Her parçanın standart adı, diğer adları, tanımı, kullanım yeri, ayırt edici özellikleri ve hırdavatçı cümlesi.
  - `tarif_embeddings.npy` (`3500 × 2048`, `float16`, ~14.3 MB): Yalnızca `split == "index"` olan 3.500 günlük Türkçe tarif. `split == "test"` olan 1.500 tarif **kesinlikle indekslenmez** (M08 değerlendirmesi için saklanır).
- **Puanlama**: Kullanıcı sorgusu için hem katalog belgeleriyle kosinüs benzerliği (`s_cat`), hem de her parçanın 7 günlük tarifi arasından en yüksek ilk 2 skorun ortalaması (`s_tarif`) hesaplanır ve `0.65 * s_tarif + 0.35 * s_cat` ile birleştirilir.

## Kurulum ve Çalıştırma

1. Bağımlılıkları kurun (`transformers<5.2.0` sınırı `modeling_llama_bidirect.py` uyumluluğu içindir):
   ```bash
   pip install -r requirements.txt
   ```
2. [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) sayfasında `bilge-community-1.0` lisansını onaylayın ve token tanımlayın:
   ```bash
   export HF_TOKEN="hf_..."
   ```
3. `hirdavat_tr_500_catalog.jsonl` ve `hirdavat_tr_500_tarifler.jsonl` dosyalarını `data/` klasörüne koyun (veya hazır `hirdavat_bilge.db` dosyasını `data/hirdavat_bilge.db` olarak yerleştirip `--skip-db` geçin).
4. Gerçek BİLGE Embedding 1B vektör indeksini oluşturun:
   ```bash
   python scripts/build_index.py --device auto --prompt-mode custom_hirdavat --dtype float16
   ```
5. Yoğun (dense) aramayı test edin:
   ```bash
   python scripts/search_dense.py "musluğun ucundaki süzgeç kenarından su fışkırıyor" --top-k 5
   ```
6. Model indirmeden çevrimdışı hat doğrulaması için:
   ```bash
   python scripts/build_index.py --dry-run-mock
   python tests/test_m03_pipeline.py
   ```
