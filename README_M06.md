# HirdavatBilge — M06: Parça Görselleri ve Medya Katmanı

M06 aşaması, 500 parçanın tamamı için **telifsiz, çevrimdışı çalışan teknik SVG şema kartları** (`assets/svg/<PARCA_ID>.svg`) üretir ve gerçek ürün fotoğraflarını (`assets/photos/<PARCA_ID>.webp`) sıfır kod değişikliğiyle devreye alan öncelikli `MediaResolver` katmanını ekler.

## İçerik

- **`assets/svg/`**: 500/500 parça için 29 alt kategori siluetine ve malzeme renk koduna göre üretilmiş CC0-1.0 teknik kartlar.
- **`assets/photos/`**: Gerçek ürün fotoğraflarını bırakacağınız klasör (`CON-043.webp` vb.). `MediaResolver` önce burayı kontrol eder; fotoğraf varsa otomatik olarak SVG'nin yerine gösterir.
- **`data/image_prompts_500.jsonl`**: 500 parçanın her biri için hazır Türkçe stüdyo fotoğraf prompt'u ve Wikimedia Commons arama sorgusu.
- **`data/image_manifest.json` & SQLite `part_images`**: Lisans, boyut ve medya türü (`photo` / `svg_card`) takibi.

## Kullanım

```bash
# 500 teknik SVG kartını ve manifesti üret
python scripts/generate_part_assets.py --db data/hirdavat_bilge.db

# assets/photos/ klasörüne yeni fotoğraf ekledikten sonra manifesti ve SQLite'ı güncelle
python scripts/sync_images.py --db data/hirdavat_bilge.db
```
