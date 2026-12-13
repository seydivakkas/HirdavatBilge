# HirdavatBilge — M07: Yerel Gradio Kullanıcı Arayüzü

`app.py`, **Hırdavatçıya Ne Diyeceğim?** uygulamasının yerel olarak çalışan 3 sekmeli Gradio arayüzüdür:

1. **Parça Bul**: Günlük Türkçe tarif kutusu, 6 tek tıkla örnek tarif, kategori filtresi, güven eşiği tetiklendiğinde otomatik açılan **Information Gain** ayırt edici soru paneli ve görselli / "Hırdavatçıya Ne Diyeceksin?" kartları.
2. **Katalogda Gezin (500 Parça)**: Kategori ve metin aramasıyla 500 parçalık görsel katalog tarayıcı.
3. **Mimari (Sıfır LLM)**: Sistemin halüsinasyonsuz çalışma akışı özeti.

## Yerel Çalıştırma

```bash
pip install -r requirements.txt

# 1) BİLGE Embedding 1B + BM25 RRF hibrit modu (önerilen — önce build_index.py çalıştırılmışsa)
python app.py

# 2) BİLGE modelini indirmeden hemen Türkçe BM25 + Information Gain + SVG kartlarıyla dene
python app.py --bm25-only
```

Uygulama varsayılan olarak `http://127.0.0.1:7860` adresinde açılır.
