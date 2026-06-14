# TinyGPT dengan Mini Corpus Machine Learning

Proyek ini adalah implementasi sederhana dari GPT (Generative Pre-trained Transformer) skala kecil. Tujuan utamanya adalah memahami konsep dasar Large Language Model (LLM), mulai dari tokenisasi, embedding, hingga pelatihan model pada corpus teks mini.

## 📚 Deskripsi Proyek

TinyGPT yang dikembangkan memiliki arsitektur decoder-only Transformer dengan konfigurasi:

- **Tokenisasi**: SentencePiece (mendukung BPE, word, character)
- **Ukuran konteks (block_size)**: 32 token
- **Dimensi embedding**: 128
- **Jumlah kepala attention (n_heads)**: 4
- **Jumlah layer Transformer (n_layers)**: 4
- **Optimizer**: AdamW (learning rate 5e-4)
- **Epoch**: 3000

Model dilatih pada corpus teks sebesar **~4.600 kata** dengan topik **Machine Learning** yang mencakup 12 sub-topik:
1. Pengantar Machine Learning
2. Supervised Learning
3. Decision Tree
4. Random Forest
5. XGBoost
6. SVM
7. Precision
8. Recall
9. F1-Score
10. Cross Validation
11. Confusion Matrix
12. FAQ Machine Learning (ditambah 20 kalimat)

## 🛠️ Persiapan Lingkungan

### Prasyarat
- Python 3.10 atau lebih baru
- Pip

### Instalasi Pustaka
```bash
pip install torch sentencepiece
