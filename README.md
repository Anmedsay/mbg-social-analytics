# Kekhawatiran Publik terhadap Keamanan Pangan Program Makan Bergizi Gratis (MBG) di YouTube dan X

Repositori ini memuat seluruh kode, data, dan hasil penelitian Tugas Kelompok 2 (*data collection pipeline*) dan Tugas Kelompok 3 (analisis deskriptif, *topic modelling*, dan analisis sentimen) mata kuliah Analitika Media Sosial. README ini adalah dokumentasi reproduksibilitas: struktur proyek, dependensi, langkah eksekusi, dan konfigurasi yang dipakai.

| Anggota | NPM |
|---|---|
| Erland Hafizh Aristovi | 2306165686 |
| Jasmine Rakhaila | 2306165774 |
| Leonita Cecilia | 2306165710 |
| Yeshua Marco Gracia Manurung | 2306210286 |

## Pertanyaan penelitian

1. **RQ1:** Apa saja jenis permasalahan keamanan dan kebersihan makanan MBG yang muncul dalam diskusi media sosial? *(topic modeling)*
2. **RQ2:** Bagaimana jenis permasalahan tersebut bervariasi antarwilayah di Indonesia? *(topic modeling + location-based analysis)*
3. **RQ3:** Apa saja kekhawatiran atau keluhan publik yang muncul? *(topic modeling + sentiment analysis)*

## Hasil pengumpulan data

| Platform | Metode | Dokumen |
|---|---|---|
| YouTube | YouTube Data API v3, 28 channel (27 media nasional + Badan Gizi Nasional) | 17.663 video, 1.067.690 comment dan reply |
| X | *Web scraping* (Playwright) dengan 6 kueri kata kunci keamanan pangan dan 5 hashtag | 24.535 post, reply, dan quote |
| **Gabungan** | | **1.109.888 dokumen** |

Periode: Januari 2025 sampai September 2026.

## Alur pipeline

```
 YouTube Data API v3                           Halaman pencarian X (Playwright)
        │                                                   │
        ▼                                                   ▼
 youtube/TK2_YouTube_Pipeline.ipynb              x/TK2_X_Scraping_Pipeline.ipynb
   cari video → validasi → comment                 kueri → scroll → deduplikasi
   → bersihkan → tandai spam → lokasi               → bersihkan → lokasi → anonimisasi
        │                                                   │
        ▼                                                   ▼
 data/interim/youtube/youtube_unified.csv          data/interim/x_unified.csv
        └──────────────────────┬────────────────────────────┘
                               ▼
              merge/TK2_Merge_YouTube_X.ipynb
       standardisasi skema → gabung → 8 validasi → flag spam/relevansi
                               ▼
           data/processed/raw_merged/mbg_merged.csv
                               ▼
         rq_preprocessing/TK2_RQ_Preprocessing.ipynb
        penanda kelayakan dan teks khusus RQ1, RQ2, RQ3
                               ▼
         data/processed/mbg_processed/mbg_processed.csv
                               │
        ┌──────────────────────┼───────────────────────────┐
        ▼                      ▼                           ▼
 analysis/deskriptif/   analysis/topic_modelling/    analysis/sentimen/
 TK3_Deskriptif         TK3_Topic_Modelling_RQ1_RQ2  tk3_sentimen_rq3 (RQ3)
 (statistik deskriptif) (RQ1 dan RQ2)                TK3_Perbandingan_Metode_RQ3
```

## Struktur repositori

```
├── youtube/
│   ├── TK2_YouTube_Pipeline.ipynb      pengumpulan + pembersihan data YouTube
│   ├── youtube_channel_registry.json   bukti verifikasi ID 28 channel
│   └── figures/                        grafik EDA YouTube
├── x/
│   └── TK2_X_Scraping_Pipeline.ipynb   scraping + pembersihan data X
├── merge/
│   ├── TK2_Merge_YouTube_X.ipynb       penggabungan YouTube dan X
│   └── figures/                        grafik EDA gabungan
├── rq_preprocessing/
│   └── TK2_RQ_Preprocessing.ipynb      prapemrosesan per RQ
├── analysis/
│   ├── deskriptif/
│   │   ├── TK3_Deskriptif.ipynb        statistik deskriptif (volume, waktu, istilah, interaksi)
│   │   └── hasil/                      tabel 01-09, figures/, ringkasan_deskriptif.json
│   ├── topic_modelling/
│   │   ├── TK3_Topic_Modelling_RQ1_RQ2.ipynb   pemodelan topik RQ1 dan analisis wilayah RQ2
│   │   └── hasil/                      tabel, figur, topik per dokumen (topik_rq1.csv), konfigurasi_run.json
│   └── sentimen/
│       ├── tk3_sentimen_rq3.ipynb      klasifikasi sentimen RQ3 (Indonesian RoBERTa)
│       ├── TK3_Perbandingan_Metode_RQ3.ipynb   perbandingan metode sentimen pada sampel beranotasi
│       ├── hasil_RQ3/                  distribusi, evaluasi, grafik, konfigurasi_run.json
│       └── hasil_perbandingan/         metrik dan confusion matrix per metode
├── data/
│   ├── raw/x/                          data mentah X (observasi, log pencarian, metadata run)
│   ├── external/                       kamus wilayah (kabupaten/kota)
│   ├── interim/                        data bersih per platform
│   └── processed/                      data gabungan, kamus data, log
└── requirements.txt                    dependensi Python
```

Data mentah YouTube (`data/raw/youtube/`), kredensial (`.env`), sesi login X (`.auth/`), dan berkas level-baris untuk RQ3 (prediksi, anotasi manual) tidak dipublikasikan (lihat `.gitignore`).

## Dependensi

**Lingkungan.** Python 3.11 atau lebih baru. Versi yang tercatat pada log run: Python 3.11.18 (sentimen) dan 3.15.0 (topic modelling). Seluruh notebook dijalankan di CPU; GPU tidak diperlukan.

**Library Python** (lengkap di [requirements.txt](requirements.txt); versi terpasang saat run topic modelling tercatat di `analysis/topic_modelling/hasil/konfigurasi_run.json`):

| Tahap | Library utama |
|---|---|
| Pengumpulan dan pembersihan (YouTube, X, merge, prapemrosesan) | `requests`, `pandas`, `python-dotenv`, `emoji`, `Sastrawi`, `matplotlib`, `wordcloud`, `playwright` (+ Chromium) |
| Analisis deskriptif | `pandas`, `numpy`, `scikit-learn` (`CountVectorizer`), `matplotlib`, `seaborn` |
| Topic modelling (RQ1, RQ2) | `bertopic`, `sentence-transformers`, `umap-learn`, `scikit-learn` (KMeans, HDBSCAN, LDA), `scipy`, `torch`, `numpy`, `pandas`, `seaborn` |
| Analisis sentimen (RQ3) | `transformers`, `torch`, `scikit-learn`, `pandas`, `numpy`, `matplotlib` |
| Opsional | `openai` (eksperimen LLM zero/few-shot, nonaktif secara default) |

**Model dan sumber eksternal** (diunduh otomatis saat pertama kali dijalankan, perlu internet):

| Sumber | Dipakai untuk |
|---|---|
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | *embedding* dokumen untuk BERTopic |
| `w11wo/indonesian-roberta-base-sentiment-classifier` (revisi `ac452dcb…`) | klasifikasi sentimen RQ3 |
| [InSet Lexicon](https://github.com/fajri91/InSet) | pembanding berbasis kamus pada perbandingan metode |
| YouTube Data API v3 | pengumpulan video dan komentar (butuh API key) |
| Akun X (login manual) | scraping hasil pencarian X |

**Perangkat lunak lain:** Jupyter atau VS Code dengan ekstensi Jupyter, dan Git.

## Cara menjalankan

**1. Persiapan**

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Untuk pipeline YouTube, buat file `.env` di folder utama berisi API key YouTube Data API v3.

```
YT_API_KEY=isi_api_key_anda
```

**2. Jalankan notebook secara berurutan**

| # | Notebook | Catatan |
|---|---|---|
| 1 | `youtube/TK2_YouTube_Pipeline.ipynb` | Set `COLLECT_DATA = True`, lalu **Run All**. Kuota API harian tidak cukup untuk sekali jalan, jadi ulangi Run All setiap hari sampai muncul `STATUS: LENGKAP`; progres disimpan otomatis. `COLLECT_DATA = False` menjalankan ulang pembersihan dan EDA tanpa API. |
| 2 | `x/TK2_X_Scraping_Pipeline.ipynb` | Notebook memasang Playwright sendiri. Login pertama dilakukan manual di jendela browser; sesi disimpan di `.auth/` (tidak di-commit). Run All; pencarian yang sudah selesai dilewati saat dijalankan ulang. |
| 3 | `merge/TK2_Merge_YouTube_X.ipynb` | Run All. Tanpa API, selesai dalam beberapa menit. Semua validasi harus PASS. |
| 4 | `rq_preprocessing/TK2_RQ_Preprocessing.ipynb` | Run All. Butuh RAM cukup besar; tutup kernel notebook lain terlebih dahulu. |
| 5 | `analysis/topic_modelling/TK3_Topic_Modelling_RQ1_RQ2.ipynb` | Run All (sekitar 8 menit; embedding dihitung sekali lalu disimpan di `hasil/cache/`). BERTopic dua tingkat dibandingkan dengan LDA untuk RQ1, ditambah analisis wilayah untuk RQ2. Output di `analysis/topic_modelling/hasil/`. |
| 6 | `analysis/deskriptif/TK3_Deskriptif.ipynb` | Run All. Membaca `mbg_processed.csv` (unduh dari Google Drive, lihat bawah). Output di `analysis/deskriptif/hasil/`. |
| 7 | `analysis/sentimen/tk3_sentimen_rq3.ipynb` | Atur `MODE` di sel konfigurasi (bagian 7): `view` menampilkan hasil yang sudah ada; `report` menghitung ulang tabel dan grafik dari file prediksi; `run` mengklasifikasi ulang seluruh dataset (isi `INPUT_DATASET` dengan path `mbg_processed.csv`, perlu waktu lama di CPU). Output di `analysis/sentimen/hasil_RQ3/`. |
| 8 | `analysis/sentimen/TK3_Perbandingan_Metode_RQ3.ipynb` | Run All dari folder utama atau `analysis/sentimen/`. Membutuhkan `analysis/sentimen/hasil_RQ3/anotasi_manual_800.csv` (kolom `doc_id`, `text_for_annotation`, `gold_label`) yang tidak dipublikasikan karena berisi teks level-baris; atur `SAMPLE_FILE` bila berkas ada di tempat lain. Output di `analysis/sentimen/hasil_perbandingan/`. |

Notebook juga bisa dijalankan dari folder utama repositori atau dari Google Colab (pindah ke folder repositori dengan `%cd` sebelum Run All, simpan API key sebagai Colab Secret `YT_API_KEY`).

Langkah 6 sampai 8 hanya membutuhkan `mbg_processed.csv`, sehingga langkah 1 sampai 4 bisa dilewati dengan mengunduh dataset dari Google Drive.

## Konfigurasi penelitian

| Komponen | Konfigurasi |
|---|---|
| *Random seed* | 42 (stabilitas topic modelling diuji dengan seed 1, 2, 3) |
| Korpus topic modelling | Level 1: 88.951 dokumen; Level 2: 15.536 dokumen (RQ2: 8.645 dokumen); minimal 100 dokumen per provinsi |
| Embedding | `paraphrase-multilingual-MiniLM-L12-v2` |
| UMAP | `n_neighbors=15`, `n_components=5`, `min_dist=0.0`, `metric=cosine` |
| Klasterisasi BERTopic | KMeans (`n_init=10`), `k` Level 1 = 20, `k` Level 2 = 15 |
| LDA | `k = 10`; kosakata Level 1 `min_df=10`, `max_df=0.5`; Level 2 `min_df=5`, `max_df=0.5` |
| Sentimen RQ3 | RoBERTa, `max_length=256`, `batch_size=16`, `chunk_size=5000`, perangkat `auto`; 94.936 dokumen layak RQ3 (YouTube 80.428, X 14.508); evaluasi pada 800 dokumen beranotasi manual |
| Perbandingan metode | Split 75% train / 25% test dengan stratifikasi kelas, `SEED=42`; metrik utama macro-F1; LLM nonaktif (`RUN_LLM=False`, model `gpt-4o-mini`, `LLM_MAX_N=60`) |
| Variabel lingkungan | `YT_API_KEY` (YouTube), `OPENAI_API_KEY` (hanya bila `RUN_LLM=True`; teks sampel dikirim ke penyedia API dan dapat menimbulkan biaya) |

Konfigurasi dan versi library tiap run tersimpan di `analysis/topic_modelling/hasil/konfigurasi_run.json` dan `analysis/sentimen/hasil_RQ3/konfigurasi_run.json`. Hasil pengumpulan X dan YouTube bergantung pada waktu pengambilan (data media sosial dapat berubah atau terhapus), karena itu dataset hasil pengumpulan disediakan pada bagian berikut.

## Lokasi data

| Data | Lokasi |
|---|---|
| Kode, grafik, data bersih berukuran kecil, metadata run, kamus data, log | Repositori ini |
| Empat dataset besar (> 100 MB, melebihi batas GitHub) | Google Drive, lihat tabel di bawah |

**Dataset di Google Drive.** Setelah diunduh, taruh setiap file di path yang tertulis, lalu notebook berikutnya bisa langsung dijalankan tanpa mengumpulkan ulang.

| File | Ukuran | Taruh di path | Dihasilkan oleh | Unduh |
|---|---|---|---|---|
| `youtube_unified.csv` | 566 MB | `data/interim/youtube/` | Pipeline YouTube | [Google Drive](https://drive.google.com/file/d/1THhdzuU5J-G-iZ30oT2EC9YX2NsaIIPv/view?usp=drive_link) |
| `comments_clean.csv` | 413 MB | `data/interim/youtube/` | Pipeline YouTube | [Google Drive](https://drive.google.com/file/d/1XodX0gF5Ys4rbaT5-kLIDA2Z-g0fnQqL/view?usp=drive_link) |
| `mbg_merged.csv` | 610 MB | `data/processed/raw_merged/` | Pipeline merge | [Google Drive](https://drive.google.com/file/d/1DJgUZKJmES_pHripBJpS1yk5ZkgiDEzR/view?usp=drive_link) |
| `mbg_processed.csv` | 887 MB | `data/processed/mbg_processed/` | Prapemrosesan per RQ | [Google Drive](https://drive.google.com/file/d/1VfyK_6EUDLwVF7HN9QUXvdKqZqjkzGYR/view?usp=drive_link) |

## Catatan perbandingan metode RQ3

Perbandingan utama yang disajikan dalam laporan mencakup
InSet Lexicon (rule-based), Bag-of-Words + Decision Tree
(machine learning), dan Indonesian RoBERTa (deep learning).
Ketiganya dievaluasi pada 200 dokumen uji yang sama.
Pendekatan LLM zero-shot dan few-shot tersedia sebagai kode
opsional, tetapi belum dijalankan.

Di antara tiga metode perbandingan utama, Indonesian RoBERTa
memperoleh macro-F1 tertinggi (0,5745), dibandingkan
Decision Tree (0,4426) dan InSet Lexicon (0,3689).

Eksperimen eksploratif sebelumnya juga menguji
TF-IDF + Logistic Regression (accuracy 0,840; macro-F1
sekitar 0,6035) dan Bag-of-Words + Multinomial Naive Bayes
(accuracy 0,855; macro-F1 sekitar 0,58).
Keduanya memperoleh hasil agregat lebih tinggi daripada
RoBERTa, tetapi mengenali lebih sedikit contoh kelas positif
(2 dan 1 dari 12), dibandingkan RoBERTa (5 dari 12).

Matriks kebingungan eksperimen eksploratif tersebut disimpan
pada `analysis/sentimen/hasil_perbandingan/eksplorasi_awal/`
agar terpisah dari keluaran perbandingan utama.
