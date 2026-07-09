# Bank Customer Churn Analytics

Proyek analisis data end-to-end (SQL + Python) yang mensimulasikan pekerjaan harian seorang Data Analyst di bank: mengubah data mentah yang berantakan menjadi insight dan rekomendasi bisnis yang bisa langsung ditindaklanjuti oleh tim retensi nasabah.

**🔗 Live demo:** `https://dkhrisadi.github.io/bank-churn-analytics/`

---

## Latar belakang & tujuan

Dataset publik bertema churn nasabah bank disintesis ulang (10.000 baris) lalu **sengaja "dikotori"** — missing value, duplikat, inkonsistensi format, outlier — untuk mereplikasi kondisi data mentah yang lazim ditemui di lapangan (input manual, migrasi sistem lama, export Excel). Proyek ini didesain untuk menunjukkan kemampuan menyelesaikan satu siklus penuh analisis data: **profiling → cleaning → eksplorasi → modeling → rekomendasi**, bukan hanya satu tahap saja.

## Apa yang dikerjakan

| Tahap | Notebook | Deskripsi |
|---|---|---|
| 1. Data Generation | `00_data_dirtying.ipynb` | Membuat dataset sintetis realistis, lalu mengotorinya secara terkontrol |
| 2. Data Wrangling | `01_data_wrangling_sql.ipynb` | Profiling data kotor dengan **query SQL**, cleaning & feature engineering dengan **pandas** |
| 3. Exploratory Data Analysis | `02_eda_plotly.ipynb` | Agregasi SQL + visualisasi interaktif **Plotly** untuk menemukan pola churn |
| 4. Modeling | `03_churn_modeling.ipynb` | Model prediksi churn (Logistic Regression & Random Forest) + rekomendasi bisnis |

## Output yang dihasilkan

- **4 notebook** (`.ipynb`) berisi kode, narasi analisis, dan hasil eksekusi lengkap (termasuk seluruh grafik).
- **Database SQLite** (`bank.db`) dan dataset bersih (`bank_churn_clean.csv`) siap dipakai ulang.
- **Landing page** (`docs/index.html`) yang merangkum ringkasan proyek, metrik utama, dan tautan ke tiap notebook — dirancang agar mudah ditelusuri tanpa perlu membuka file satu per satu.
- **5+ visualisasi interaktif** (churn per kota, usia × status keaktifan, distribusi saldo, jumlah produk, korelasi fitur, ROC curve, feature importance).
- **Rekomendasi bisnis** berbasis data untuk tim retensi nasabah.

## Ditujukan untuk siapa

Repositori ini disiapkan sebagai **portofolio lamaran magang Data Analyst di sektor perbankan**, dan ditujukan kepada:

- **Recruiter / HR** yang ingin memverifikasi secara cepat kemampuan teknis kandidat tanpa harus membaca kode baris demi baris — cukup buka landing page untuk melihat ringkasan alur kerja, metrik, dan temuan utama.
- **Hiring manager / tim data & analytics** yang ingin menilai kedalaman proses berpikir kandidat: bagaimana data kotor diprofiling, keputusan cleaning apa yang diambil dan kenapa, serta bagaimana insight diterjemahkan menjadi rekomendasi bisnis — bukan sekadar menjalankan model.

## Manfaat bagi pembaca

- **Hemat waktu review**: satu landing page merangkum keseluruhan proyek, sehingga reviewer bisa menilai kualitas kerja dalam hitungan menit.
- **Bukti kompetensi end-to-end**: mencakup seluruh kompetensi inti yang dibutuhkan (SQL, data wrangling, visualisasi, statistik dasar, machine learning) dalam satu alur kerja yang koheren, bukan potongan latihan terpisah.
- **Transparansi proses berpikir**: setiap keputusan cleaning dan pemilihan model disertai alasan di dalam notebook, memudahkan reviewer menilai cara kandidat bernalar terhadap data — bukan hanya hasil akhirnya.
- **Siap dipakai ulang**: dataset dan database yang dihasilkan terstruktur rapi dan bisa langsung dipakai untuk eksplorasi lanjutan oleh siapa pun yang membuka repo ini.

---

## Struktur repositori

```
notebooks/
  00_data_dirtying.ipynb        # generate + kotori dataset
  01_data_wrangling_sql.ipynb   # SQL profiling + pandas cleaning
  02_eda_plotly.ipynb           # SQL agregasi + EDA interaktif Plotly
  03_churn_modeling.ipynb       # Logistic Regression vs Random Forest
data/
  bank_churn_dirty.csv          # output notebook 00
  bank_churn_clean.csv          # output notebook 01
  bank.db                       # SQLite, dipakai notebook 01–03
docs/
  index.html                    # landing page (GitHub Pages)
  00..03_*.html                 # hasil export notebook (sudah dieksekusi)
```

## Tech stack

SQL (SQLite) · Python · Pandas · NumPy · Plotly · Scikit-learn

## Ringkasan temuan

- Nasabah **tidak aktif** adalah prediktor churn terkuat di semua kelompok usia.
- Satu kota konsisten berada di atas rata-rata churn nasional — kandidat prioritas kampanye retensi lokal.
- Kepemilikan **≥3 produk** justru berasosiasi dengan churn lebih tinggi, indikasi cross-sell kurang tepat sasaran.
- Random Forest mengungguli baseline Logistic Regression pada metrik AUC (lihat notebook `03`).

## Catatan metodologi

Dataset bersifat **sintetis**, dibuat mengikuti skema publik yang umum dipakai untuk studi kasus churn perbankan (`Churn_Modelling`), lalu dikotori secara terkontrol untuk mendemonstrasikan proses data wrangling. Pola churn di dalamnya disimulasikan agar merepresentasikan hubungan yang masuk akal secara bisnis (misal: nasabah tidak aktif dan usia lebih tua cenderung lebih berisiko churn), bukan diambil dari data nasabah riil.
