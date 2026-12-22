# Rencana Pengembangan Proyek AI: Prediksi Tren Penjualan Toko Ritel

**Mata Kuliah:** Kecerdasan Buatan (CBL-1)

**Nama Kelompok : 1 (satu)**

**Anggota Kelompok :**  

1. Dea Apriani / 250215038

2. Irma Siti Wahyuni / 250115048

3. Bintang Fajar Jolya Anggara / 250315037

4. Muhammad Zaki Fadhila Putra /250315056

5. Hauzan Arhab / 250315045

**Program Studi:** D4 Teknologi Rekayasa Perangkat Lunak — Politeknik Negeri Cilacap

**Pendekatan:** Supervised Learning (Regresi & Klasifikasi)

**Dataset:** `DatasetPenjualanToko_2.csv`

## 1. Identifikasi dan Justifikasi Permasalahan

### Latar Belakang Masalah

Toko ritel dengan banyak cabang dan variasi produk menghadapi tantangan dalam mengelola stok barang dan merencanakan strategi promosi. Berdasarkan data transaksi historis selama 2 tahun (`1 Januari 2023 – 31 Desember 2024`, sebanyak 200.000 transaksi), volume penjualan dan pendapatan menunjukkan fluktuasi musiman yang signifikan (terdapat lonjakan tajam pada bulan tertentu seperti April/Mei dan November/Desember). Tanpa sistem prediksi berbasis data, pengelola toko berisiko mengalami:

1. **Kehabisan stok (*stockout*)** pada periode permintaan tinggi.

2. **Penumpukan stok (*overstock*)** untuk produk yang kurang diminati.

3. **Ketidakefektifan strategi promosi** karena sulit mengidentifikasi segmen transaksi yang berpotensi tinggi vs. rendah.

### Mengapa Relevan dengan Machine Learning?

Pola penjualan dipengaruhi oleh kombinasi non-linear antara waktu (bulan, hari, akhir pekan), kategori produk, harga satuan, dan lokasi toko. Aturan manual atau rata-rata sederhana tidak mampu menangkap interaksi kompleks tersebut dari 200.000 baris data historis. Machine Learning dapat mempelajari pola tersebut secara otomatis dan memberikan prediksi yang terukur melalui layanan REST API.

## 2. Perumusan Solusi Machine Learning (Supervised Learning)

Sesuai rencana kelompok Anda untuk menggunakan pendekatan **Supervised Learning (Regresi dan Klasifikasi)**, permasalahan ini dibagi menjadi dua tugas (*task*) yang saling melengkapi:

| Aspek | Tugas A: Regresi (*Regression*) | Tugas B: Klasifikasi (*Classification*) | 
| ----- | ----- | ----- | 
| **Permasalahan** | Memprediksi **jumlah unit produk yang akan terjual** (`Units_Sold`) dan mengestimasi total pendapatan (`Revenue = Units_Sold × Unit_Price`). | Memprediksi **kelas/status permintaan penjualan** (`Demand_Level`), yaitu apakah suatu transaksi/hari tergolong **Tinggi (`High`)**, **Sedang (`Medium`)**, atau **Rendah (`Low`)** berdasarkan kuantil `Units_Sold`. | 
| **Target (`y`)** | `Units_Sold` (numerik kontinu) | `Demand_Level` (kategorikal: `Low`, `Medium`, `High`) | 
| **Manfaat Bisnis** | Membantu estimasi angka stok dan proyeksi omzet. | Memudahkan pengambilan keputusan cepat (*alerting* untuk stok prioritas atau promo). | 
| **Metrik Evaluasi** | MAE, RMSE, $R^2$ Score | Accuracy, Precision, Recall, F1-Score, Confusion Matrix | 

> **Catatan Anti *Data Leakage*:** Pada kedua tugas, kolom `Revenue` dan `Profit` **tidak boleh** dimasukkan sebagai fitur input karena nilainya dihitung langsung dari `Units_Sold`.

## 3. Pengumpulan dan Eksplorasi Data (EDA)

### Profil Dataset (`DatasetPenjualanToko_2.csv`)

* **Ukuran:** 200.000 baris transaksi (1 Jan 2023 – 31 Des 2024).

* **Kualitas Data Awal:** 0 *missing values* dan 0 baris duplikat.

* **Fitur Utama:**

  * `Date`: Tanggal transaksi (`DD/MM/YYYY`)

  * `Category`: 7 kategori produk (*Groceries, Drinks, Personal Care, Snacks, Smokes, Health, Instant Noodles*)

  * `Product_Name`: 20 jenis produk

  * `Province`: 6 provinsi lokasi toko

  * `Units_Sold`: Jumlah unit terjual (rata-rata $14{,}92$, rentang $1 - 60$)

  * `Unit_Price` & `Unit Cost`: Harga jual dan harga modal per unit

  * `Revenue`: Total pendapatan transaksi

* **Temuan Penting EDA:**

  * Terdapat 7.927 transaksi dengan indikasi diskon/promo (`Revenue < Units_Sold × Unit_Price`).

  * Penjualan mengalami lonjakan musiman berulang pada bulan-bulan tertentu (April/Mei dan November/Desember).

### Aktivitas EDA yang Harus Dilakukan di Notebook (`.ipynb`)

1. Menampilkan `.info()`, `.describe()`, pengecekan *missing value*, dan duplikasi.

2. Visualisasi tren pendapatan bulanan (line chart 2023–2024).

3. Visualisasi perbandingan total pendapatan per `Category` dan per `Province` (bar chart).

4. Distribusi target `Units_Sold` (histogram/boxplot) untuk melihat persebaran data dan menentukan batas kelas `Low`, `Medium`, `High`.

## 4. Pembersihan dan Preprocessing Data

Berdasarkan karakteristik unik file `DatasetPenjualanToko_2.csv`, langkah preprocessing wajib dilakukan secara berurutan:

1. **Load Data dengan Delimiter Khusus:** Gunakan `sep=';'` dan hapus kolom kosong (`Unnamed`) di ujung kanan.

2. **Normalisasi Nama & Format Angka:**

   * Bersihkan spasi pada nama kolom (`df.columns.str.strip()`).

   * Konversi `Unit_Price` dan `Unit Cost` ke skala Rupiah penuh (`* 1000`).

   * Hapus spasi dan tanda titik ribuan pada `Revenue`, lalu konversi ke `float`.

3. **Feature Engineering (Ekstraksi Fitur Waktu):**

   * Konversi `Date` menjadi `datetime`.

   * Buat fitur baru: `Month` (1–12), `Day_of_Week` (0–6), `Is_Weekend` (0/1), dan `Quarter` (1–4).

4. **Pembuatan Label Klasifikasi (`Demand_Level`):**

   * Gunakan pembagian berbasis distribusi (`pd.qcut` atau ambang batas bisnis), misalnya: `Low` ($\le 10$ unit), `Medium` ($11 - 20$ unit), `High` ($> 20$ unit).

5. **Pembagian Data (*Time-Based Split*):**

   * **Data Latih (Train):** Januari 2023 – September 2024.

   * **Data Uji (Test):** Oktober 2024 – Desember 2024.

   * *(Dipilih dibanding random split agar evaluasi mencerminkan kemampuan memprediksi masa depan).*

6. **Encoding & Scaling (di dalam `ColumnTransformer` + `Pipeline`):**

   * Fitur numerik (`Month`, `Day_of_Week`, `Is_Weekend`, `Quarter`, `Unit_Price`) $\rightarrow$ `StandardScaler()`.

   * Fitur kategorikal (`Category`, `Product_Name`, `Province`) $\rightarrow$ `OneHotEncoder(handle_unknown='ignore')`.

## 5. Pembangunan Model Machine Learning

Sesuai tahapan CBL untuk melatih dan membandingkan beberapa algoritma:

### A. Model Regresi (Prediksi `Units_Sold`)

1. **Ridge Regression** (*Baseline*): Cepat, sederhana, dan menjadi tolok ukur awal.

2. **Random Forest Regressor**: Tangguh terhadap data tabular campuran dan tidak mudah *overfitting*.

3. **HistGradientBoosting Regressor** (*atau XGBoost*): Efisien untuk data 200.000 baris dan mampu menangkap pola musiman non-linear.

### B. Model Klasifikasi (Prediksi `Demand_Level`)

1. **Logistic Regression** (*Baseline*): Sederhana dan mudah diinterpretasi.

2. **Random Forest Classifier**: Baik untuk klasifikasi multi-kelas pada fitur kategorikal.

3. **HistGradientBoosting Classifier** (*atau XGBoost*): Cepat dan umumnya memberikan akurasi & F1-Score tertinggi.

## 6. Evaluasi dan Optimasi Model

* **Metrik Regresi:** Bandingkan ketiga model menggunakan **MAE**, **RMSE**, dan $R^2$ **Score**. Pilih model dengan RMSE terendah.

* **Metrik Klasifikasi:** Bandingkan menggunakan **Accuracy**, **F1-Score (macro/weighted)**, dan tampilkan **Confusion Matrix**.

* **Hyperparameter Tuning:** Lakukan optimasi pada model terbaik (misalnya dengan `RandomizedSearchCV` atau `GridSearchCV`) untuk parameter seperti `max_depth`, `learning_rate`, atau `n_estimators`.

* **Penyimpanan Artefak:** Simpan masing-masing pipeline terbaik (termasuk preprocessing) ke dalam file:

  * `model_regresi_penjualan.joblib`

  * `model_klasifikasi_permintaan.joblib`

## 7. Integrasi Pipeline dan Model Serving (REST API - FastAPI)

Integrasikan kedua file `.joblib` ke dalam satu aplikasi **FastAPI (`main.py`)** agar dapat diuji langsung melalui antarmuka dokumentasi interaktif **`/docs`**.

### Rancangan Endpoint

* `GET /` : *Health check* untuk memastikan layanan aktif.

* `POST /predict/regression` : Menerima input fitur JSON dan mengembalikan `predicted_units_sold` serta `estimated_revenue`.

* `POST /predict/classification` : Menerima input fitur JSON dan mengembalikan prediksi kelas permintaan (`Low`, `Medium`, `High`) beserta probabilitasnya.

### Contoh Request JSON

```
{
  "Month": 12,
  "Day_of_Week": 5,
  "Is_Weekend": 1,
  "Quarter": 4,
  "Unit_Price": 5000,
  "Category": "Snacks",
  "Product_Name": "Nabati Wafer",
  "Province": "Jawa Tengah"
}

```

### Contoh Response JSON

```
{
  "predicted_units_sold": 14,
  "estimated_revenue": 70000.0,
  "demand_level": "Medium"
}

```

## 8. Struktur Direktori & Paket Luaran CBL

Pastikan seluruh artefak bukti dukung dikumpulkan dalam satu folder proyek yang rapi:

```
proyek-prediksi-penjualan/
├── data/
│   ├── DatasetPenjualanToko_2.csv          # Dataset mentah
│   └── dataset_cleaned.csv                 # Dataset hasil preprocessing
├── notebook/
│   └── eksperimen_dan_pemodelan.ipynb      # EDA, preprocessing, training, evaluasi, tuning
├── models/
│   ├── model_regresi_penjualan.joblib      # Pipeline regresi terlatih
│   └── model_klasifikasi_permintaan.joblib # Pipeline klasifikasi terlatih
├── api/
│   ├── main.py                             # Source code FastAPI
│   └── requirements.txt                    # Daftar library Python
└── docs/
    ├── rencana_proyek_cbl_ai.md            # Dokumen perencanaan ini
    └── bukti_pengujian_api.png             # Screenshot pengujian /docs

```

## 9. Jadwal Pengerjaan Tim (Minggu 9 – 15)

| Minggu | Fokus Kegiatan | Luaran | 
| ----- | ----- | ----- | 
| **9–10** | Identifikasi masalah, pengumpulan dataset, & EDA | Laporan Bab 1–2, grafik EDA | 
| **11** | Preprocessing, *feature engineering*, & *time-based split* | `dataset_cleaned.csv` | 
| **12** | Pelatihan model regresi & klasifikasi, evaluasi, & tuning | Notebook `.ipynb` & file `.joblib` | 
| **13** | Integrasi pipeline ke FastAPI & pengujian endpoint `/docs` | `main.py` & screenshot bukti uji JSON | 
| **14–15** | Penyusunan laporan akhir, slide presentasi, & simulasi demo | Presentasi & paket folder proyek | 
