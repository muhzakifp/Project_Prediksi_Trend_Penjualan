# Proyek Akhir Kecerdasan Buatan (CBL-1): Prediksi Tren Penjualan Toko Ritel

Repositori ini berisi pengembangan solusi *Machine Learning* secara *end-to-end* untuk studi kasus **Prediksi Tren Penjualan Toko Ritel** menggunakan pendekatan **Supervised Learning (Regresi & Klasifikasi)**, mulai dari tahap perumusan masalah, pengolahan data, pemodelan, hingga *deployment* model melalui layanan REST API (**FastAPI**).

Proyek ini disusun untuk memenuhi tugas terstruktur **Case Based Learning (CBL-1)** pada mata kuliah Kecerdasan Buatan, Program Studi D4 Teknologi Rekayasa Perangkat Lunak, Politeknik Negeri Cilacap.

## 👥 Identitas Kelompok

* **Nama Kelompok:** Kelompok 1 (Satu)

* **Mata Kuliah:** Kecerdasan Buatan (Semester 3 / 3 SKS)

* **Dosen Pengampu:** Adlan Nugroho, S.Kom., M.T.I.

* **Program Studi:** D4 Teknologi Rekayasa Perangkat Lunak — Jurusan Komputer dan Bisnis, Politeknik Negeri Cilacap

### Anggota Kelompok

| No. | Nama Lengkap | NIM | 
| ----- | ----- | ----- | 
| 1 | Dea Apriani | 250215038 | 
| 2 | Irma Siti Wahyuni | 250115048 | 
| 3 | Bintang Fajar Jolya Anggara | 250315037 | 
| 4 | Muhammad Zaki Fadhila Putra | 250315056 | 
| 5 | Hauzan Arhab | 250315045 | 

## 📋 Deskripsi Tugas

Sesuai dengan panduan penugasan **`CBL_AI_2026_TRPL_2.docx`**, mahasiswa diminta merancang dan mengimplementasikan sebuah solusi berbasis *Machine Learning* secara menyeluruh (*end-to-end*) untuk menyelesaikan permasalahan nyata menggunakan dataset publik atau dataset empiris (*real-world dataset*).

Alur pengerjaan proyek ini terbagi ke dalam tiga tahapan utama:

1. **Perumusan Masalah dan Pengumpulan Data**
   Mengidentifikasi permasalahan nyata yang relevan pada data transaksi toko ritel (`DatasetPenjualanToko_2.csv` berisi 200.000 transaksi periode 2023–2024), serta memberikan justifikasi pemilihan pendekatan **Supervised Learning**:

   * **Regresi (*Regression*):** Memprediksi jumlah unit terjual (`Units_Sold`) dan mengestimasi total pendapatan (`Revenue`).

   * **Klasifikasi (*Classification*):** Memprediksi tingkat permintaan penjualan (`Demand_Level`: *Low*, *Medium*, *High*).

2. **Pemodelan dan Evaluasi**
   Melakukan eksplorasi data (EDA), pembersihan dan prapemrosesan data (*preprocessing*, *feature engineering*, dan *time-based split*), melatih serta membandingkan beberapa algoritma *Machine Learning*, dan mengevaluasi kinerjanya menggunakan metrik yang relevan (MAE, RMSE, $R^2$ Score untuk regresi; Accuracy, F1-Score, dan Confusion Matrix untuk klasifikasi). Pipeline model terbaik selanjutnya disimpan dalam format berkas **`.joblib`**.

3. **Implementasi Model Serving (REST API)**
   Mengintegrasikan model terlatih (`.joblib`) ke dalam layanan **REST API menggunakan FastAPI**. Layanan ini mampu menerima masukan data baru dalam format JSON dan mengembalikan hasil prediksi secara *real-time*, yang dapat diuji langsung melalui antarmuka dokumentasi interaktif **`/docs`**.

## 📂 Struktur Direktori Proyek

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
│   ├── main.py                             # Source code REST API (FastAPI)
│   └── requirements.txt                    # Daftar dependensi Python
├── docs/
│   ├── rencana_proyek_cbl_ai.md            # Dokumen perencanaan proyek
│   └── bukti_pengujian_api.png             # Bukti pengujian endpoint /docs
└── README.md

```

## 🚀 Cara Menjalankan Proyek Secara Lokal

1. **Clone atau masuk ke direktori proyek**

   ```
   cd Project_Prediksi_Trend_Penjualan
   
   ```

2. **Aktifkan *virtual environment* & instal dependensi**

   ```
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   # venv\Scripts\activate    # Windows
   pip install -r api/requirements.txt
   
   ```

3. **Jalankan server FastAPI**

   ```
   uvicorn api.main:app --reload
   
   ```

4. **Uji endpoint melalui dokumentasi interaktif**
   Buka browser dan akses alamat berikut:

   ```
   http://127.0.0.1:8000/docs
   
   ```
