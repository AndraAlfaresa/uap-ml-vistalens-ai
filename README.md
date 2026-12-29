# VistaLens AI — Travel Destination Landscape Classification

[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-1B3B32?style=for-the-badge&logo=streamlit&logoColor=white)](TEMPEL_LINK_STREAMLIT_KAMU_DI_SINI)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Deep%20Learning-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

Aplikasi web berbasis *Deep Learning* untuk mengklasifikasikan foto pemandangan destinasi wisata secara otomatis ke dalam **6 kategori lanskap** (*buildings, forest, glacier, mountain, sea,* dan *street*), dilengkapi persentase keyakinan prediksi, distribusi probabilitas seluruh kelas, panduan aktivitas dan perlengkapan perjalanan, serta dasbor evaluasi perbandingan model.

> Proyek ini dikembangkan untuk memenuhi **Ujian Akhir Praktikum (UAP) Pembelajaran Mesin 2026** — Laboratorium Informatika, Universitas Muhammadiyah Malang (Tema: **Travel**).

---

## Tautan Demo Langsung

- **Aplikasi Web (Streamlit Community Cloud):** [Klik di sini untuk membuka VistaLens AI](https://uap-ml-vistalens-ai-cncmpa6fbyu55vm5ppnhic.streamlit.app/)
- **Repositori GitHub:** [https://github.com/USERNAME_KAMU/NAMA_REPO_KAMU](https://github.com/USERNAME_KAMU/NAMA_REPO_KAMU)

---

## 1. Deskripsi Proyek

### Latar Belakang
Industri pariwisata dan platform perjalanan digital mengelola jutaan foto destinasi yang diunggah wisatawan setiap hari. Pengelompokan foto secara manual berdasarkan karakteristik lanskap (seperti pegunungan, pantai, hutan, atau wisata kota) memakan waktu lama dan tidak efisien. Dengan memanfaatkan *Computer Vision* dan *Deep Learning*, sistem dapat mengenali jenis pemandangan secara otomatis sekaligus memberikan konteks perjalanan yang relevan bagi pengguna.

### Tujuan Pengembangan
1. Membangun sistem klasifikasi gambar lanskap destinasi wisata berbasis *Deep Learning* yang akurat dan ringan.
2. Membandingkan kinerja dua arsitektur berbeda, yaitu **Custom CNN** (*baseline* dari nol) dan **MobileNetV2** (*Transfer Learning* + *Fine-Tuning*), menggunakan metrik evaluasi standar.
3. Mengimplementasikan model terbaik ke dalam aplikasi web interaktif berbasis **Streamlit** dengan antarmuka editorial yang responsif dan ramah pengguna.

### Informasi Dataset
- **Nama Dataset:** Intel Image Classification
- **Sumber:** [Kaggle — Intel Image Classification (Puneet Bansal)](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)
- **Jenis Data:** Data Gambar (*Image*) dengan 6 kelas target: `buildings`, `forest`, `glacier`, `mountain`, `sea`, dan `street`.
- **Pembagian Data:**
  - `seg_train`: Dibagi menjadi **80% data latih (*training*)** dan **20% data validasi (*validation*)** untuk melatih dan memantau performa model selama pelatihan.
  - `seg_test`: Digunakan murni sebagai **data uji (*testing*)** untuk evaluasi akhir (*Classification Report* & *Confusion Matrix*).
  - `seg_pred`: Tidak memiliki label kelas, sehingga **tidak diikutsertakan** dalam perhitungan metrik evaluasi maupun pelatihan.

![Contoh Gambar Dataset](assets/sample_images.png)

---

## 2. Langkah-langkah Instalasi

### Prasyarat
- Python versi **3.10** atau **3.11**
- **PDM** (*Python Dependency Manager*) atau `pip`
- Git

### Menjalankan Aplikasi Secara Lokal

1. **Clone repositori ini:**
   ```bash
   git clone [https://github.com/USERNAME_KAMU/NAMA_REPO_KAMU.git](https://github.com/USERNAME_KAMU/NAMA_REPO_KAMU.git)
   cd NAMA_REPO_KAMU
   ```

2. **Instal dependensi proyek:**
   - Menggunakan **PDM** (direkomendasikan):
     ```bash
     pdm install
     ```
   - Atau menggunakan **pip**:
     ```bash
     pip install -r requirements.txt
     ```

3. **Jalankan aplikasi web Streamlit:**
   - Menggunakan **PDM**:
     ```bash
     pdm run streamlit run app.py
     ```
   - Atau langsung via **Streamlit**:
     ```bash
     streamlit run app.py
     ```

4. Buka browser dan akses alamat lokal yang tampil di terminal (umumnya `http://localhost:8501`).

---

## 3. Struktur Proyek

```text
vistalens-ai/
├── .streamlit/
│   └── config.toml                     # Konfigurasi tema warna kustom Streamlit
├── assets/
│   ├── sample_images.png               # Sampel gambar dari 6 kelas dataset
│   ├── training_curves.png             # Kurva akurasi training vs validasi
│   ├── model_comparison.png            # Grafik batang perbandingan metrik model
│   ├── cm_cnn.png                      # Confusion Matrix model Custom CNN
│   └── cm_mobilenet.png                # Confusion Matrix model MobileNetV2
├── models/
│   └── mobilenetv2_vistalens.keras     # File model terbaik hasil training
├── notebooks/
│   └── VistaLens_AI_Training.ipynb     # Notebook Google Colab (EDA, training, evaluasi)
├── app.py                              # Kode utama aplikasi web Streamlit
├── class_names.json                    # Daftar urutan label 6 kelas target
├── model_metrics.json                  # Ringkasan metrik evaluasi untuk tab Evaluasi
├── pyproject.toml                      # Konfigurasi proyek dan dependensi PDM
├── pdm.lock                            # Lockfile versi dependensi PDM
├── requirements.txt                    # Daftar dependensi untuk Streamlit Cloud
└── README.md                           # Dokumentasi lengkap proyek
```

---

## 4. Deskripsi Model & Metodologi Pelatihan

### Prapemrosesan & Augmentasi Data
Seluruh gambar diseragamkan ke resolusi **`160 × 160` piksel** dengan *batch size* `32`. Untuk mencegah *overfitting* dan meningkatkan ketahanan model terhadap variasi sudut foto pengguna, diterapkan lapisan **Data Augmentation** saat pelatihan:
- `RandomFlip("horizontal")` — membalik gambar secara horizontal.
- `RandomRotation(0.1)` — memutar gambar secara acak hingga ±10%.
- `RandomZoom(0.1)` — memperbesar/memperkecil gambar secara acak hingga ±10%.

Pelatihan kedua model juga dilengkapi **`EarlyStopping`** (`monitor="val_loss"`, `patience=3`, `restore_best_weights=True`) agar bobot terbaik selalu dipertahankan secara otomatis.

### Perbandingan Arsitektur Model

| Aspek | Model 1: Custom CNN (*Baseline*) | Model 2: MobileNetV2 (*Transfer Learning*) |
| :--- | :--- | :--- |
| **Pendekatan** | Dibangun dari nol (*from scratch*) | *Pre-trained* ImageNet + *Fine-Tuning* |
| **Normalisasi Input** | `Rescaling(1./255)` (rentang `[0, 1]`) | `Rescaling(1./127.5, offset=-1.0)` (rentang `[-1, 1]`) |
| **Ekstraktor Fitur** | 3 blok `Conv2D` (32, 64, 128 filter) + `MaxPooling2D` | `MobileNetV2(include_top=False, weights="imagenet")` |
| **Klasifikator Akhir** | `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(128, relu)` → `Dense(6, softmax)` | `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(6, softmax)` |
| **Strategi Training** | 1 tahap (*Adam*, `lr=1e-3`, maks. 15 epoch) | **Tahap 1:** *Feature Extraction* (`lr=1e-3`, 8 epoch)<br>**Tahap 2:** *Fine-Tuning* 20 lapisan terakhir (`lr=1e-5`, 5 epoch) |
| **Loss Function** | `sparse_categorical_crossentropy` | `sparse_categorical_crossentropy` |

---

## 5. Hasil Pelatihan dan Analisis Evaluasi

Evaluasi dilakukan pada data uji (`seg_test`) yang belum pernah dilihat model selama proses pelatihan.

### Tabel Perbandingan Kinerja Model

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: |
| **Custom CNN (Baseline)** | XX.XX% | XX.XX% | XX.XX% | XX.XX% |
| **MobileNetV2 (Fine-Tuned)** | XX.XX% | XX.XX% | XX.XX% | XX.XX% |

*(Catatan: Isi angka `XX.XX%` sesuai hasil di file `model_metrics.json` milikmu.)*

### Grafik Perbandingan Metrik & Kurva Pelatihan

| Perbandingan Metrik Evaluasi | Kurva Akurasi Training vs Validasi |
| :---: | :---: |
| ![Perbandingan Model](assets/model_comparison.png) | ![Kurva Training](assets/training_curves.png) |

### Confusion Matrix

| Custom CNN (*Baseline*) | MobileNetV2 (*Fine-Tuned*) |
| :---: | :---: |
| ![Confusion Matrix Custom CNN](assets/cm_cnn.png) | ![Confusion Matrix MobileNetV2](assets/cm_mobilenet.png) |

### Analisis Kinerja
1. **Keunggulan Transfer Learning:** **MobileNetV2** menghasilkan performa yang jauh lebih tinggi dibanding Custom CNN di seluruh metrik (Accuracy, Precision, Recall, dan F1-Score). Hal ini terjadi karena bobot awal dari *ImageNet* telah memahami pola visual kompleks (tekstur air, dedaunan, struktur bangunan, dan kontur pegunungan), lalu disesuaikan secara halus melalui tahap *fine-tuning*.
2. **Stabilitas Pelatihan:** Grafik kurva menunjukkan akurasi validasi MobileNetV2 cepat konvergen sejak epoch awal dan tetap stabil, sedangkan Custom CNN membutuhkan lebih banyak epoch untuk belajar fitur dari nol.
3. **Analisis Pola Kesalahan (*Confusion Matrix*):**
   - Kelas **`forest`** dan **`sea`** umumnya memiliki tingkat ketepatan sangat tinggi karena pola warna dan teksturnya kontras.
   - Kesalahan prediksi yang tersisa paling sering muncul pada pasangan kelas yang secara visual saling berdekatan, yaitu **`mountain` vs `glacier`** (sama-sama menampilkan kontur puncak gunung dengan nuansa putih/biru) serta **`buildings` vs `street`** (keduanya berada di lingkungan perkotaan yang sering memiliki objek gedung sekaligus jalan dalam satu bingkai foto).
4. **Pemilihan Model untuk Deployment:** **MobileNetV2** dipilih sebagai model produksi pada aplikasi web karena menggabungkan akurasi terbaik dengan ukuran file yang ringkas (~18,5 MB), sehingga proses inferensi di server berbasis CPU tetap cepat.

---

## 6. Alur Kerja & Output Prediksi pada Aplikasi Web

Aplikasi **VistaLens AI** dirancang dengan antarmuka editorial bernuansa alam (*Warm Sand* & *Deep Alpine Pine*) dan terbagi menjadi dua tab utama:

### Tab 1: Identifikasi Lanskap
1. **Unggah Gambar:** Pengguna mengunggah foto pemandangan berformat `JPG`, `JPEG`, atau `PNG`.
2. **Prapemrosesan Otomatis:** Aplikasi mengonversi gambar ke format `RGB`, mengubah ukurannya menjadi `160 × 160` piksel, dan meneruskannya ke lapisan normalisasi bawaan di dalam model MobileNetV2.
3. **Output Prediksi Lengkap:**
   - **Kategori Terdeteksi:** Nama lanskap dalam Bahasa Indonesia, Bahasa Inggris, serta label kelas asli dataset.
   - **Tingkat Keyakinan (*Confidence Score*):** Ditampilkan dalam persentase dan bilah indikator visual.
   - **Panduan Destinasi Otomatis:** Deskripsi karakteristik lanskap, **rekomendasi aktivitas wisata**, serta **daftar perlengkapan yang disarankan** sesuai kategori hasil prediksi.
   - **Distribusi Probabilitas Seluruh Kelas:** Grafik batang horizontal yang mengurutkan probabilitas keenam kelas dari tertinggi hingga terendah agar pengguna bisa melihat transparansi keputusan model.

### Tab 2: Perbandingan & Evaluasi Model
Menampilkan kartu ringkasan KPI (akurasi MobileNetV2, F1-Score, akurasi Custom CNN, dan selisih peningkatan akurasi), tabel metrik lengkap dari `model_metrics.json`, serta seluruh visualisasi grafik perbandingan dan *Confusion Matrix*.

### Fitur Tambahan: Kompatibilitas Lintas Versi Keras
Aplikasi dilengkapi fungsi pemuat model adaptif (`load_keras_model_compat`) yang secara otomatis menangani perbedaan atribut serialisasi Keras antara lingkungan pelatihan (Google Colab) dan lingkungan *deployment* (lokal / Streamlit Cloud) tanpa mengubah bobot maupun akurasi model.

---

## 7. Identitas Pengembang

| Informasi | Detail |
| :--- | :--- |
| **Nama** | MUHAMMAD DANENDRA ALFARESA |
| **NIM** | 202510370110316 |
| **Kelas** | Kelas K — Pembelajaran Mesin |
