# Klasifikasi-Varietas-Ikan-Koi-Berbasis-CNN-Murni-from-scratch-dan-Rekomendasi-Perawatan
Model CNN murni (from scratch) untuk klasifikasi varietas ikan koi pada dataset terbatas beserta narasi rekomendasi perawatan.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/USERNAME/NAMA-REPO/blob/main/Klasifikasi_Koi_CNN_Murni_Final.ipynb)

Proyek akhir mata kuliah **Kecerdasan Buatan**, Program Studi Ilmu Komputer, Universitas Haluoleo.
Proyek ini mengklasifikasikan foto ikan koi ke dalam **5 kelas** (Asagi, Kohaku, Showa, Tancho, dan Other) memakai **CNN murni**, yaitu jaringan konvolusi yang dibangun dan dilatih dari nol (bobot awal acak) dengan TensorFlow/Keras. Seluruh alur kerja ada di satu notebook: pembersihan dataset, pembagian data, augmentasi, pelatihan, analisis overfitting, evaluasi, dan visualisasi *feature map*.

## Aturan yang diikuti

- Tanpa *transfer learning* (tidak memakai bobot pra-latih apa pun).
- Tanpa YOLO, Faster R-CNN, atau model deteksi objek lain. Tugasnya murni klasifikasi.
- Fokus pada pemahaman alur kerja dan analisis overfitting, bukan pada angka akurasi tertinggi.

## Hasil utama

Evaluasi pada **data uji** (130 gambar yang tidak dipakai saat pelatihan maupun pemantauan):

| Metrik | Nilai |
|---|---|
| Akurasi | **86,9%** (113 dari 130 gambar benar) |
| Macro F1 | **0,874** |

| Kelas | Precision | Recall | F1 |
|---|---|---|---|
| Asagi | 1,000 | 0,769 | 0,870 |
| Kohaku | 1,000 | 0,885 | 0,939 |
| Other | 0,657 | 0,885 | 0,754 |
| Showa | 0,852 | 0,885 | 0,868 |
| Tancho | 0,960 | 0,923 | 0,941 |

![Confusion matrix data uji](images/confusion_matrix.png)

Temuan dari confusion matrix:

- 12 dari 17 kesalahan jatuh ke kelas **Other**, sehingga precision Other paling rendah (0,657).
- Asagi paling sering terlewat (recall 0,769), terutama ditebak sebagai Other.
- Showa dan Tancho tidak pernah tertukar satu sama lain.

Karena data uji hanya 130 gambar, akurasi 86,9% punya rentang ketidakpastian sekitar 81-93% (interval kepercayaan 95%). Angka ini sebaiknya dibaca sebagai perkiraan, bukan nilai pasti.

### Kurva pelatihan model utama

![Kurva akurasi dan loss model utama](images/kurva_model_utama.png)

Pelatihan berhenti di epoch 39 oleh *EarlyStopping*, dan bobot terbaik berasal dari epoch 27.

### Perbandingan dengan model tanpa regularisasi

Sebagai pembanding, model dasar dilatih tanpa Dropout, BatchNorm, dan EarlyStopping. Pada epoch terakhir akurasi latihnya mencapai 0,990 sedangkan validasinya 0,854, dan loss validasi naik kembali, tanda overfitting. Model utama kurvanya lebih stabil, tetapi akurasi validasinya tidak jauh lebih tinggi daripada model dasar. Jadi manfaat regularisasi di sini lebih ke kestabilan, bukan lonjakan akurasi.

![Perbandingan akurasi validasi](images/perbandingan_validasi.png)

## Arsitektur dan pengaturan

- Input gambar 128 x 128 x 3 (RGB).
- 4 blok konvolusi, tiap blok: `Conv2D 3x3 (padding same)` → `BatchNormalization` → `ReLU` → `MaxPooling 2x2`. Jumlah filter 32, 64, 128, 128.
- `Flatten` → `Dense(64, ReLU)` dengan `Dropout` → `Dense(5, softmax)`.
- Total sekitar 766 ribu parameter (766.565).
- Loss: *sparse categorical cross-entropy*. Optimizer: Adam, learning rate awal 0,001.
- Callback: `ReduceLROnPlateau` (faktor 0,5, patience 5) dan `EarlyStopping` (patience 12).
- Batch size 16, maksimum 60 epoch, seed 42.
- Augmentasi ringan hanya pada data latih: flip horizontal, rotasi sekitar ±11°, zoom ±10%, brightness ±10%, kontras ±10%.

## Cara menjalankan di Colab

1. Klik tombol **Open in Colab** di atas (atau buka `Klasifikasi_Koi_CNN_Murni_Final.ipynb` lewat Colab).
2. Siapkan dataset (lihat bagian berikutnya), lalu unggah ke Google Drive di `MyDrive/Jenis_Ikan_Koi/` sebagai `Dataset_gabungan.zip`, atau sebagai folder bernama `Dataset_gabungan`.
3. Aktifkan GPU lewat *Runtime → Change runtime type → T4 GPU* (opsional, CPU juga bisa karena datanya kecil).
4. Jalankan semua sel dari atas ke bawah (*Runtime → Run all*) dan izinkan akses Google Drive saat diminta.
5. Jika lokasi file di Drive berbeda, ubah `ZIP_PATH` atau `DATASET_DIR_DRIVE` di sel konfigurasi (sel kode pertama).

Catatan reproduksi: seed diset 42, tetapi hasil bisa berbeda tipis antar-run (beberapa persen) karena operasi GPU tidak sepenuhnya deterministik dan versi library Colab bisa berubah.

## Dataset

Dataset gabungan memiliki 5 kelas dengan struktur folder:

```
Dataset_gabungan/
├── Asagi/
├── Kohaku/
├── Other/
├── Showa/
└── Tancho/
```

- **Sumber:** [ISI: nama dan tautan sumber "koim" dan "imkoi"].
- **Lisensi:** [ISI: lisensi atau ketentuan penggunaan tiap sumber. Periksa sebelum mengunggah gambar ke repositori publik].
- **Pembersihan:** duplikat dan gambar salah label dikeluarkan (otomatis lewat korelasi gambar, lalu dicek manual), kemudian jumlah gambar disamakan ke kelas terkecil, yaitu **170 gambar per kelas** (850 gambar total).
- **Pembagian:** 70% latih, 15% validasi, 15% uji per kelas, yaitu 590 / 130 / 130 gambar. Pembagian dilakukan sebelum augmentasi untuk mencegah kebocoran data.
- **Menyusun ulang:** [ISI: langkah singkat, misalnya "unduh kedua sumber, pilih gambar sesuai `manifest.csv`, taruh ke folder kelas masing-masing"]. Berkas `manifest.csv` berisi daftar gambar yang dipakai beserta kelasnya.

Gambar dataset tidak disertakan di repositori ini. [ISI: ubah kalimat ini jika kalian memang mengunggahnya.]

## Keterbatasan

- **Data kecil:** hanya 170 gambar per kelas dan 130 gambar uji, sehingga hasil sensitif terhadap pembagian data dan ketidakpastiannya cukup lebar.
- **Latar dan sudut foto:** sebagian besar foto berlatar kolam biru, sehingga model berisiko memakai latar sebagai petunjuk (*shortcut learning*). Model juga cenderung kurang tahan pada foto yang sangat gelap atau sangat terang, atau dengan sudut pengambilan berbeda. Dugaan ini belum diuji dengan Grad-CAM atau uji kecerahan.
- **Kelas Other:** tidak berisi hewan atau objek lain, jadi perilaku model pada gambar di luar domain (bukan ikan) belum teruji. Kelas ini juga paling beragam sehingga paling sering menjadi tempat salah tebak.
- **Regularisasi:** Dropout, BatchNorm, dan EarlyStopping memperbaiki kestabilan, tetapi tidak menaikkan akurasi validasi secara berarti dibanding model dasar.
- **Reproduksibilitas:** hasil antar-run dapat selisih beberapa persen walau seed sama.

## Anggota kelompok, dosen, dan referensi

- **Anggota:** [ISI: nama dan NIM semua anggota]
- **Dosen pengampu:** [ISI: nama dosen mata kuliah Kecerdasan Buatan]
- **Mata kuliah:** Kecerdasan Buatan, Universitas Haluoleo
- **Referensi:** [ISI: daftar referensi, misalnya dokumentasi TensorFlow/Keras, artikel CNN, dan sumber dataset]
