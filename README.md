# Klasifikasi-Varietas-Ikan-Koi-Berbasis-CNN-Murni-from-scratch-dan-Rekomendasi-Perawatan

Proyek akhir mata kuliah **Kecerdasan Buatan**, Program Studi Ilmu Komputer, Universitas Halu Oleo, Kendari.

Proyek ini mengklasifikasikan foto ikan koi ke dalam **5 kelas** (Kohaku, Showa, Tancho, Asagi, dan Other) memakai **CNN murni**, yaitu jaringan konvolusi yang dibangun dan dilatih dari nol (bobot awal acak) dengan TensorFlow/Keras. Seluruh alur kerja ada di notebook: pembersihan dataset, pembagian data, augmentasi, pelatihan, analisis overfitting, evaluasi, dan visualisasi *feature map*. Versi Final juga memuat **prototipe sederhana** alur foto → varietas → saran perawatan umum.

## Aturan yang diikuti

- Tanpa *transfer learning* (tidak memakai bobot pra-latih apa pun).
- Tanpa YOLO, Faster R-CNN, atau model deteksi objek lain. Tugas utamanya klasifikasi.
- Fokus pada pemahaman alur kerja dan analisis overfitting, bukan pada angka akurasi tertinggi.

## Isi repositori

```
├── README.md
├── requirements.txt
├── Klasifikasi_Koi_CNN_Murni_Sesuai_PPT.ipynb
└── Klasifikasi_Koi_CNN_Murni_Final.ipynb
```

| Notebook | Isi | Buka di Colab |
|---|---|---|
| `Klasifikasi_Koi_CNN_Murni_Sesuai_PPT.ipynb` | Alur klasifikasi lima kelas. Output yang tersimpan di dalamnya adalah hasil yang dipakai pada PPT dan paper. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/17Uv4Q4sy0Y0GQiaUpcah_bWwmGZ5N05Z?usp=sharing) |
| `Klasifikasi_Koi_CNN_Murni_Final.ipynb` | Alur yang sama, ditambah bagian 13-15: prototipe foto → varietas → saran umum, penolakan foto yang tidak dikenali, dan uji ambang keyakinan. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/14cLPvTAo8TIrN5FpBsluyk0C6vp1hXu8?usp=sharing) |

## Hasil

Hasil lengkap (classification report, confusion matrix, kurva latih vs validasi, dan eksperimen pembanding tanpa vs dengan regularisasi) ada pada output sel di masing-masing notebook dan di paper.

Angka bisa berbeda tipis setiap kali model dilatih ulang, termasuk antara kedua notebook di atas yang kode pelatihannya sama. Penyebabnya bobot awal acak dan komputasi GPU yang tidak sepenuhnya deterministik, walaupun seed sudah diset 42. Karena itu angka pada paper dan PPT adalah hasil satu kali pelatihan tertentu, yaitu yang tersimpan di notebook `Sesuai_PPT`.

## Arsitektur dan pengaturan

- Input gambar 128 x 128 x 3 (RGB), nilai piksel diskalakan 1/255.
- 4 blok konvolusi, tiap blok: `Conv2D 3x3 (padding same, tanpa bias)` → `BatchNormalization` → `ReLU` → `MaxPooling 2x2`. Jumlah filter 32, 64, 128, 128.
- `Flatten` → `Dropout 0,5` → `Dense 64 (ReLU)` → `Dropout 0,25` → `Dense 5 (softmax)`.
- Total 766.565 parameter.
- Loss: *sparse categorical cross-entropy*. Optimizer: Adam, learning rate awal 0,001.
- Callback: `ReduceLROnPlateau` dan `EarlyStopping` (patience 12, mengembalikan bobot terbaik).
- Batch size 16, maksimum 60 epoch, seed 42.
- Augmentasi ringan hanya pada data latih: flip horizontal, rotasi sekitar ±11°, zoom ±10%, brightness ±10%, kontras ±10%.

## Prototipe rekomendasi perawatan (notebook Final)

Bagian 13-15 pada notebook Final menunjukkan alur: **foto koi → CNN → varietas → saran umum**.

- Prediksi **Other** ditolak, karena bukan salah satu dari empat varietas target.
- Prediksi dengan keyakinan di bawah **ambang 0,60** ditolak, karena model tidak yakin.
- Selain itu, ditampilkan varietas beserta catatan umum perawatan (misalnya pakan bersumber karotenoid untuk kecerahan warna merah, dan menjaga kualitas air).
- Bagian 15 memperlihatkan efek berbagai nilai ambang pada data uji.

Ini **prototipe sederhana berbasis aturan**, bukan sistem rekomendasi yang divalidasi pakar. Catatan perawatannya bersifat umum dan merek, dosis, serta jadwal pakan perlu dikonsultasikan dengan pembudidaya atau dokter ikan. Penolakan berdasarkan ambang keyakinan juga **bukan detektor objek non-koi**: foto hewan atau objek lain yang kebetulan diprediksi yakin sebagai koi tetap bisa lolos. Pada paper, penolakan non-koi dan rekomendasi perawatan dicatat sebagai pengembangan selanjutnya.

## Cara menjalankan di Colab

1. Buka notebook lewat tombol **Open in Colab** pada tabel di atas.
2. Siapkan dataset (lihat bagian berikutnya), lalu simpan di Google Drive-mu. Lokasi bawaan notebook adalah `MyDrive/Jenis_Ikan_Koi/Dataset_gabungan.zip` (atau folder `Dataset_gabungan` di lokasi yang sama). Jika lokasinya berbeda, ubah `ZIP_PATH` atau `DATASET_DIR_DRIVE` di sel konfigurasi (sel kode pertama).
3. Aktifkan GPU lewat *Runtime → Change runtime type → T4 GPU* (opsional, CPU juga bisa karena datanya kecil).
4. Jalankan semua sel dari atas ke bawah (*Runtime → Run all*) dan izinkan akses Google Drive saat diminta.
5. Untuk bagian demo di notebook Final, unggah foto koi (atau foto lain untuk melihat penolakan) saat sel unggah berjalan.

## Dataset

Dataset gabungan dikumpulkan dari dua sumber di Kaggle:

- **koim:** [Koi Image Dataset](https://www.kaggle.com/datasets/rayhannnn/koi-image-dataset/data?select=dataset)
- **imkoi:** [Dataset Images Koi](https://www.kaggle.com/datasets/farizp/dataset-images-koi)

Lisensi dan ketentuan penggunaan mengikuti halaman Kaggle masing-masing sumber. [ISI: tulis jenis lisensi tiap sumber setelah memeriksa halamannya].

Struktur folder yang dibaca notebook:

```
Dataset_gabungan/
├── Asagi/
├── Kohaku/
├── Other/
├── Showa/
└── Tancho/
```

- **Komposisi:** 5 kelas seimbang, **170 gambar per kelas** (850 gambar total). Kelas **Other** berisi varietas koi selain keempat kelas target serta potongan latar kolam tanpa ikan.
- **Pembersihan:** pemeriksaan berkas rusak, deteksi duplikat otomatis (korelasi gambar), dan pemeriksaan kebocoran antar-pembagian data.
- **Pembagian:** 70% latih, 15% validasi, 15% uji per kelas, yaitu 590 / 130 / 130 gambar. Pembagian dilakukan sebelum augmentasi.
- **Tautan dataset gabungan:** [folder Dataset_gabungan (Google Drive)](https://drive.google.com/drive/folders/1QeAbtfw48-bpC80ZlXnZ07m9ZWya32nM?usp=sharing). Unduh isinya, lalu letakkan di `MyDrive/Jenis_Ikan_Koi/` agar sesuai dengan `ZIP_PATH` atau `DATASET_DIR_DRIVE` bawaan notebook (notebook bisa membaca zip maupun folder).
- **manifest.csv:** berkas di folder Drive yang sama, mencatat gambar yang dipakai beserta asal sumbernya (koim atau imkoi).
- **Menyusun ulang (opsional):** dataset gabungan berasal dari gambar pada kedua sumber di atas yang telah dipilih, dibersihkan, dan dikelompokkan ke lima folder kelas. Daftar gambar dan asalnya ada di `manifest.csv`.

Gambar dataset tidak disertakan di repositori ini karena ukurannya besar dan hak penggunaannya mengikuti sumber aslinya.

## Keterbatasan

- **Data kecil:** hanya 170 gambar per kelas dan 130 gambar uji (26 per kelas), sehingga hasil sensitif terhadap pembagian data dan satu gambar saja mengubah akurasi sekitar 0,8 poin.
- **Latar dan sudut foto:** banyak foto berlatar kolam biru, sehingga model berisiko memakai latar sebagai petunjuk (*shortcut learning*). Ketahanan terhadap foto yang sangat gelap atau sangat terang, atau dengan sudut pengambilan berbeda, belum diuji.
- **Kelas Other:** tidak mencakup hewan atau objek non-koi, jadi perilaku model pada foto di luar domain belum teruji. Kelas ini juga paling beragam sehingga paling sering menjadi tempat salah tebak.
- **Regularisasi:** Dropout, BatchNorm, dan EarlyStopping membuat pelatihan lebih stabil, tetapi pengaruhnya pada akurasi validasi tidak besar pada data sekecil ini.
- **Reproduksibilitas:** hasil antar-pelatihan dapat selisih beberapa poin walau seed sama, dan variasi ini belum diukur dengan beberapa kali pelatihan.
- **Prototipe:** saran perawatan belum divalidasi pakar, dan penolakan foto hanya berbasis ambang keyakinan.

## Tim, dosen, dan referensi

- **Kelompok 6:**
- Wiljarhan (F1G125078), La Ode Ihwal Rafael (F1G125037), dan Audryl Aulya G. (F1G125054).
- **Dosen pengampu:** Ilham Julian Efendi, S.T., M.T..
- **Mata kuliah:** Kecerdasan Buatan, Program Studi Ilmu Komputer, FMIPA, Universitas Halu Oleo.
- **Paper, materi slide presentasi, dan video presentasi:** dikumpulkan terpisah melalui platform pengumpulan tugas dosen (EduTask), sehingga tidak disertakan di repositori ini.
- **Referensi utama:**
  - Y. Zheng dkk., "KRS-Net: A classification approach based on deep learning for koi with high similarity," *Biology*, 2022.
  - N. Srivastava dkk., "Dropout: A simple way to prevent neural networks from overfitting," *JMLR*, 2014.
  - S. Ioffe dan C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," *ICML*, 2015.
  - D. P. Kingma dan J. Ba, "Adam: A method for stochastic optimization," *ICLR*, 2015.
  - M. Abadi dkk., "TensorFlow: A system for large-scale machine learning," *OSDI*, 2016.
  - Daftar pustaka lengkap ada pada paper.
