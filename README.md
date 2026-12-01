# Implementasi Steganografi Least Significant Bit (LSB) dan Operasi Morfologi untuk Penyisipan Tanda Air (Watermarking) Berbasis Citra Guna Melindungi Hak Cipta Digital

Aplikasi web lokal dan notebook eksperimen untuk menyisipkan tanda air tak terlihat (*invisible watermark*) ke dalam citra digital menggunakan **Steganografi Least Significant Bit (LSB)** dan **Operasi Morfologi Biner**, dilengkapi verifikasi keaslian **SHA-256** serta visualisasi **Peta Lokasi Manipulasi (*Tamper Localization*)**.

---

## Fungsi Utama Program

1. **Perlindungan Hak Cipta Tak Terlihat (*Invisible Watermarking*):**  
   Menyisipkan logo atau teks hak cipta ke bit terendah (LSB) piksel gambar secara acak menggunakan *Secret Key* sehingga perubahan tidak kasat mata (PSNR > 50 dB pada 1 bit LSB, SSIM mendekati `1.0`).
2. **Pembuktian Kepemilikan (*Blind Extraction*):**  
   Mengekstrak kembali logo/teks watermark cukup dengan citra ber-watermark dan *Secret Key* yang sama—tanpa memerlukan citra host asli.
3. **Deteksi & Lokalisasi Manipulasi (*Tamper Detection*):**  
   Membuktikan apakah gambar telah diedit, dicoret, atau dikompres melalui pencocokan hash **SHA-256**, pengukuran kerusakan bit (**BER / NC**), dan **Peta Lokasi Manipulasi** yang menyorot piksel rusak berwarna merah.

---

## Alur Metode

1. **Binerisasi Otsu:** Mengubah gambar logo atau teks watermark menjadi citra biner (`96 × 96` bit).
2. **Operasi Morfologi:**
   - *Pra-pemrosesan* (`Closing`, `Opening`, `Dilasi`, `Erosi`, atau `Gradient`) untuk merapikan atau memperkuat struktur logo sebelum disisipkan.
   - *Pasca-pemrosesan* (`Opening + Closing`) untuk membersihkan bintik noise ringan pada hasil ekstraksi.
3. **Penyisipan LSB Multi-Kanal (`1–4` bit LSB):** Bit watermark dibagi merata ke kanal R, G, dan B tanpa tumpang tindih pada posisi acak yang ditentukan oleh *Secret Key*.
4. **Verifikasi & Uji Ketahanan:** Evaluasi kualitas citra (**PSNR**, **SSIM**, **MSE**), akurasi ekstraksi (**BER**, **NC**), cek sidik jari **SHA-256**, dan simulasi 12 skenario serangan (JPEG, Gaussian noise, Salt & Pepper, Blur, Resize, Crop, Rotasi).

---

## Struktur Proyek

```text
├── app.py                                 # Server web & antarmuka Watermarking Citra Digital
├── watermarking_lsb_morfologi_v3.ipynb    # Notebook eksperimen, visualisasi & grafik laporan
├── uji_hash_stego.py                      # Skrip CLI uji verifikasi hash SHA-256 (Avalanche Effect)
├── jalankan_web.bat                       # Pintasan menjalankan server web di Windows
├── image/                                 # Citra host & logo bawaan (zohShia.jpg, logo2.jpg)
├── output/                                # Hasil citra ber-watermark, metadata JSON, & grafik analisis
├── requirements.txt                       # Daftar pustaka Python yang dibutuhkan
└── README.md
```

---

## Cara Instalasi & Menjalankan

### 1. Clone Repositori
```bash
git clone https://github.com/hawari--95/Watermarking-LSB-Morfologi.git
cd Watermarking-LSB-Morfologi
```

### 2. Install Dependensi
Disarankan menggunakan Python 3.10+.
```bash
pip install -r requirements.txt
```
> Catatan: Untuk menjalankan `app.py` saja, pustaka minimal yang wajib terpasang adalah `numpy`, `opencv-python`, dan `pillow` (fungsi PSNR/SSIM sudah memiliki *fallback* bawaan jika `scikit-image` belum terpasang).

### 3. Jalankan Aplikasi Web
```bash
python app.py
```
Atau di Windows cukup klik ganda `jalankan_web.bat`, lalu buka browser ke:
```text
http://localhost:5000
```

### 4. Uji Verifikasi Hash CLI (Opsional)
Setelah melakukan penyisipan minimal sekali (menghasilkan `output/stego.png` dan `output/watermark_metadata.json`), jalankan:
```bash
python uji_hash_stego.py
```

---

## Batasan Metode

- **Format Penyimpanan:** Karena LSB bekerja di domain spasial bit terendah, file ber-watermark harus disimpan/dibagikan dalam format *lossless* (**PNG** atau **BMP**). Kompresi *lossy* (seperti **JPEG** atau kompresi otomatis media sosial/aplikasi chat) merusak bit LSB.
- **Sifat *Fragile/Semi-Fragile*:** Perubahan piksel, *crop*, *rotate*, atau regenerasi penuh oleh AI akan merusak watermark LSB; hal ini dimanfaatkan untuk **mendeteksi manipulasi**, sedangkan untuk ketahanan terhadap kompresi berat/transformasi geometris diperlukan metode domain frekuensi (DCT/DWT).
