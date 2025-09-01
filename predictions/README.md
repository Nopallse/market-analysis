# Predictions Package

Package ini berisi 9 modul prediksi yang terpisah untuk analisis data mahasiswa menggunakan Random Forest.

## Struktur Package

```
predictions/
├── __init__.py              # Package initialization
├── utils.py                 # Common utilities and helper functions
├── main.py                  # Main prediction runner
├── potensi_wilayah.py       # Prediksi potensi pendaftaran berdasarkan wilayah
├── pendaftar_jk.py          # Prediksi jumlah pendaftar berdasarkan jenis kelamin
├── lulus_daftar_ulang.py    # Prediksi lulus dan daftar ulang
├── jalur_pendaftaran.py     # Prediksi calon mahasiswa berdasarkan jalur pendaftaran
├── mengundurkan_diri.py     # Prediksi mengundurkan diri
├── kesesuaian_jurusan.py    # Prediksi kesesuaian pilihan jurusan
├── pengaruh_rekomendasi.py  # Prediksi pengaruh rekomendasi
├── kelas_kuliah.py          # Prediksi keputusan mengikuti kelas kuliah
└── pindah_prodi.py          # Prediksi kemungkinan pindah prodi
```

## Jenis Analisis yang Tersedia

1. **potensi_wilayah** - Prediksi Potensi Pendaftaran Berdasarkan Wilayah
   - Fitur: ASAL KEC., ASAL KAB., ASAL PROV., TAHUN LULUS SEKOLAH, JALUR DAFTAR
   - Target: Jumlah pendaftaran berdasarkan wilayah
   - Tipe: Regression

2. **pendaftar_jk** - Prediksi Jumlah Pendaftar Berdasarkan Jenis Kelamin
   - Fitur: JENIS KELAMIN, ASAL KEC., ASAL KAB., ASAL SEKOLAH, JURUSAN 1, JURUSAN 2, JURUSAN 3
   - Target: Jumlah pendaftar berdasarkan jenis kelamin dan jurusan
   - Tipe: Regression

3. **lulus_daftar_ulang** - Prediksi Lulus dan Daftar Ulang
   - Fitur: LULUS, DAFTAR ULANG, JURUSAN 1, JURUSAN 2, JURUSAN 3, KELAS KULIAH, TAHUN LULUS SEKOLAH, JURUSAN SEKOLAH
   - Target: Prediksi jumlah yang lulus dan daftar ulang
   - Tipe: Classification

4. **jalur_pendaftaran** - Prediksi Calon Mahasiswa Berdasarkan Jalur Pendaftaran
   - Fitur: JALUR DAFTAR, ASAL SEKOLAH, TAHUN LULUS SEKOLAH, JURUSAN 1, JURUSAN 2, JURUSAN 3
   - Target: Prediksi calon mahasiswa berdasarkan jalur pendaftaran
   - Tipe: Classification

5. **mengundurkan_diri** - Prediksi Mengundurkan Diri
   - Fitur: MENGUNDURKAN DIRI, ALASAN MENGUNDURKAN DIRI, JURUSAN 1, JURUSAN 2, JURUSAN 3, PINDAH DARI PRODI, DAFTAR ULANG
   - Target: Prediksi kemungkinan mengundurkan diri
   - Tipe: Classification

6. **kesesuaian_jurusan** - Prediksi Kesesuaian Pilihan Jurusan dengan Latar Belakang Sekolah
   - Fitur: JURUSAN 1, JURUSAN 2, JURUSAN 3, JURUSAN SEKOLAH, TAHUN LULUS SEKOLAH, ASAL SEKOLAH
   - Target: Kesesuaian antara pilihan jurusan dan latar belakang pendidikan
   - Tipe: Classification

7. **pengaruh_rekomendasi** - Prediksi Pengaruh Rekomendasi terhadap Pendaftaran
   - Fitur: MENDAPATKAN INFORMASI DARI, NAMA REKOM, KONTAK REKOM, HUBUNGAN REKOM
   - Target: Pengaruh rekomendasi terhadap pendaftaran
   - Tipe: Classification

8. **kelas_kuliah** - Prediksi Keputusan Mengikuti Kelas Kuliah Berdasarkan Jalur dan Data Pribadi
   - Fitur: KELAS KULIAH, JALUR DAFTAR, JURUSAN 1, JURUSAN 2, JURUSAN 3
   - Target: Prediksi keputusan mengikuti kelas kuliah berdasarkan jalur dan data pribadi
   - Tipe: Classification

9. **pindah_prodi** - Prediksi Kemungkinan Pindah dari Prodi
   - Fitur: PINDAH DARI PRODI, JURUSAN 1, JURUSAN 2, JURUSAN 3, LULUS
   - Target: Prediksi kemungkinan pindah program studi
   - Tipe: Classification

## Cara Penggunaan

### Import dan Penggunaan

```python
from predictions.main import run_random_forest_analysis

# Jalankan analisis
result = run_random_forest_analysis(df, 'potensi_wilayah')

if result['success']:
    print("Analisis berhasil!")
    print(f"Chart data: {result['chart_data']}")
    print(f"Model detail: {result['model_detail']}")
else:
    print(f"Error: {result['error']}")
```

### Import Individual Modules

```python
from predictions.potensi_wilayah import run_potensi_wilayah_analysis
from predictions.pendaftar_jk import run_pendaftar_jk_analysis

# Jalankan analisis individual
result_wilayah = run_potensi_wilayah_analysis(df)
result_jk = run_pendaftar_jk_analysis(df)
```

### Dapatkan Jenis Analisis yang Tersedia

```python
from predictions.main import get_available_analysis_types, get_analysis_description

# Dapatkan semua jenis analisis
analysis_types = get_available_analysis_types()
print(f"Jenis analisis tersedia: {analysis_types}")

# Dapatkan deskripsi analisis
description = get_analysis_description('potensi_wilayah')
print(f"Deskripsi: {description}")
```

## Fitur Utama

- **Modular Design**: Setiap jenis prediksi terpisah dalam file sendiri
- **Common Utilities**: Fungsi helper yang dapat digunakan bersama
- **Consistent Interface**: Semua modul mengembalikan format hasil yang sama
- **Error Handling**: Penanganan error yang robust
- **Data Validation**: Validasi data sebelum analisis
- **Model Training**: Training model Random Forest dengan preprocessing data

## Format Hasil

Semua modul mengembalikan dictionary dengan format yang konsisten:

```python
{
    'success': True/False,
    'chart_data': {...},      # Data untuk visualisasi
    'model_detail': {...},    # Detail model dan metrics
    'error': '...'            # Pesan error jika gagal
}
```

## Dependencies

- pandas
- numpy
- scikit-learn (RandomForestRegressor, RandomForestClassifier)
- scikit-learn metrics (mean_squared_error, r2_score, accuracy_score)
- scikit-learn preprocessing (LabelEncoder)

## Migration dari app.py

Untuk menggunakan package ini sebagai pengganti fungsi `run_random_forest_analysis` di `app.py`:

1. Import package:
```python
from predictions.main import run_random_forest_analysis
```

2. Ganti pemanggilan fungsi yang lama dengan yang baru
3. Semua fungsi lain tetap sama

Package ini memberikan struktur yang lebih modular dan mudah dimaintain untuk 9 jenis prediksi yang berbeda.
