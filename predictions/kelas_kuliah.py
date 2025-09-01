
import pandas as pd
from .utils import encode_features, create_model_and_metrics, validate_data_completeness


def run_kelas_kuliah_analysis(df, analysis_type='kelas_kuliah', target_year=None):
    """Run Random Forest analysis untuk prediksi keputusan mengikuti kelas kuliah"""
    try:
        # Validate required columns first
        is_valid, error_msg = validate_data_completeness(df, analysis_type, target_year)
        if not is_valid:
            return {
                'success': False,
                'error': error_msg
            }
        
        # Fitur untuk prediksi keputusan mengikuti kelas kuliah (sesuai spesifikasi)
        features_cols = [
            'kelas_kuliah',     # KELAS KULIAH
            'jalur_daftar',     # JALUR DAFTAR
            'jurusan_1',        # JURUSAN 1
            'jurusan_2',        # JURUSAN 2
            'jurusan_3'         # JURUSAN 3
        ]
        
        # Pastikan semua kolom fitur ada
        missing_cols = [col for col in features_cols if col not in df.columns]
        if missing_cols:
            return {
                'success': False,
                'error': f'Kolom fitur yang diperlukan tidak ditemukan: {", ".join(missing_cols)}'
            }
        
        # Buat target: keputusan mengikuti kelas kuliah
        # Target dibuat berdasarkan kombinasi fitur yang menunjukkan keputusan
        df_copy = df.copy()
        df_copy['target_keputusan_kelas'] = 0
        
        # Logika untuk menentukan target (contoh: mahasiswa dengan keputusan mengikuti kelas tertentu)
        # 1. Kelas kuliah yang dipilih
        kelas_terpilih = df_copy['kelas_kuliah'].astype(str).str.upper()
        df_copy.loc[kelas_terpilih.str.contains('REGULER|PAGI|SIANG|MALAM'), 'target_keputusan_kelas'] = 1
        
        # 2. Jalur pendaftaran yang menunjukkan komitmen
        jalur_komitmen = ['SNMPTN', 'SBMPTN', 'MANDIRI']
        for jalur in jalur_komitmen:
            df_copy.loc[df_copy['jalur_daftar'].astype(str).str.upper().str.contains(jalur), 'target_keputusan_kelas'] = 1
        
        # 3. Jurusan yang menunjukkan minat spesifik
        jurusan_spesifik = ['TEKNIK', 'INFORMATIKA', 'KEDOKTERAN', 'EKONOMI', 'HUKUM']
        for jurusan in jurusan_spesifik:
            df_copy.loc[
                (df_copy['jurusan_1'].astype(str).str.upper().str.contains(jurusan)) |
                (df_copy['jurusan_2'].astype(str).str.upper().str.contains(jurusan)) |
                (df_copy['jurusan_3'].astype(str).str.upper().str.contains(jurusan)),
                'target_keputusan_kelas'
            ] = 1
        
        # 4. Kombinasi kelas + jalur yang menunjukkan keputusan kuat
        df_copy.loc[
            (kelas_terpilih.str.contains('REGULER|PAGI')) &
            (df_copy['jalur_daftar'].astype(str).str.upper().str.contains('SNMPTN|SBMPTN')),
            'target_keputusan_kelas'
        ] = 2  # Keputusan sangat kuat
        
        # 5. Kelas khusus yang menunjukkan komitmen tinggi
        kelas_khusus = ['KELAS KHUSUS', 'KELAS INTERNASIONAL', 'KELAS BAHASA']
        for kelas in kelas_khusus:
            df_copy.loc[kelas_terpilih.str.contains(kelas), 'target_keputusan_kelas'] = 2
        
        # Target: keputusan mengikuti kelas kuliah
        target_var = df_copy['target_keputusan_kelas']
        
        # Pastikan ada variasi target
        if target_var.nunique() < 2:
            return {
                'success': False, 
                'error': 'Variasi target keputusan kelas kuliah kurang untuk pelatihan model. Perlu data yang lebih bervariasi.'
            }
        
        # Cek distribusi target untuk menghindari bias
        target_distribution = target_var.value_counts()
        min_class_count = target_distribution.min()
        max_class_count = target_distribution.max()
        
        if min_class_count < 5:  # Minimal 5 data per kelas
            return {
                'success': False,
                'error': f'Distribusi target tidak seimbang. Kelas terkecil hanya memiliki {min_class_count} data. Minimal diperlukan 5 data per kelas.'
            }
        
        # Prepare features untuk training
        features_df = df_copy[features_cols].copy()
        
        # Handle missing values dengan label yang konsisten
        for col in features_df.columns:
            if features_df[col].dtype == 'object':
                features_df[col] = features_df[col].fillna('TIDAK DIISI')
            else:
                features_df[col] = features_df[col].fillna(0)
        
        # Encode features
        X_encoded, encoders = encode_features(features_df)
        y = target_var
        
        # Train model classification
        model, metric, accuracy = create_model_and_metrics(X_encoded, y, 'classification')
        
        # Check if model training failed
        if model is None:
            return {
                'success': False,
                'error': 'Gagal melatih model. Data mengandung nilai yang tidak valid atau tidak cukup bervariasi.'
            }
        
        # Feature importance
        feature_names = ['KELAS KULIAH', 'JALUR DAFTAR', 'JURUSAN 1', 'JURUSAN 2', 'JURUSAN 3']
        feature_importance = dict(zip(feature_names, model.feature_importances_))
        
        # Prediksi untuk data baru
        predictions = model.predict(X_encoded)
        df_copy['prediksi_keputusan'] = predictions
        
        # Chart distribusi target dan prediksi
        chart_data = {
            'type': 'bar',
            'data': [
                {
                    'x': ['Tidak Ada Keputusan', 'Ada Keputusan', 'Keputusan Sangat Kuat'],
                    'y': [
                        len(target_var[target_var == 0]),
                        len(target_var[target_var == 1]),
                        len(target_var[target_var == 2])
                    ],
                    'name': 'Data Aktual',
                    'type': 'bar',
                    'marker': {'color': '#dc3545', 'opacity': 0.8}
                },
                {
                    'x': ['Tidak Ada Keputusan', 'Ada Keputusan', 'Keputusan Sangat Kuat'],
                    'y': [
                        len(predictions[predictions == 0]),
                        len(predictions[predictions == 1]),
                        len(predictions[predictions == 2])
                    ],
                    'name': 'Prediksi',
                    'type': 'bar',
                    'marker': {'color': '#ff7f0e', 'opacity': 0.8}
                }
            ],
            'layout': {
                'title': 'Prediksi Keputusan Mengikuti Kelas Kuliah',
                'xaxis': {'title': 'Tingkat Keputusan'},
                'yaxis': {'title': 'Jumlah Mahasiswa'},
                'barmode': 'group'
            }
        }
        
        # Statistik model dengan evaluasi tambahan
        model_detail = {
            'problem_type': 'classification',
            'metric': float(metric),
            'accuracy': float(accuracy),
            'feature_importance': feature_importance,
            'feature_names': feature_names,
            'target_summary': {
                'Total Data': len(df_copy),
                'Tidak Ada Keputusan': int(len(target_var[target_var == 0])),
                'Ada Keputusan': int(len(target_var[target_var == 1])),
                'Keputusan Sangat Kuat': int(len(target_var[target_var == 2])),
                'Accuracy': float(accuracy),
                'Target Distribution': target_var.value_counts().to_dict(),
                'Class Balance': {
                    'Min Class Count': int(min_class_count),
                    'Max Class Count': int(max_class_count),
                    'Balance Ratio': f"{min_class_count/max_class_count:.2f}"
                }
            },
            'prediksi_summary': {
                'Tidak Ada Keputusan (Prediksi)': int(len(predictions[predictions == 0])),
                'Ada Keputusan (Prediksi)': int(len(predictions[predictions == 1])),
                'Keputusan Sangat Kuat (Prediksi)': int(len(predictions[predictions == 2])),
                'Confidence': 'Model menggunakan fitur kelas kuliah, jalur, dan jurusan untuk memprediksi tingkat keputusan'
            },
            'catatan_metodologi': {
                'warning': '⚠️ Target dibentuk menggunakan aturan logika (rule-based), bukan label aktual',
                'keterbatasan': 'Model belajar mengulang aturan yang dibuat, bukan prediksi murni berbasis data historis',
                'rekomendasi': 'Untuk analisis akademik, sebaiknya dicatat bahwa target disintesis. Jika ada data nyata (misalnya daftar hadir kelas), lebih baik menggunakan data tersebut.'
            }
        }
        
        # Return consistent result structure dengan handling kolom yang aman
        # Cek kolom yang tersedia untuk output
        available_cols = ['kelas_kuliah', 'jalur_daftar', 'jurusan_1', 'prediksi_keputusan']
        output_cols = [col for col in available_cols if col in df_copy.columns]
        
        # Tambahkan kolom nama jika tersedia
        if 'nama' in df_copy.columns:
            output_cols.insert(0, 'nama')
        
        hasil_prediksi = df_copy[output_cols].to_dict(orient='records')
        
        return {
            'success': True,
            'chart_data': chart_data,
            'model_detail': model_detail,
            'hasil_prediksi': hasil_prediksi
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }
