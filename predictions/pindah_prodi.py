"""
Prediksi Kemungkinan Pindah dari Prodi

⚠️ CATATAN PENTING:
- Target dibentuk menggunakan aturan logika (rule-based), bukan label aktual
- Model belajar mengulang aturan yang dibuat, bukan prediksi murni berbasis data historis
- Untuk analisis akademik/skripsi, sebaiknya dicatat bahwa target disintesis
- Jika ada data nyata (misalnya riwayat pindah prodi), lebih baik menggunakan data tersebut
"""
import pandas as pd
from .utils import encode_features, create_model_and_metrics, validate_data_completeness


def run_pindah_prodi_analysis(df, analysis_type='pindah_prodi', target_year=None):
    """Run Random Forest analysis untuk prediksi kemungkinan pindah prodi"""
    try:
        # Validate required columns first
        is_valid, error_msg = validate_data_completeness(df, analysis_type, target_year)
        if not is_valid:
            return {
                'success': False,
                'error': error_msg
            }
        
        # Fitur untuk prediksi kemungkinan pindah prodi (sesuai spesifikasi)
        features_cols = [
            'pindah_dari_prodi',  # PINDAH DARI PRODI
            'jurusan_1',          # JURUSAN 1
            'jurusan_2',          # JURUSAN 2
            'jurusan_3',          # JURUSAN 3
            'lulus'               # LULUS
        ]
        
        # Pastikan semua kolom fitur ada
        missing_cols = [col for col in features_cols if col not in df.columns]
        if missing_cols:
            return {
                'success': False,
                'error': f'Kolom fitur yang diperlukan tidak ditemukan: {", ".join(missing_cols)}'
            }
        
        df_copy = df.copy()
        
        # Buat indikator lulus dari status_lulus jika kolom lulus tidak ada
        if 'lulus' not in df_copy.columns and 'status_lulus' in df_copy.columns:
            df_copy['lulus'] = df_copy['status_lulus'].astype(str).str.upper().str.contains('LULUS').astype(int)
        elif 'lulus' not in df_copy.columns:
            df_copy['lulus'] = 0
        
        # Buat target: kemungkinan pindah prodi di masa depan
        # Target dibuat berdasarkan kombinasi fitur yang menunjukkan risiko tinggi
        df_copy['target_kemungkinan_pindah'] = 0
        
        # Logika untuk menentukan target (contoh: mahasiswa dengan kemungkinan pindah tinggi)
        # 1. Sudah pernah pindah prodi
        df_copy.loc[df_copy['pindah_dari_prodi'].astype(str).str.upper().str.contains('YA'), 'target_kemungkinan_pindah'] = 1
        
        # 2. Tidak lulus (indikator kesulitan akademik)
        df_copy.loc[df_copy['lulus'] == 0, 'target_kemungkinan_pindah'] = 1
        
        # 3. Jurusan yang menunjukkan ketidakcocokan
        jurusan_berisiko = ['TEKNIK', 'KEDOKTERAN', 'HUKUM', 'ARSITEKTUR']  # Jurusan yang sulit
        for jurusan in jurusan_berisiko:
            df_copy.loc[
                (df_copy['jurusan_1'].astype(str).str.upper().str.contains(jurusan)) |
                (df_copy['jurusan_2'].astype(str).str.upper().str.contains(jurusan)) |
                (df_copy['jurusan_3'].astype(str).str.upper().str.contains(jurusan)),
                'target_kemungkinan_pindah'
            ] = 1
        
        # 4. Kombinasi tidak lulus + jurusan sulit yang menunjukkan kemungkinan pindah tinggi
        df_copy.loc[
            (df_copy['lulus'] == 0) &
            (
                (df_copy['jurusan_1'].astype(str).str.upper().str.contains('TEKNIK|KEDOKTERAN|HUKUM')) |
                (df_copy['jurusan_2'].astype(str).str.upper().str.contains('TEKNIK|KEDOKTERAN|HUKUM')) |
                (df_copy['jurusan_3'].astype(str).str.upper().str.contains('TEKNIK|KEDOKTERAN|HUKUM'))
            ),
            'target_kemungkinan_pindah'
        ] = 2  # Kemungkinan pindah sangat tinggi
        
        # 5. Sudah pernah pindah + tidak lulus = kemungkinan pindah lagi sangat tinggi
        df_copy.loc[
            (df_copy['pindah_dari_prodi'].astype(str).str.upper().str.contains('YA')) &
            (df_copy['lulus'] == 0),
            'target_kemungkinan_pindah'
        ] = 2
        
        # Target: kemungkinan pindah prodi
        target_var = df_copy['target_kemungkinan_pindah']
        
        # Pastikan ada variasi target
        if target_var.nunique() < 2:
            return {
                'success': False, 
                'error': 'Variasi target kemungkinan pindah prodi kurang untuk pelatihan model. Perlu data yang lebih bervariasi.'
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
        feature_names = ['PINDAH DARI PRODI', 'JURUSAN 1', 'JURUSAN 2', 'JURUSAN 3', 'LULUS']
        feature_importance = dict(zip(feature_names, model.feature_importances_))
        
        # Prediksi untuk data baru
        predictions = model.predict(X_encoded)
        df_copy['prediksi_kemungkinan_pindah'] = predictions
        
        # Chart distribusi target dan prediksi
        chart_data = {
            'type': 'bar',
            'data': [
                {
                    'x': ['Tidak Ada Kemungkinan', 'Ada Kemungkinan', 'Kemungkinan Sangat Tinggi'],
                    'y': [
                        len(target_var[target_var == 0]),
                        len(target_var[target_var == 1]),
                        len(target_var[target_var == 2])
                    ],
                    'name': 'Data Aktual',
                    'type': 'bar',
                    'marker': {'color': '#28a745', 'opacity': 0.8}
                },
                {
                    'x': ['Tidak Ada Kemungkinan', 'Ada Kemungkinan', 'Kemungkinan Sangat Tinggi'],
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
                'title': 'Prediksi Kemungkinan Pindah dari Prodi',
                'xaxis': {'title': 'Tingkat Kemungkinan'},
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
                'Tidak Ada Kemungkinan': int(len(target_var[target_var == 0])),
                'Ada Kemungkinan': int(len(target_var[target_var == 1])),
                'Kemungkinan Sangat Tinggi': int(len(target_var[target_var == 2])),
                'Accuracy': float(accuracy),
                'Target Distribution': target_var.value_counts().to_dict(),
                'Class Balance': {
                    'Min Class Count': int(min_class_count),
                    'Max Class Count': int(max_class_count),
                    'Balance Ratio': f"{min_class_count/max_class_count:.2f}"
                }
            },
            'prediksi_summary': {
                'Tidak Ada Kemungkinan (Prediksi)': int(len(predictions[predictions == 0])),
                'Ada Kemungkinan (Prediksi)': int(len(predictions[predictions == 1])),
                'Kemungkinan Sangat Tinggi (Prediksi)': int(len(predictions[predictions == 2])),
                'Confidence': 'Model menggunakan fitur pindah prodi, jurusan, dan status lulus untuk memprediksi kemungkinan pindah'
            },
            'catatan_metodologi': {
                'warning': '⚠️ Target dibentuk menggunakan aturan logika (rule-based), bukan label aktual',
                'keterbatasan': 'Model belajar mengulang aturan yang dibuat, bukan prediksi murni berbasis data historis',
                'rekomendasi': 'Untuk analisis akademik, sebaiknya dicatat bahwa target disintesis. Jika ada data nyata (misalnya riwayat pindah prodi), lebih baik menggunakan data tersebut.'
            }
        }
        
        # Return consistent result structure dengan handling kolom yang aman
        # Cek kolom yang tersedia untuk output
        available_cols = ['pindah_dari_prodi', 'jurusan_1', 'lulus', 'prediksi_kemungkinan_pindah']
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
