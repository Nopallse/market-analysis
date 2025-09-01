"""
Prediksi Mengundurkan Diri
"""
import pandas as pd
from .utils import encode_features, create_model_and_metrics, validate_data_completeness


def run_mengundurkan_diri_analysis(df, analysis_type='mengundurkan_diri', target_year=None):
    """Run Random Forest analysis untuk prediksi kemungkinan mengundurkan diri"""
    try:
        # Validate required columns first
        is_valid, error_msg = validate_data_completeness(df, analysis_type, target_year)
        if not is_valid:
            return {
                'success': False,
                'error': error_msg
            }
        
        df_copy = df.copy()
        
        # Fitur untuk prediksi mengundurkan diri (sesuai spesifikasi)
        features_cols = [
            'mengundurkan_diri',           # Status mengundurkan diri saat ini
            'alasan_mengundurkan_diri',    # Alasan mengundurkan diri
            'jurusan_1',                   # Jurusan pilihan pertama
            'jurusan_2',                   # Jurusan pilihan kedua  
            'jurusan_3',                   # Jurusan pilihan ketiga
            'pindah_dari_prodi',           # Status pindah prodi
            'daftar_ulang'                 # Status daftar ulang
        ]
        
        # Pastikan semua kolom fitur ada
        missing_cols = [col for col in features_cols if col not in df_copy.columns]
        if missing_cols:
            return {
                'success': False,
                'error': f'Kolom fitur yang diperlukan tidak ditemukan: {", ".join(missing_cols)}'
            }
        
        # Buat target: prediksi kemungkinan mengundurkan diri di masa depan
        # Target dibuat berdasarkan kombinasi fitur yang menunjukkan risiko tinggi
        df_copy['target_mengundurkan_diri'] = 0
        
        # Logika untuk menentukan target (contoh: mahasiswa dengan risiko tinggi)
        # 1. Sudah pernah mengundurkan diri
        df_copy.loc[df_copy['mengundurkan_diri'].astype(str).str.upper().str.contains('YA'), 'target_mengundurkan_diri'] = 1
        
        # 2. Sudah pernah pindah prodi (indikator ketidakpuasan)
        df_copy.loc[df_copy['pindah_dari_prodi'].astype(str).str.upper().str.contains('YA'), 'target_mengundurkan_diri'] = 1
        
        # 3. Tidak daftar ulang (indikator kemungkinan keluar)
        df_copy.loc[df_copy['daftar_ulang'].astype(str).str.upper().str.contains('TIDAK'), 'target_mengundurkan_diri'] = 1
        
        # 4. Alasan mengundurkan diri yang spesifik
        alasan_berisiko = ['EKONOMI', 'KELUARGA', 'KESEHATAN', 'PRIBADI', 'AKADEMIK']
        for alasan in alasan_berisiko:
            df_copy.loc[df_copy['alasan_mengundurkan_diri'].astype(str).str.upper().str.contains(alasan), 'target_mengundurkan_diri'] = 1
        
        # Target: kemungkinan mengundurkan diri
        target_var = df_copy['target_mengundurkan_diri']
        
        # Pastikan ada variasi target
        if target_var.nunique() < 2:
            return {
                'success': False, 
                'error': 'Variasi target mengundurkan diri kurang untuk pelatihan model. Perlu data yang lebih bervariasi.'
            }
        
        # Prepare features untuk training
        features_df = df_copy[features_cols].copy()
        
        # Handle missing values
        for col in features_df.columns:
            if features_df[col].dtype == 'object':
                features_df[col] = features_df[col].fillna('Tidak Diketahui')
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
        feature_names = ['MENGUNDURKAN DIRI', 'ALASAN MENGUNDURKAN DIRI', 'JURUSAN 1', 'JURUSAN 2', 'JURUSAN 3', 'PINDAH DARI PRODI', 'DAFTAR ULANG']
        feature_importance = dict(zip(feature_names, model.feature_importances_))
        
        # Prediksi untuk data baru
        predictions = model.predict(X_encoded)
        df_copy['prediksi_mengundurkan_diri'] = predictions
        
        # Chart distribusi target dan prediksi
        chart_data = {
            'type': 'bar',
            'data': [
                {
                    'x': ['Tidak Mengundurkan Diri', 'Mengundurkan Diri'],
                    'y': [len(target_var[target_var == 0]), len(target_var[target_var == 1])],
                    'name': 'Data Aktual',
                    'type': 'bar',
                    'marker': {'color': '#28a745', 'opacity': 0.8}
                },
                {
                    'x': ['Tidak Mengundurkan Diri', 'Mengundurkan Diri'],
                    'y': [len(predictions[predictions == 0]), len(predictions[predictions == 1])],
                    'name': 'Prediksi',
                    'type': 'bar',
                    'marker': {'color': '#ff7f0e', 'opacity': 0.8}
                }
            ],
            'layout': {
                'title': 'Prediksi Kemungkinan Mengundurkan Diri',
                'xaxis': {'title': 'Status'},
                'yaxis': {'title': 'Jumlah Mahasiswa'},
                'barmode': 'group'
            }
        }
        
        # Statistik model
        model_detail = {
            'problem_type': 'classification',
            'metric': float(metric),
            'accuracy': float(accuracy),
            'feature_importance': feature_importance,
            'feature_names': feature_names,
            'target_summary': {
                'Total Data': len(df_copy),
                'Tidak Mengundurkan Diri (Aktual)': int(len(target_var[target_var == 0])),
                'Mengundurkan Diri (Aktual)': int(len(target_var[target_var == 1])),
                'Accuracy': float(accuracy),
                'Target Distribution': target_var.value_counts().to_dict()
            },
            'prediksi_summary': {
                'Tidak Mengundurkan Diri (Prediksi)': int(len(predictions[predictions == 0])),
                'Mengundurkan Diri (Prediksi)': int(len(predictions[predictions == 1])),
                'Confidence': 'Model menggunakan kombinasi fitur untuk memprediksi risiko mengundurkan diri'
            }
        }
        
        # Return consistent result structure
        return {
            'success': True,
            'chart_data': chart_data,
            'model_detail': model_detail,
            'hasil_prediksi': df_copy[['nama', 'jurusan_1', 'mengundurkan_diri', 'prediksi_mengundurkan_diri']].to_dict(orient='records')
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }
