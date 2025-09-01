"""
Prediksi Pengaruh Rekomendasi terhadap Pendaftaran
"""
import pandas as pd
from .utils import encode_features, create_model_and_metrics, validate_data_completeness


def run_pengaruh_rekomendasi_analysis(df, analysis_type='pengaruh_rekomendasi', target_year=None):
    """Run Random Forest analysis untuk prediksi pengaruh rekomendasi terhadap pendaftaran"""
    try:
        # Validate required columns first
        is_valid, error_msg = validate_data_completeness(df, analysis_type, target_year)
        if not is_valid:
            return {
                'success': False,
                'error': error_msg
            }
        
        # Fitur untuk prediksi pengaruh rekomendasi (sesuai spesifikasi)
        features_cols = [
            'sumber_informasi',        # SUMBER_INFORMASI
            'nama_rekomendasi',        # NAMA_REKOMENDASI  
            'hubungan_rekomendasi'     # HUBUNGAN_REKOMENDASI
        ]
        
        # Pastikan semua kolom fitur ada
        missing_cols = [col for col in features_cols if col not in df.columns]
        if missing_cols:
            return {
                'success': False,
                'error': f'Kolom fitur yang diperlukan tidak ditemukan: {", ".join(missing_cols)}'
            }
        
        # Buat target: pengaruh rekomendasi terhadap pendaftaran
        # Target dibuat berdasarkan kombinasi fitur yang menunjukkan pengaruh tinggi
        df_copy = df.copy()
        df_copy['pengaruh_rekomendasi'] = 0
        
        # Logika untuk menentukan target (contoh: mahasiswa dengan pengaruh rekomendasi tinggi)
        # 1. Ada rekomendasi dari orang tertentu
        df_copy.loc[df_copy['nama_rekomendasi'].astype(str).str.upper().str.contains('ADA|YA|TERDAPAT'), 'pengaruh_rekomendasi'] = 1
        
        # 2. Hubungan rekomendasi yang dekat (keluarga, teman, guru)
        hubungan_dekat = ['KELUARGA', 'ORANGTUA', 'AYAH', 'IBU', 'KAKAK', 'ADIK', 'TEMAN', 'GURU', 'DOSEN']
        for hubungan in hubungan_dekat:
            df_copy.loc[df_copy['hubungan_rekomendasi'].astype(str).str.upper().str.contains(hubungan), 'pengaruh_rekomendasi'] = 1
        
        # 3. Sumber informasi yang menunjukkan pengaruh rekomendasi
        sumber_rekomendasi = ['REKOMENDASI', 'REFERENSI', 'SARAN', 'TIPS', 'INFO DARI TEMAN', 'INFO DARI KELUARGA']
        for sumber in sumber_rekomendasi:
            df_copy.loc[df_copy['sumber_informasi'].astype(str).str.upper().str.contains(sumber), 'pengaruh_rekomendasi'] = 1
        
        # 4. Kombinasi nama rekomendasi + hubungan yang menunjukkan pengaruh kuat
        df_copy.loc[
            (df_copy['nama_rekomendasi'].astype(str).str.upper().str.contains('ADA|YA')) &
            (df_copy['hubungan_rekomendasi'].astype(str).str.upper().str.contains('KELUARGA|GURU|DOSEN')),
            'pengaruh_rekomendasi'
        ] = 2  # Pengaruh sangat tinggi
        
        # Target: pengaruh rekomendasi terhadap pendaftaran
        target_var = df_copy['pengaruh_rekomendasi']
        
        # Pastikan ada variasi target
        if target_var.nunique() < 2:
            return {
                'success': False, 
                'error': 'Variasi target pengaruh rekomendasi kurang untuk pelatihan model. Perlu data yang lebih bervariasi.'
            }
        
        # Prepare features untuk training
        features_df = df_copy[features_cols].copy()
        
        # Handle missing values
        for col in features_df.columns:
            if features_df[col].dtype == 'object':
                features_df[col] = features_df[col].fillna('Tidak Ada')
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
        feature_names = ['SUMBER_INFORMASI', 'NAMA_REKOMENDASI', 'HUBUNGAN_REKOMENDASI']
        feature_importance = dict(zip(feature_names, model.feature_importances_))
        
        # Prediksi untuk data baru
        predictions = model.predict(X_encoded)
        df_copy['prediksi_pengaruh'] = predictions
        
        # Chart distribusi target dan prediksi
        chart_data = {
            'type': 'bar',
            'data': [
                {
                    'x': ['Tidak Ada Pengaruh', 'Ada Pengaruh', 'Pengaruh Sangat Tinggi'],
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
                    'x': ['Tidak Ada Pengaruh', 'Ada Pengaruh', 'Pengaruh Sangat Tinggi'],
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
                'title': 'Prediksi Pengaruh Rekomendasi terhadap Pendaftaran',
                'xaxis': {'title': 'Tingkat Pengaruh'},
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
                'Tidak Ada Pengaruh': int(len(target_var[target_var == 0])),
                'Ada Pengaruh': int(len(target_var[target_var == 1])),
                'Pengaruh Sangat Tinggi': int(len(target_var[target_var == 2])),
                'Accuracy': float(accuracy),
                'Target Distribution': target_var.value_counts().to_dict()
            },
            'prediksi_summary': {
                'Tidak Ada Pengaruh (Prediksi)': int(len(predictions[predictions == 0])),
                'Ada Pengaruh (Prediksi)': int(len(predictions[predictions == 1])),
                'Pengaruh Sangat Tinggi (Prediksi)': int(len(predictions[predictions == 2])),
                'Confidence': 'Model menggunakan fitur rekomendasi untuk memprediksi tingkat pengaruh terhadap pendaftaran'
            }
        }
        
        # Return consistent result structure
        return {
            'success': True,
            'chart_data': chart_data,
            'model_detail': model_detail,
            'hasil_prediksi': df_copy[['nama', 'sumber_informasi', 'nama_rekomendasi', 'hubungan_rekomendasi', 'prediksi_pengaruh']].to_dict(orient='records')
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }
