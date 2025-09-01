"""
Prediksi Calon Mahasiswa Berdasarkan Jalur Pendaftaran
"""
import pandas as pd
import numpy as np
from .utils import encode_features, create_model_and_metrics, validate_data_completeness


def run_jalur_pendaftaran_analysis(df, analysis_type='jalur_pendaftaran', target_year=None):
    """Run Random Forest analysis untuk prediksi jumlah calon mahasiswa berdasarkan jalur pendaftaran"""
    try:
        # Validasi kolom wajib
        is_valid, error_msg = validate_data_completeness(df, analysis_type, target_year)
        if not is_valid:
            return {'success': False, 'error': error_msg}
        
        # Pastikan kolom yang diperlukan ada
        required_cols = ['jalur_daftar', 'asal_sekolah', 'tahun_lulus_sekolah', 'jurusan_1', 'jurusan_2', 'jurusan_3']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            return {'success': False, 'error': f'Kolom yang diperlukan tidak ditemukan: {", ".join(missing_cols)}'}
        
        # Hitung jumlah calon mahasiswa per jalur pendaftaran (ini adalah target yang akan diprediksi)
        jalur_counts = df.groupby('jalur_daftar').size().reset_index(name='jumlah_calon_mahasiswa')
        if len(jalur_counts) < 2:
            return {
                'success': False,
                'error': f'Data tidak cukup untuk analisis. Minimal 2 jalur pendaftaran, tersedia: {len(jalur_counts)}'
            }
        
        # Buat fitur agregat untuk setiap jalur pendaftaran
        jalur_features = []
        for _, row in jalur_counts.iterrows():
            jalur = row['jalur_daftar']
            subset_data = df[df['jalur_daftar'] == jalur]
            
            if len(subset_data) > 0:
                # Hitung fitur agregat yang representatif untuk setiap jalur
                features_row = {
                    'jalur_daftar': jalur,
                    'asal_sekolah_count': subset_data['asal_sekolah'].nunique(),
                    'asal_sekolah_mode': subset_data['asal_sekolah'].mode().iloc[0] if not subset_data['asal_sekolah'].mode().empty else 'Tidak Diketahui',
                    'tahun_lulus_sekolah_mean': subset_data['tahun_lulus_sekolah'].mean(),
                    'tahun_lulus_sekolah_std': subset_data['tahun_lulus_sekolah'].std(),
                    'jurusan_1_count': subset_data['jurusan_1'].nunique(),
                    'jurusan_1_mode': subset_data['jurusan_1'].mode().iloc[0] if not subset_data['jurusan_1'].mode().empty else 'Tidak Diketahui',
                    'jurusan_2_count': subset_data['jurusan_2'].nunique(),
                    'jurusan_2_mode': subset_data['jurusan_2'].mode().iloc[0] if not subset_data['jurusan_2'].mode().empty else 'Tidak Diketahui',
                    'jurusan_3_count': subset_data['jurusan_3'].nunique(),
                    'jurusan_3_mode': subset_data['jurusan_3'].mode().iloc[0] if not subset_data['jurusan_3'].mode().empty else 'Tidak Diketahui',
                    'total_records': len(subset_data)
                }
                jalur_features.append(features_row)
        
        features_df = pd.DataFrame(jalur_features)
        
        # Pisahkan fitur numerik dan kategorikal
        numeric_features = ['asal_sekolah_count', 'tahun_lulus_sekolah_mean', 'tahun_lulus_sekolah_std', 
                          'jurusan_1_count', 'jurusan_2_count', 'jurusan_3_count', 'total_records']
        categorical_features = ['jalur_daftar', 'asal_sekolah_mode', 'jurusan_1_mode', 'jurusan_2_mode', 'jurusan_3_mode']
        
        # Buat fitur untuk training
        X_numeric = features_df[numeric_features].copy()
        X_categorical = features_df[categorical_features].copy()
        
        # Encode fitur kategorikal
        X_categorical_encoded, encoders = encode_features(X_categorical)
        
        # Gabungkan fitur numerik dan kategorikal yang sudah di-encode
        X_combined = pd.concat([X_numeric.reset_index(drop=True), X_categorical_encoded.reset_index(drop=True)], axis=1)
        
        # Target: jumlah calon mahasiswa per jalur
        y = jalur_counts['jumlah_calon_mahasiswa']
        
        # Train model regression
        model, metric, r2 = create_model_and_metrics(X_combined, y, 'regression')
        if model is None:
            return {'success': False, 'error': 'Gagal melatih model. Data tidak valid atau tidak cukup bervariasi.'}
        
        # Feature importance
        all_feature_names = numeric_features + [f'ENCODED_{col}' for col in categorical_features]
        feature_importance = dict(zip(all_feature_names, model.feature_importances_))
        
        # Prediksi jumlah calon mahasiswa per jalur
        predictions = model.predict(X_combined)
        hasil_prediksi = jalur_counts.copy()
        hasil_prediksi['prediksi_calon_mahasiswa'] = predictions.astype(int)
        hasil_prediksi['selisih'] = (hasil_prediksi['prediksi_calon_mahasiswa'] - hasil_prediksi['jumlah_calon_mahasiswa']).abs()
        
        # Chart (bar chart per jalur)
        chart_data = {
            'type': 'bar',
            'data': [
                {
                    'x': hasil_prediksi['jalur_daftar'].astype(str).tolist(),
                    'y': hasil_prediksi['jumlah_calon_mahasiswa'].tolist(),
                    'name': 'Data Aktual',
                    'type': 'bar',
                    'marker': {'color': '#5bb53c', 'opacity': 0.8}
                },
                {
                    'x': hasil_prediksi['jalur_daftar'].astype(str).tolist(),
                    'y': hasil_prediksi['prediksi_calon_mahasiswa'].tolist(),
                    'name': 'Prediksi',
                    'type': 'bar',
                    'marker': {'color': '#ff7f0e', 'opacity': 0.8}
                }
            ],
            'layout': {
                'title': 'Prediksi Jumlah Calon Mahasiswa Berdasarkan Jalur Pendaftaran',
                'xaxis': {'title': 'Jalur Pendaftaran'},
                'yaxis': {'title': 'Jumlah Calon Mahasiswa'},
                'barmode': 'group'
            }
        }
        
        return {
            'success': True,
            'chart_data': chart_data,
            'model_detail': {
                'problem_type': 'regression',
                'metric': float(metric),
                'r2_score': float(r2),
                'feature_importance': feature_importance,
                'feature_names': all_feature_names,
                'target_summary': {
                    'Total Data': len(df),
                    'Jalur Pendaftaran Unik': len(jalur_counts),
                    'R² Score': float(r2),
                    'RMSE': float(metric),
                    'Target Range': f"{int(y.min())} - {int(y.max())}",
                    'Mean Absolute Error': float(hasil_prediksi['selisih'].mean())
                }
            },
            'hasil_prediksi': hasil_prediksi.to_dict(orient='records'),
            'fitur_analisis': {
                'fitur_numerik': numeric_features,
                'fitur_kategorikal': categorical_features,
                'deskripsi': 'Model menggunakan fitur agregat dari setiap jalur pendaftaran untuk memprediksi jumlah calon mahasiswa'
            }
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}
