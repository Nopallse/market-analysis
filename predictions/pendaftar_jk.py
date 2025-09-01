"""
Prediksi Jumlah Pendaftar Berdasarkan Jenis Kelamin
"""
import pandas as pd
from .utils import encode_features, create_model_and_metrics, validate_data_completeness


def run_pendaftar_jk_analysis(df, analysis_type='pendaftar_jk', target_year=None):
    """Run Random Forest analysis untuk prediksi jumlah pendaftar per jenis kelamin"""
    try:
        # Validasi kolom wajib
        is_valid, error_msg = validate_data_completeness(df, analysis_type, target_year)
        if not is_valid:
            return {'success': False, 'error': error_msg}
        
        # Hitung jumlah pendaftar per jenis kelamin
        jk_counts = df.groupby('jenis_kelamin').size().reset_index(name='jumlah_pendaftar')
        if len(jk_counts) < 2:
            return {
                'success': False,
                'error': f'Data tidak cukup untuk analisis. Minimal 2 jenis kelamin, tersedia: {len(jk_counts)}'
            }
        
        # Buat fitur untuk setiap JK
        jk_features = []
        for _, row in jk_counts.iterrows():
            jk = row['jenis_kelamin']
            subset_data = df[df['jenis_kelamin'] == jk]
            if len(subset_data) > 0:
                features_row = {
                    'jenis_kelamin': jk,
                    'asal_kec': subset_data['asal_kec'].mode().iloc[0] if not subset_data['asal_kec'].mode().empty else 'Tidak Diketahui',
                    'asal_kab': subset_data['asal_kab'].mode().iloc[0] if not subset_data['asal_kab'].mode().empty else 'Tidak Diketahui',
                    'asal_sekolah': subset_data['asal_sekolah'].mode().iloc[0] if not subset_data['asal_sekolah'].mode().empty else 'Tidak Diketahui',
                    'jurusan_1': subset_data['jurusan_1'].mode().iloc[0] if not subset_data['jurusan_1'].mode().empty else 'Tidak Diketahui',
                    'jurusan_2': subset_data['jurusan_2'].mode().iloc[0] if not subset_data['jurusan_2'].mode().empty else 'Tidak Diketahui',
                    'jurusan_3': subset_data['jurusan_3'].mode().iloc[0] if not subset_data['jurusan_3'].mode().empty else 'Tidak Diketahui'
                }
                jk_features.append(features_row)
        
        features_df = pd.DataFrame(jk_features)
        y = jk_counts['jumlah_pendaftar']
        
        # Encode fitur kategorikal
        X_encoded, encoders = encode_features(features_df)
        
        # Train model
        model, metric, r2 = create_model_and_metrics(X_encoded, y, 'regression')
        if model is None:
            return {'success': False, 'error': 'Gagal melatih model. Data tidak valid atau tidak cukup bervariasi.'}
        
        # Feature importance
        feature_names = ['JENIS KELAMIN', 'ASAL KEC.', 'ASAL KAB.', 'ASAL SEKOLAH', 'JURUSAN 1', 'JURUSAN 2', 'JURUSAN 3']
        feature_importance = dict(zip(feature_names, model.feature_importances_))
        
        # Prediksi jumlah pendaftar per JK
        predictions = model.predict(X_encoded)
        hasil_prediksi = jk_counts.copy()
        hasil_prediksi['prediksi_pendaftar'] = predictions.astype(int)
        
        # Chart (bar chart per JK)
        chart_data = {
            'type': 'bar',
            'data': {
                'x': hasil_prediksi['jenis_kelamin'].astype(str).tolist(),
                'y': hasil_prediksi['prediksi_pendaftar'].tolist(),
                'marker': {'color': '#5bb53c', 'opacity': 0.8}
            },
            'layout': {
                'title': 'Prediksi Jumlah Pendaftar Berdasarkan Jenis Kelamin',
                'xaxis': {'title': 'Jenis Kelamin'},
                'yaxis': {'title': 'Jumlah Pendaftar (Prediksi)'}
            }
        }
        
        return {
            'success': True,
            'chart_data': chart_data,
            'model_detail': {
                'problem_type': 'regression',
                'metric': float(metric),
                'feature_importance': feature_importance,
                'feature_names': feature_names,
                'target_summary': {
                    'Total Data': len(df),
                    'Jenis Kelamin Unik': len(jk_counts),
                    'R² Score': float(r2),
                    'RMSE': float(metric),
                    'Target Range': f"{int(y.min())} - {int(y.max())}"
                }
            },
            'hasil_prediksi': hasil_prediksi.to_dict(orient='records')  # <- hasil prediksi per JK
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}
