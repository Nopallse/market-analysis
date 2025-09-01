"""
Prediksi Lulus dan Daftar Ulang
"""
import pandas as pd
from .utils import encode_features, create_model_and_metrics, validate_data_completeness


def run_lulus_daftar_ulang_analysis(df, analysis_type='lulus_daftar_ulang', target_year=None):
    """Run Random Forest analysis for lulus daftar ulang"""
    try:
        # Validate required columns first
        is_valid, error_msg = validate_data_completeness(df, analysis_type, target_year)
        if not is_valid:
            return {
                'success': False,
                'error': error_msg
            }
        
        # Derive lulus dan daftar_ulang dari status_lulus dan daftar_ulang
        df_copy = df.copy()
        
        # Buat indikator lulus dari status atau status_lulus
        if 'status' in df_copy.columns:
            df_copy['lulus'] = df_copy['status'].astype(str).str.upper().str.contains('LULUS').astype(int)
        elif 'status_lulus' in df_copy.columns:
            df_copy['lulus'] = df_copy['status_lulus'].astype(str).str.upper().str.contains('LULUS').astype(int)
        else:
            df_copy['lulus'] = 0
        
        # Gunakan kolom daftar_ulang yang sudah ada
        if 'daftar_ulang' in df_copy.columns:
            df_copy['daftar_ulang_binary'] = df_copy['daftar_ulang'].astype(str).str.upper().str.contains('YA').astype(int)
        else:
            df_copy['daftar_ulang_binary'] = 0
        
        # Buat target: kombinasi lulus dan daftar ulang
        df_copy['target_lulus_daftar'] = df_copy['lulus'].astype(str) + '_' + df_copy['daftar_ulang_binary'].astype(str)
        
        if df_copy['target_lulus_daftar'].nunique() < 2:
            return {
                'success': False,
                'error': 'Variasi target lulus-daftar ulang kurang untuk pelatihan model'
            }
        
        # Prepare features
        features_cols = ['lulus', 'daftar_ulang_binary', 'jurusan_1', 'jurusan_2', 'jurusan_3', 'kelas_kuliah', 'tahun_lulus_sekolah', 'jurusan_sekolah']
        features_df = df_copy[features_cols].copy()
        
        # Handle missing values
        for col in features_df.columns:
            if features_df[col].dtype == 'object':
                features_df[col] = features_df[col].fillna('Tidak Diketahui')
            else:
                features_df[col] = features_df[col].fillna(0)
        
        # Encode features
        X_encoded, encoders = encode_features(features_df)
        y = df_copy['target_lulus_daftar']
        
        # Train model
        model, metric, _ = create_model_and_metrics(X_encoded, y, 'classification')
        
        # Check if model training failed
        if model is None:
            return {
                'success': False,
                'error': 'Gagal melatih model. Data mengandung nilai yang tidak valid atau tidak cukup bervariasi.'
            }
        
        # Feature importance
        feature_names = ['LULUS', 'DAFTAR ULANG', 'JURUSAN 1', 'JURUSAN 2', 'JURUSAN 3', 'KELAS KULIAH', 'TAHUN LULUS SEKOLAH', 'JURUSAN SEKOLAH']
        feature_importance = dict(zip(feature_names, model.feature_importances_))
        
        # Chart: Lulus, Daftar ulang, Tidak lulus
        lulus_count = int(df_copy['lulus'].sum())
        daftar_ulang_count = int(df_copy['daftar_ulang_binary'].sum())
        tidak_lulus_count = int(len(df_copy) - lulus_count)
        
        chart_data = {
            'type': 'bar', 
            'data': {
                'x': ['Lulus', 'Daftar Ulang', 'Tidak Lulus'], 
                'y': [lulus_count, daftar_ulang_count, tidak_lulus_count], 
                'marker': {'color': ['#28a745', '#17a2b8', '#dc3545'], 'opacity': 0.8}
            }, 
            'layout': {
                'title': 'Status Lulus & Daftar Ulang', 
                'xaxis': {'title': 'Status'}, 
                'yaxis': {'title': 'Jumlah'}
            }
        }
        
        model_detail = {
            'problem_type': 'classification',
            'metric': float(metric),
            'feature_importance': feature_importance,
            'feature_names': feature_names,
            'target_summary': {
                'Total Data': len(df_copy),
                'Lulus': lulus_count,
                'Daftar Ulang': daftar_ulang_count,
                'Accuracy': float(metric)
            }
        }
        
        # Return consistent result structure
        return {
            'success': True,
            'chart_data': chart_data,
            'model_detail': model_detail
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }
