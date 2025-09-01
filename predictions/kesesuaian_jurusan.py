"""
Prediksi Kesesuaian Pilihan Jurusan dengan Latar Belakang Sekolah
"""
import pandas as pd
from .utils import encode_features, create_model_and_metrics, validate_data_completeness


def run_kesesuaian_jurusan_analysis(df, analysis_type='kesesuaian_jurusan', target_year=None):
    """Run Random Forest analysis for kesesuaian jurusan"""
    try:
        # Validate required columns first
        is_valid, error_msg = validate_data_completeness(df, analysis_type, target_year)
        if not is_valid:
            return {
                'success': False,
                'error': error_msg
            }
        
        # Buat target: kesesuaian jurusan_1 dengan jurusan_sekolah
        jurusan_1_clean = df['jurusan_1'].astype(str).str.lower().str.strip()
        jurusan_sekolah_clean = df['jurusan_sekolah'].astype(str).str.lower().str.strip()
        suitability = (jurusan_1_clean == jurusan_sekolah_clean).astype(int)
        
        if suitability.nunique() < 2:
            # Create artificial variation based on subject similarity
            # Assume STEM subjects are suitable with IPA, and non-STEM with IPS
            stem_subjects = ['matematika', 'fisika', 'kimia', 'biologi', 'teknik', 'informatika', 'komputer']
            
            def get_suitability_score(jurusan_kuliah, jurusan_sekolah):
                j_kuliah = str(jurusan_kuliah).lower()
                j_sekolah = str(jurusan_sekolah).lower()
                
                # Direct match
                if j_kuliah == j_sekolah:
                    return 1
                
                # STEM compatibility
                is_kuliah_stem = any(stem in j_kuliah for stem in stem_subjects)
                is_sekolah_ipa = 'ipa' in j_sekolah or 'mipa' in j_sekolah
                
                if is_kuliah_stem and is_sekolah_ipa:
                    return 1
                
                # Non-STEM compatibility  
                if not is_kuliah_stem and ('ips' in j_sekolah or 'sosial' in j_sekolah):
                    return 1
                
                return 0
            
            suitability = df.apply(lambda row: get_suitability_score(row['jurusan_1'], row['jurusan_sekolah']), axis=1)
            
            if suitability.nunique() < 2:
                return {
                    'success': False, 
                    'error': 'Variasi target kesesuaian kurang untuk pelatihan model'
                }
        
        # Prepare features
        features_cols = ['jurusan_1', 'jurusan_2', 'jurusan_3', 'jurusan_sekolah', 'tahun_lulus_sekolah', 'asal_sekolah']
        features_df = df[features_cols].copy()
        
        # Handle missing values
        for col in features_df.columns:
            if features_df[col].dtype == 'object':
                features_df[col] = features_df[col].fillna('Tidak Diketahui')
            else:
                features_df[col] = features_df[col].fillna(0)
        
        # Encode features
        X_encoded, encoders = encode_features(features_df)
        y = suitability
        
        # Train model
        model, metric, _ = create_model_and_metrics(X_encoded, y, 'classification')
        
        # Check if model training failed
        if model is None:
            return {
                'success': False,
                'error': 'Gagal melatih model. Data mengandung nilai yang tidak valid atau tidak cukup bervariasi.'
            }
        
        # Feature importance
        feature_names = ['JURUSAN 1', 'JURUSAN 2', 'JURUSAN 3', 'JURUSAN SEKOLAH', 'TAHUN LULUS SEKOLAH', 'ASAL SEKOLAH']
        feature_importance = dict(zip(feature_names, model.feature_importances_))
        
        # Chart
        counts = suitability.value_counts()
        labels = ['Tidak Sesuai', 'Sesuai']
        y_vals = [int(counts.get(0, 0)), int(counts.get(1, 0))]
        chart_data = {
            'type': 'bar', 
            'data': {
                'x': labels, 
                'y': y_vals, 
                'marker': {'color': ['#dc3545', '#28a745'], 'opacity': 0.8}
            }, 
            'layout': {
                'title': 'Kesesuaian Pilihan Jurusan', 
                'xaxis': {'title': 'Kategori'}, 
                'yaxis': {'title': 'Jumlah'}
            }
        }
        
        model_detail = {
            'problem_type': 'classification',
            'metric': float(metric),
            'feature_importance': feature_importance,
            'feature_names': feature_names,
            'target_summary': {
                'Total Data': len(df),
                'Sesuai': int(counts.get(1, 0)),
                'Tidak Sesuai': int(counts.get(0, 0)),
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
