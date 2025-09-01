"""
Prediksi Potensi Pendaftaran Berdasarkan Wilayah
"""
import pandas as pd
import numpy as np
from .utils import encode_features, create_model_and_metrics, validate_data_completeness
from app import geocode_place


def run_potensi_wilayah_analysis(df, analysis_type='potensi_wilayah', target_year=None):
    """Run Random Forest analysis for potensi wilayah"""
    try:
        # Validate required columns first
        is_valid, error_msg = validate_data_completeness(df, analysis_type, target_year)
        if not is_valid:
            return {
                'success': False,
                'error': error_msg
            }
        
        # Buat target: hitung jumlah pendaftar per wilayah
        wilayah_counts = df.groupby('asal_kab').size().reset_index(name='jumlah_pendaftar')
        
        if len(wilayah_counts) < 3:
            return {
                'success': False,
                'error': f'Data wilayah tidak cukup untuk analisis. Minimal diperlukan 3 wilayah, tersedia: {len(wilayah_counts)}'
            }
        
        # Buat fitur untuk setiap wilayah
        wilayah_features = []
        for _, row in wilayah_counts.iterrows():
            kabupaten = row['asal_kab']
            wilayah_data = df[df['asal_kab'] == kabupaten]
            
            if len(wilayah_data) > 0:
                # Ambil mode/rata-rata fitur untuk wilayah ini dengan handling yang lebih robust
                try:
                    asal_kec_mode = wilayah_data['asal_kec'].mode()
                    asal_kec = asal_kec_mode.iloc[0] if len(asal_kec_mode) > 0 and pd.notna(asal_kec_mode.iloc[0]) else 'Tidak Diketahui'
                    
                    asal_prov_mode = wilayah_data['asal_prov'].mode()
                    asal_prov = asal_prov_mode.iloc[0] if len(asal_prov_mode) > 0 and pd.notna(asal_prov_mode.iloc[0]) else 'Tidak Diketahui'
                    
                    jalur_daftar_mode = wilayah_data['jalur_daftar'].mode()
                    jalur_daftar = jalur_daftar_mode.iloc[0] if len(jalur_daftar_mode) > 0 and pd.notna(jalur_daftar_mode.iloc[0]) else 'Tidak Diketahui'
                    
                    # Handle tahun_lulus_sekolah dengan cleaning
                    tahun_values = wilayah_data['tahun_lulus_sekolah']
                    tahun_clean = pd.to_numeric(tahun_values, errors='coerce')
                    tahun_clean = tahun_clean[(tahun_clean >= 1950) & (tahun_clean <= 2030)]  # Filter realistic years
                    tahun_lulus = tahun_clean.mean() if len(tahun_clean) > 0 and tahun_clean.notna().any() else 2020
                    
                    # Ensure tahun_lulus is finite and within reasonable bounds
                    if not np.isfinite(tahun_lulus) or tahun_lulus < 1950 or tahun_lulus > 2030:
                        tahun_lulus = 2020
                except Exception:
                    asal_kec = 'Tidak Diketahui'
                    asal_prov = 'Tidak Diketahui'
                    jalur_daftar = 'Tidak Diketahui'
                    tahun_lulus = 2020
                
                features_row = {
                    'asal_kec': str(asal_kec),
                    'asal_kab': str(kabupaten),
                    'asal_prov': str(asal_prov),
                    'tahun_lulus_sekolah': float(tahun_lulus),
                    'jalur_daftar': str(jalur_daftar)
                }
                wilayah_features.append(features_row)
        
        features_df = pd.DataFrame(wilayah_features)
        target_series = wilayah_counts['jumlah_pendaftar']
        
        # Validate and clean features_df
        # Handle any remaining infinity or extremely large values
        for col in features_df.columns:
            if features_df[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                # Replace infinity with median
                features_df[col] = features_df[col].replace([np.inf, -np.inf], np.nan)
                if features_df[col].isna().all():
                    features_df[col] = 2020 if col == 'tahun_lulus_sekolah' else 0
                else:
                    features_df[col] = features_df[col].fillna(features_df[col].median())
                
                # Clip extreme values
                if col == 'tahun_lulus_sekolah':
                    features_df[col] = features_df[col].clip(1950, 2030)
        
        # Encode features
        X_encoded, encoders = encode_features(features_df)
        y = target_series
        
        # Final validation - ensure no infinity or extremely large values
        X_encoded = X_encoded.replace([np.inf, -np.inf], np.nan)
        X_encoded = X_encoded.fillna(X_encoded.median())
        
        # Clip extreme values in encoded features
        for col in X_encoded.columns:
            if X_encoded[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                q99 = X_encoded[col].quantile(0.99)
                q01 = X_encoded[col].quantile(0.01)
                X_encoded[col] = X_encoded[col].clip(q01, q99)
        
        # Train model
        model, metric, r2 = create_model_and_metrics(X_encoded, y, 'regression')
        
        # Check if model training failed
        if model is None:
            return {
                'success': False,
                'error': 'Gagal melatih model. Data mengandung nilai yang tidak valid atau tidak cukup bervariasi.'
            }
        
        # Feature importance
        feature_names = ['ASAL KEC.', 'ASAL KAB.', 'ASAL PROV.', 'TAHUN LULUS SEKOLAH', 'JALUR DAFTAR']
        feature_importance = dict(zip(feature_names, model.feature_importances_))
        
        # Predictions for chart
        predictions = model.predict(X_encoded)
        chart_items = [{'region': features_df.iloc[i]['asal_kab'], 'value': int(predictions[i])} 
                      for i in range(len(features_df))]
        chart_items.sort(key=lambda x: x['value'], reverse=True)
        top_predictions = chart_items[:10]
        
        markers = []
        for item in top_predictions:
            coord = geocode_place(item['region'])
            if coord and 'lat' in coord and 'lon' in coord:
                lat, lon = coord['lat'], coord['lon']
                markers.append({
                    'lat': lat,
                    'lon': lon,
                    'label': item['region'],
                    'value': int(item['value'])
                })

        if markers:
            # Kirim data untuk ditampilkan sebagai peta Leaflet di frontend
            chart_data = {
                'type': 'map',
                'data': {
                    'markers': markers,
                    # center Indonesia
                    'center': {'lat': -2.0, 'lon': 118.0},
                    'zoom': 4
                },
                'layout': {
                    'title': 'Peta Prediksi Potensi Pendaftaran Berdasarkan Wilayah'
                }
            }
        else:
            # Fallback ke bar chart jika tidak ada koordinat yang cocok
            chart_data = {
                'type': 'bar',
                'data': {
                    'x': [item['region'] for item in top_predictions],
                    'y': [item['value'] for item in top_predictions],
                    'marker': {'color': '#5bb53c', 'opacity': 0.8}
                },
                'layout': {
                    'title': 'Prediksi Potensi Pendaftaran Berdasarkan Wilayah',
                    'xaxis': {'title': 'Wilayah'},
                    'yaxis': {'title': 'Jumlah Pendaftar (Prediksi)'}
                }
            }
        
        model_detail = {
            'problem_type': 'regression',
            'metric': float(metric),
            'feature_importance': feature_importance,
            'feature_names': feature_names,
            'target_summary': {
                'Total Data': len(df),
                'Wilayah Unik': len(wilayah_counts),
                'R² Score': float(r2),
                'RMSE': float(metric),
                'Target Range': f"{int(y.min())} - {int(y.max())}"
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
