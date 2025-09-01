"""
Main prediction runner that can call all individual prediction modules
"""
from .potensi_wilayah import run_potensi_wilayah_analysis
from .pendaftar_jk import run_pendaftar_jk_analysis
from .lulus_daftar_ulang import run_lulus_daftar_ulang_analysis
from .jalur_pendaftaran import run_jalur_pendaftaran_analysis
from .mengundurkan_diri import run_mengundurkan_diri_analysis
from .kesesuaian_jurusan import run_kesesuaian_jurusan_analysis
from .pengaruh_rekomendasi import run_pengaruh_rekomendasi_analysis
from .kelas_kuliah import run_kelas_kuliah_analysis
from .pindah_prodi import run_pindah_prodi_analysis


def run_random_forest_analysis(df, analysis_type, target_year=None):
    """
    Main function to run Random Forest analysis for specific type
    This replaces the original monolithic function in app.py
    """
    
    # Map analysis types to their respective functions
    analysis_functions = {
        'potensi_wilayah': run_potensi_wilayah_analysis,
        'pendaftar_jk': run_pendaftar_jk_analysis,
        'lulus_daftar_ulang': run_lulus_daftar_ulang_analysis,
        'jalur_pendaftaran': run_jalur_pendaftaran_analysis,
        'mengundurkan_diri': run_mengundurkan_diri_analysis,
        'kesesuaian_jurusan': run_kesesuaian_jurusan_analysis,
        'pengaruh_rekomendasi': run_pengaruh_rekomendasi_analysis,
        'kelas_kuliah': run_kelas_kuliah_analysis,
        'pindah_prodi': run_pindah_prodi_analysis
    }
    
    # Check if analysis type is supported
    if analysis_type not in analysis_functions:
        return {
            'success': False,
            'error': f'Jenis analisis "{analysis_type}" tidak dikenali. Jenis yang tersedia: {list(analysis_functions.keys())}'
        }
    
    # Call the appropriate function
    try:
        return analysis_functions[analysis_type](df, analysis_type, target_year)
    except Exception as e:
        return {
            'success': False,
            'error': f'Error dalam menjalankan analisis {analysis_type}: {str(e)}'
        }


def get_available_analysis_types():
    """Get list of available analysis types"""
    return [
        'potensi_wilayah',
        'pendaftar_jk', 
        'lulus_daftar_ulang',
        'jalur_pendaftaran',
        'mengundurkan_diri',
        'kesesuaian_jurusan',
        'pengaruh_rekomendasi',
        'kelas_kuliah',
        'pindah_prodi'
    ]


def get_analysis_description(analysis_type):
    """Get description for each analysis type"""
    descriptions = {
        'potensi_wilayah': 'Prediksi Potensi Pendaftaran Berdasarkan Wilayah',
        'pendaftar_jk': 'Prediksi Jumlah Pendaftar Berdasarkan Jenis Kelamin',
        'lulus_daftar_ulang': 'Prediksi Lulus dan Daftar Ulang',
        'jalur_pendaftaran': 'Prediksi Calon Mahasiswa Berdasarkan Jalur Pendaftaran',
        'mengundurkan_diri': 'Prediksi Mengundurkan Diri',
        'kesesuaian_jurusan': 'Prediksi Kesesuaian Pilihan Jurusan dengan Latar Belakang Sekolah',
        'pengaruh_rekomendasi': 'Prediksi Pengaruh Rekomendasi terhadap Pendaftaran',
        'kelas_kuliah': 'Prediksi Keputusan Mengikuti Kelas Kuliah Berdasarkan Jalur dan Data Pribadi',
        'pindah_prodi': 'Prediksi Kemungkinan Pindah dari Prodi'
    }
    
    return descriptions.get(analysis_type, 'Deskripsi tidak tersedia')
