# Predictions package for student analysis
from .potensi_wilayah import run_potensi_wilayah_analysis
from .pendaftar_jk import run_pendaftar_jk_analysis
from .lulus_daftar_ulang import run_lulus_daftar_ulang_analysis
from .jalur_pendaftaran import run_jalur_pendaftaran_analysis
from .mengundurkan_diri import run_mengundurkan_diri_analysis
from .kesesuaian_jurusan import run_kesesuaian_jurusan_analysis
from .pengaruh_rekomendasi import run_pengaruh_rekomendasi_analysis
from .kelas_kuliah import run_kelas_kuliah_analysis
from .pindah_prodi import run_pindah_prodi_analysis

__all__ = [
    'run_potensi_wilayah_analysis',
    'run_pendaftar_jk_analysis',
    'run_lulus_daftar_ulang_analysis',
    'run_jalur_pendaftaran_analysis',
    'run_mengundurkan_diri_analysis',
    'run_kesesuaian_jurusan_analysis',
    'run_pengaruh_rekomendasi_analysis',
    'run_kelas_kuliah_analysis',
    'run_pindah_prodi_analysis'
]
