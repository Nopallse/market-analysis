import pandas as pd
import sqlite3
from datetime import datetime
import os
import pymysql
from sqlalchemy import create_engine, text

class DataValidator:
    def __init__(self, db_path='instance/market_analysis.db', use_mysql=True, mysql_config=None):
        self.db_path = db_path
        self.use_mysql = use_mysql
        self.mysql_config = mysql_config or {
            'host': 'localhost',
            'port': 3306,
            'user': 'root',
            'password': '',
            'database': 'market_analysis_db'
        }
        
        # Kolom yang diharapkan sesuai dengan template contoh.xlsx
        self.required_columns = [
            'NO', 'NAMA', 'NO_PENDAFTARAN', 'TGL_DAFTAR', 'JENIS_KELAMIN', 
            'GELOMBANG', 'ASAL_KECAMATAN', 'ASAL_KABUPATEN', 'ASAL_PROVINSI', 
            'ASAL_SEKOLAH', 'TAHUN_LULUS_SEKOLAH', 'JURUSAN_SEKOLAH', 
            'JURUSAN_1', 'JURUSAN_2', 'JURUSAN_3', 'JALUR_DAFTAR', 
            'KELAS_KULIAH', 'NAMA_ORTU', 'KONTAK_ORTU', 'SUMBER_INFORMASI', 
            'NAMA_REKOMENDASI', 'KONTAK_REKOMENDASI', 'HUBUNGAN_REKOMENDASI', 
            'MENGUNDURKAN_DIRI', 'ALASAN_MENGUNDURKAN_DIRI', 'PINDAH_DARI_PRODI', 
            'UPLOAD_BERKAS', 'STATUS_LULUS', 'DAFTAR_ULANG'
        ]
        
        # Kolom yang wajib diisi (tidak boleh kosong)
        self.mandatory_columns = [
            'NAMA', 'NO_PENDAFTARAN', 'JURUSAN_1', 'ASAL_SEKOLAH'
        ]
    
    def get_connection(self):
        """Mendapatkan koneksi database"""
        if self.use_mysql:
            try:
                # Gunakan konfigurasi yang sama dengan aplikasi Flask
                connection_string = (
                    f"mysql+pymysql://{self.mysql_config.get('user', 'root')}:"
                    f"{self.mysql_config.get('password', '')}@"
                    f"{self.mysql_config.get('host', 'localhost')}:"
                    f"{self.mysql_config.get('port', 3306)}/"
                    f"{self.mysql_config.get('database', 'market_analysis_db')}"
                )
                engine = create_engine(connection_string)
                return engine
            except Exception as e:
                print(f"Warning: Gagal koneksi ke MySQL: {str(e)}")
                print("Falling back to SQLite...")
                return sqlite3.connect(self.db_path)
        else:
            return sqlite3.connect(self.db_path)
    
    def validate_headers(self, df):
        """
        Memvalidasi apakah header file Excel sesuai dengan template yang diharapkan
        """
        df_columns = [str(col).strip().upper() for col in df.columns]
        
        # Periksa apakah semua kolom yang diperlukan ada
        missing_columns = []
        for required_col in self.required_columns:
            if not any(required_col in col or col in required_col for col in df_columns):
                missing_columns.append(required_col)
        
        if missing_columns:
            return False, f"Kolom yang hilang atau tidak sesuai: {', '.join(missing_columns)}"
        
        return True, "Header file sesuai dengan template"
    
    def validate_single_year_per_file(self, df, target_year):
        """
        Memastikan file tidak berisi data yang bertentangan dengan tahun yang dipilih di dropdown
        """
        # Kolom tahun di Excel tidak digunakan lagi, hanya berdasarkan dropdown
        # Tidak ada validasi isi data - hanya validasi header kolom
        return True, f"File siap diupload dengan tahun {target_year} dari dropdown"
    
    def check_year_duplicate(self, df, target_year):
        """
        Memeriksa apakah ada data dengan tahun yang sudah ada di database
        """
        try:
            if self.use_mysql:
                engine = self.get_connection()
                with engine.connect() as conn:
                    result = conn.execute(text("SELECT COUNT(*) FROM student WHERE tahun = :year"), {"year": target_year})
                    count = result.scalar()
            else:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM student WHERE tahun = ?", (target_year,))
                count = cursor.fetchone()[0]
                conn.close()
            
            if count > 0:
                return False, f"Data untuk tahun {target_year} sudah ada di database ({count} record). Hapus data lama terlebih dahulu atau pilih file dengan tahun yang berbeda."
            
            return True, "Tidak ada duplikasi tahun"
            
        except Exception as e:
            return False, f"Error saat memeriksa duplikasi: {str(e)}"
    
    def validate_data_format(self, df):
        """
        Memvalidasi format data dalam file
        """
        # Tidak ada validasi isi data - hanya validasi header kolom
        # Data kosong diperbolehkan
        return True, "Format data valid (hanya validasi header kolom)"
    
    def validate_file(self, file_path, target_year):
        """
        Melakukan validasi lengkap terhadap file Excel
        """
        try:
            # Baca file Excel
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path)
            
            # Validasi 1: Header sesuai template
            header_valid, header_message = self.validate_headers(df)
            if not header_valid:
                return False, header_message
            
            # Validasi 2: Format data
            format_valid, format_message = self.validate_data_format(df)
            if not format_valid:
                return False, format_message
            
            # Validasi 3: Konsistensi tahun dengan dropdown
            year_valid, year_message = self.validate_single_year_per_file(df, target_year)
            if not year_valid:
                return False, year_message
            
            # Validasi 4: Cek duplikasi tahun di database
            duplicate_valid, duplicate_message = self.check_year_duplicate(df, target_year)
            if not duplicate_valid:
                return False, duplicate_message
            
            return True, "File valid dan siap diupload"
            
        except Exception as e:
            return False, f"Error saat membaca file: {str(e)}"
    
    def get_template_info(self):
        """
        Mengembalikan informasi template yang diharapkan
        """
        return {
            'required_columns': self.required_columns,
            'mandatory_columns': self.mandatory_columns,
            'description': 'Template harus memiliki kolom-kolom berikut:',
            'rules': [
                'Header file harus sama persis dengan template',
                'Tahun data diambil dari dropdown (kolom tahun di Excel diabaikan)',
                'Kolom TAHUN dan TAHUN_MASUK di Excel tidak digunakan',
                'Data untuk tahun yang sama tidak boleh duplikat',
                'Data kosong diperbolehkan di semua kolom',
                'Tidak ada validasi format isi data',
                'Hanya validasi struktur kolom/header'
            ]
        }
    
    def get_existing_years(self):
        """
        Mendapatkan daftar tahun yang sudah ada di database
        """
        try:
            if self.use_mysql:
                engine = self.get_connection()
                with engine.connect() as conn:
                    result = conn.execute(text("SELECT DISTINCT tahun FROM student WHERE tahun IS NOT NULL ORDER BY tahun"))
                    years = [row[0] for row in result.fetchall()]
            else:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute("SELECT DISTINCT tahun FROM student WHERE tahun IS NOT NULL ORDER BY tahun")
                years = [row[0] for row in cursor.fetchall()]
                conn.close()
            
            return years
            
        except Exception as e:
            print(f"Error saat mengambil tahun yang ada: {str(e)}")
            return []
