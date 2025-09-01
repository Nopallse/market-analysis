import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.utils import secure_filename
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
try:
    from imblearn.over_sampling import SMOTE
    _HAS_SMOTE = True
except Exception:
    _HAS_SMOTE = False
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import base64
import pymysql
from sqlalchemy import func
import requests

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'

# MySQL Configuration
try:
    # Try to load from config file
    from mysql_config import DATABASE_URL
    app.config['SQLALCHEMY_DATABASE_URI'] = DATABASE_URL
except ImportError:
    # Fallback to default configuration
    app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:password@localhost/market_analysis_db'

app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
# Reports (PDF) folder
app.config['REPORTS_FOLDER'] = os.path.join(app.config['UPLOAD_FOLDER'], 'reports')

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['REPORTS_FOLDER'], exist_ok=True)

db = SQLAlchemy(app)
@app.before_request
def require_login():
    allowed_endpoints = {'login', 'static'}
    endpoint = (request.endpoint or '')
    if endpoint.split('.')[-1] not in allowed_endpoints and not session.get('logged_in'):
        return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '')
        password = request.form.get('password', '')
        if username == 'admin' and password == 'admin123':
            session['logged_in'] = True
            session['username'] = username
            return redirect(url_for('dashboard'))
        flash('Username atau password salah', 'error')
    return render_template('login.html')

_GEOCODE_CACHE_PATH = os.path.join('instance', 'geocode_cache.json')
_GEOCODE_CACHE = {}

def _load_geocode_cache():
    global _GEOCODE_CACHE
    try:
        if os.path.exists(_GEOCODE_CACHE_PATH):
            with open(_GEOCODE_CACHE_PATH, 'r', encoding='utf-8') as f:
                _GEOCODE_CACHE = json.load(f)
    except Exception:
        _GEOCODE_CACHE = {}

def _save_geocode_cache():
    try:
        os.makedirs(os.path.dirname(_GEOCODE_CACHE_PATH), exist_ok=True)
        with open(_GEOCODE_CACHE_PATH, 'w', encoding='utf-8') as f:
            json.dump(_GEOCODE_CACHE, f, ensure_ascii=False)
    except Exception:
        pass

def geocode_place(place_name: str):
    key = str(place_name or '').strip().lower()
    if not key:
        return None
    if key in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[key]
    try:
        params = {
            'q': f'{place_name}, Indonesia',
            'format': 'json',
            'limit': 1
        }
        headers = {'User-Agent': 'MarketAnalysisApp/1.0 (contact@example.com)'}
        resp = requests.get('https://nominatim.openstreetmap.org/search', params=params, headers=headers, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and data:
                lat = float(data[0].get('lat'))
                lon = float(data[0].get('lon'))
                _GEOCODE_CACHE[key] = {'lat': lat, 'lon': lon}
                _save_geocode_cache()
                return _GEOCODE_CACHE[key]
    except Exception:
        pass
    _GEOCODE_CACHE[key] = None
    _save_geocode_cache()
    return None

# Database Models
class Student(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    no = db.Column('NO', db.String(50))
    nama = db.Column('NAMA', db.String(200))
    no_pendaftaran = db.Column('NO_PENDAFTARAN', db.String(100))
    tgl_daftar = db.Column('TGL_DAFTAR', db.String(50))
    jenis_kelamin = db.Column('JENIS_KELAMIN', db.String(20))
    gel = db.Column('GELOMBANG', db.String(50))
    jurusan_1 = db.Column('JURUSAN_1', db.String(100))
    jurusan_2 = db.Column('JURUSAN_2', db.String(100))
    jurusan_3 = db.Column('JURUSAN_3', db.String(100))
    asal_kec = db.Column('ASAL_KECAMATAN', db.String(100))
    asal_kab = db.Column('ASAL_KABUPATEN', db.String(100))
    asal_prov = db.Column('ASAL_PROVINSI', db.String(100))
    asal_sekolah = db.Column('ASAL_SEKOLAH', db.String(200))
    tahun_lulus_sekolah = db.Column('TAHUN_LULUS_SEKOLAH', db.String(10))
    jurusan_sekolah = db.Column('JURUSAN_SEKOLAH', db.String(100))
    jalur_daftar = db.Column('JALUR_DAFTAR', db.String(100))
    kelas_kuliah = db.Column('KELAS_KULIAH', db.String(100))
    nama_ortu = db.Column('NAMA_ORTU', db.String(200))
    kontak_ortu = db.Column('KONTAK_ORTU', db.String(100))
    info_dari = db.Column('SUMBER_INFORMASI', db.String(200))
    direkomendasikan_oleh = db.Column('NAMA_REKOMENDASI', db.String(200))
    kontak = db.Column('KONTAK_REKOMENDASI', db.String(100))
    hubungan = db.Column('HUBUNGAN_REKOMENDASI', db.String(100))
    mengundurkan_diri = db.Column('MENGUNDURKAN_DIRI', db.String(10))
    alasan_mengundurkan_diri = db.Column('ALASAN_MENGUNDURKAN_DIRI', db.String(500))
    pindah_dari_prodi = db.Column('PINDAH_DARI_PRODI', db.String(10))
    upload_berkas = db.Column('UPLOAD_BERKAS', db.String(10))
    status = db.Column('STATUS_LULUS', db.String(50))
    daftar_ulang = db.Column('DAFTAR_ULANG', db.String(20))
    tahun = db.Column('TAHUN', db.Integer)
    created_at = db.Column('CREATED_AT', db.DateTime, default=datetime.utcnow)

class AnalysisHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    nama_analisis = db.Column(db.String(200))  # Nama batch analisis
    tahun_analisis = db.Column(db.Integer)
    total_analisis = db.Column(db.Integer)  # Jumlah analisis yang dijalankan
    berhasil = db.Column(db.Integer)  # Jumlah yang berhasil
    gagal = db.Column(db.Integer)  # Jumlah yang gagal
    status = db.Column(db.String(50))  # SUCCESS, PARTIAL, ERROR
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class DetailAnalysisHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    analysis_history_id = db.Column(db.Integer, db.ForeignKey('analysis_history.id'))
    jenis_analisis = db.Column(db.String(100))  # potensi_wilayah, pendaftar_jk, dll
    nama_prediksi = db.Column(db.String(200))  # Nama lengkap prediksi
    hasil_analisis = db.Column(db.Text)  # JSON string
    status = db.Column(db.String(50))  # SUCCESS, DATA_INCOMPLETE, ERROR
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationship
    analysis_history = db.relationship('AnalysisHistory', backref='details')

class UploadedFile(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255))
    original_filename = db.Column(db.String(255))
    year = db.Column(db.Integer)
    records_count = db.Column(db.Integer)
    file_size = db.Column(db.Integer)  # in bytes
    upload_date = db.Column(db.DateTime, default=datetime.utcnow)
    status = db.Column(db.String(50), default='SUCCESS')  # SUCCESS, ERROR
    error_message = db.Column(db.Text)

class ReportFile(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)  # stored name on disk
    original_filename = db.Column(db.String(255), nullable=False)  # original user uploaded name
    file_size = db.Column(db.Integer, nullable=False)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)

# Utility functions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'xlsx', 'xls', 'csv'}

def allowed_pdf(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'pdf'}

def _normalize_text(value: str) -> str:
    """Normalize header text: lowercase, strip, replace non-alnum with underscore, collapse repeats."""
    if value is None:
        return ''
    import re
    text = str(value).strip().lower()
    # replace accents-like and spaces/punctuations with underscore
    text = re.sub(r"[^0-9a-z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip('_')
    return text

def map_columns_to_internal(df: pd.DataFrame) -> pd.DataFrame:
    """Map various incoming column names (contoh.xlsx) to internal field names used by Student model.
    The function is tolerant to spacing, underscores, and casing differences.
    """
    # Internal canonical names → list of possible aliases observed/expected
    alias_map = {
        'no': ['no', 'id', 'id_mahasiswa', 'no_pendaftar', 'no__', 'nomor', 'NO'],
        'nama': ['nama', 'nama_lengkap', 'namalengkap', 'NAMA'],
        'no_pendaftaran': ['no_pendaftaran', 'no_pendaftar', 'nopendaftaran', 'NO_PENDAFTARAN'],
        'tgl_daftar': ['tgl_daftar', 'tanggal_daftar', 'tanggal_pendaftaran', 'tglpendaftaran', 'tgl_pendaftaran', 'TGL_DAFTAR'],
        'jenis_kelamin': ['jenis_kelamin', 'jk', 'gender', 'JENIS_KELAMIN'],
        'gel': ['gel', 'gelombang', 'GELOMBANG'],
        'asal_kec': ['asal_kec', 'kecamatan', 'asal_kecamatan', 'ASAL_KECAMATAN'],
        'asal_kab': ['asal_kab', 'kota', 'kabupaten', 'kota_kab', 'kota_kabupaten', 'kab', 'ASAL_KABUPATEN'],
        'asal_prov': ['asal_prov', 'provinsi', 'ASAL_PROVINSI'],
        'asal_sekolah': ['asal_sekolah', 'nama_sekolah', 'sekolah', 'ASAL_SEKOLAH'],
        'tahun_lulus_sekolah': ['tahun_lulus_sekolah', 'tahun_lulus', 'tahun_masuk', 'thn_lulus', 'thn_masuk', 'TAHUN_LULUS_SEKOLAH'],
        'jurusan_sekolah': ['jurusan_sekolah', 'jurusan_sek', 'jurusansekolah', 'JURUSAN_SEKOLAH'],
        'jurusan_1': ['jurusan_1', 'jurusan1', 'pilihan_1', 'jurusan_i', 'JURUSAN_1'],
        'jurusan_2': ['jurusan_2', 'jurusan2', 'pilihan_2', 'jurusan_ii', 'JURUSAN_2'],
        'jurusan_3': ['jurusan_3', 'jurusan3', 'pilihan_3', 'jurusan_iii', 'JURUSAN_3'],
        'jalur_daftar': ['jalur_daftar', 'jalur', 'jalur_pendaftaran', 'JALUR_DAFTAR'],
        'kelas_kuliah': ['kelas_kuliah', 'kelas', 'kelas_perkuliahan', 'KELAS_KULIAH'],
        'nama_ortu': ['nama_ortu', 'nama_orangtua', 'ortu_nama', 'NAMA_ORTU'],
        'kontak_ortu': ['kontak_ortu', 'hp_ortu', 'telepon_ortu', 'no_hp_ortu', 'KONTAK_ORTU'],
        'info_dari': ['info_dari', 'sumber_informasi', 'dapat_info_dari', 'SUMBER_INFORMASI'],
        'direkomendasikan_oleh': ['direkomendasikan_oleh', 'nama_rekom', 'rekomendasi_nama', 'rekomender', 'NAMA_REKOMENDASI'],
        'kontak': ['kontak', 'kontak_rekom', 'nohp_rekom', 'telepon_rekom', 'KONTAK_REKOMENDASI'],
        'hubungan': ['hubungan', 'hubungan_rekom', 'relasi_rekom', 'HUBUNGAN_REKOMENDASI'],
        'mengundurkan_diri': ['mengundurkan_diri', 'mengundurkan', 'resign', 'drop_out', 'mengundurkandiri', 'MENGUNDURKAN_DIRI'],
        'alasan_mengundurkan_diri': ['alasan_mengundurkan_diri', 'alasan_mundur', 'alasan_resign', 'ALASAN_MENGUNDURKAN_DIRI'],
        'pindah_dari_prodi': ['pindah_dari_prodi', 'pindah_prodi', 'pindah', 'PINDAH_DARI_PRODI'],
        'upload_berkas': ['upload_berkas', 'upload_berkas?', 'unggah_berkas', 'berkas', 'UPLOAD_BERKAS'],
        'status': ['status', 'status_lulus', 'hasil', 'kelulusan', 'status_pendaftaran', 'STATUS_LULUS'],
        'daftar_ulang': ['daftar_ulang', 'DAFTAR_ULANG'],
        'tahun': ['tahun', 'TAHUN'],
    }

    # Build reverse lookup from normalized alias → internal name
    reverse = {}
    for internal, aliases in alias_map.items():
        for alias in aliases:
            reverse[_normalize_text(alias)] = internal

    # Create a new dict of columns
    new_columns = {}
    for col in df.columns:
        norm = _normalize_text(col)
        internal = reverse.get(norm)
        if internal:
            new_columns[col] = internal

    df = df.rename(columns=new_columns)

    # Ensure required internal columns exist even if missing in file
    for key in alias_map.keys():
        if key not in df.columns:
            df[key] = ''

    # Normalize types/values
    if 'jenis_kelamin' in df.columns:
        df['jenis_kelamin'] = df['jenis_kelamin'].astype(str).str.upper().str[:1].replace({'LAKI-LAKI': 'L', 'L': 'L', 'P': 'P'})

    # Derive boolean-like helper columns for analyses
    # lulus/daftar_ulang derived from status if not explicitly present
    if 'status' in df.columns:
        status_str = df['status'].astype(str).str.upper()
        df['lulus'] = status_str.str.contains('LULUS').astype(int)
        # Only derive daftar_ulang from status if it doesn't already exist or is empty
        if 'daftar_ulang' not in df.columns or df['daftar_ulang'].isna().all() or (df['daftar_ulang'].astype(str).str.strip() == '').all():
            df['daftar_ulang'] = status_str.str.contains('DAFTAR').astype(int)

    return df

def normalize_upload_berkas(value: str) -> str:
    """Normalize upload_berkas to short codes within DB limit ('YA'/'TIDAK')."""
    text = str(value or '').strip().upper()
    if not text:
        return 'YA'
    if 'TIDAK' in text:
        return 'TIDAK'
    if 'LENGKAP' in text or text in {'YA', 'Y', 'YES'}:
        return 'YA'
    return 'YA'

def normalize_daftar_ulang(value: str, status_hint: str = '') -> str:
    """Normalize daftar_ulang to 'YA'/'TIDAK' using explicit value or status hint."""
    val = str(value or '').strip().upper()
    if val in {'YA', 'Y', 'YES'}:
        return 'YA'
    if val in {'TIDAK', 'TDK', 'NO', 'N'}:
        return 'TIDAK'
    # Numeric-like
    if val in {'1', 'TRUE'}:
        return 'YA'
    if val in {'0', 'FALSE'}:
        return 'TIDAK'
    # Derive from status text if available
    hint = str(status_hint or '').strip().upper()
    if 'DAFTAR' in hint:
        return 'YA'
    return ''

def preprocess_data(df):
    """Preprocess data for analysis"""
    # Map flexible headers to internal schema first
    df = map_columns_to_internal(df)
    # Handle missing values
    df = df.fillna('')
    
    # Convert numeric columns
    numeric_columns = ['tahun_lulus_sekolah']
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return df

def check_data_completeness(df, required_columns, target_year=None):
    """Check if required columns have sufficient data and if 3 years of historical data exist for prediction"""
    missing_columns = []
    incomplete_columns = []
    
    # Check if target_year is provided for prediction validation
    if target_year is not None:
        # For predictions, we need data from 3 years before target_year
        required_years = [target_year - 3, target_year - 2, target_year - 1]
        available_years = df['tahun'].unique() if 'tahun' in df.columns else []
        
        missing_years = [year for year in required_years if year not in available_years]
        if missing_years:
            return missing_columns, incomplete_columns, f"Untuk prediksi tahun {target_year}, data dari tahun {missing_years} tidak tersedia. Diperlukan data dari 3 tahun sebelumnya: {required_years}"
    
    for col in required_columns:
        if col not in df.columns:
            missing_columns.append(col)
        else:
            # Treat NaN, None, and empty/whitespace strings as missing
            series = df[col]
            def _is_non_empty(v):
                if pd.isna(v):
                    return False
                s = str(v).strip()
                if s == '' or s.lower() in {'none', 'nan', 'null'}:
                    return False
                return True
            non_empty_count = series.apply(_is_non_empty).sum()
            if non_empty_count <= len(df) * 0.5:  # More than 50% missing/empty
                incomplete_columns.append(col)
    
    # If target_year validation passed, return success
    if target_year is not None:
        return missing_columns, incomplete_columns, None
    
    return missing_columns, incomplete_columns

def create_random_forest_model(X, y, problem_type='classification'):
    """Create and train Random Forest model"""
    if problem_type == 'classification':
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    
    # Handle missing values
    imputer = SimpleImputer(strategy='most_frequent')
    X_imputed = imputer.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42
    )
    
    # Train model
    # Handle class imbalance with SMOTE on training set for classification problems
    if problem_type == 'classification' and _HAS_SMOTE and len(np.unique(y_train)) > 1:
        try:
            smote = SMOTE(random_state=42)
            X_train, y_train = smote.fit_resample(X_train, y_train)
        except Exception:
            pass
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    if problem_type == 'classification':
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        return model, accuracy, report
    else:
        mse = mean_squared_error(y_test, y_pred)
        return model, mse, None

def check_three_year_data(target_year):
    """Check if data for 3 consecutive years before target year exists"""
    required_years = [target_year - 3, target_year - 2, target_year - 1]
    available_years = db.session.query(Student.tahun).distinct().all()
    available_years = [year[0] for year in available_years if year[0] is not None]
    
    missing_years = [year for year in required_years if year not in available_years]
    return len(missing_years) == 0, missing_years

def prepare_analysis_data(target_year, analysis_type):
    """Prepare data for specific analysis type"""
    # Get data for 3 years before target year
    required_years = [target_year - 3, target_year - 2, target_year - 1]
    
    # Query data
    students = Student.query.filter(Student.tahun.in_(required_years)).all()
    
    if not students:
        return None, "Tidak ada data untuk analisis"
    

    
    # Convert to DataFrame
    data = []
    for student in students:
        data.append({
            'no': student.no,
            'nama': student.nama,
            'no_pendaftaran': student.no_pendaftaran,
            'tgl_daftar': student.tgl_daftar,
            'jenis_kelamin': student.jenis_kelamin,
            'gel': student.gel,
            'asal_kec': student.asal_kec,
            'asal_kab': student.asal_kab,
            'asal_prov': student.asal_prov,
            'asal_sekolah': student.asal_sekolah,
            'tahun_lulus_sekolah': student.tahun_lulus_sekolah,
            'jurusan_sekolah': student.jurusan_sekolah,
            'jurusan_1': student.jurusan_1,
            'jurusan_2': student.jurusan_2,
            'jurusan_3': student.jurusan_3,
            'jalur_daftar': student.jalur_daftar,
            'kelas_kuliah': student.kelas_kuliah,
            'nama_ortu': student.nama_ortu,
            'kontak_ortu': student.kontak_ortu,
            'info_dari': student.info_dari,
            'direkomendasikan_oleh': student.direkomendasikan_oleh,
            'kontak': student.kontak,
            'hubungan': student.hubungan,
            'mengundurkan_diri': student.mengundurkan_diri,
            'alasan_mengundurkan_diri': student.alasan_mengundurkan_diri,
            'pindah_dari_prodi': student.pindah_dari_prodi,
            'upload_berkas': student.upload_berkas,
            'status': student.status,
            'daftar_ulang': student.daftar_ulang,
            'tahun': student.tahun
        })
    
    df = pd.DataFrame(data)
    
    # Check data completeness based on analysis type
    required_columns = get_required_columns(analysis_type)
    missing_cols, incomplete_cols, year_error = check_data_completeness(df, required_columns, target_year)
    
    if year_error:
        return None, year_error
    
    if missing_cols or incomplete_cols:
        return None, f"Data tidak lengkap. Kolom yang hilang: {missing_cols}, Kolom tidak lengkap: {incomplete_cols}"
    
    return df, None

def get_analysis_names():
    """Get mapping of analysis types to display names"""
    return {
        'potensi_wilayah': 'Prediksi Potensi Pendaftaran Berdasarkan Wilayah',
        'pendaftar_jk': 'Prediksi Jumlah Pendaftar Berdasarkan Jenis Kelamin',
        'lulus_daftar_ulang': 'Prediksi Lulus dan Daftar Ulang',
        'jalur_pendaftaran': 'Prediksi Calon Mahasiswa Berdasarkan Jalur Pendaftaran',
        'mengundurkan_diri': 'Prediksi Mengundurkan Diri',
        'kesesuaian_jurusan': 'Prediksi Kesesuaian Pilihan Jurusan',
        'pengaruh_rekomendasi': 'Prediksi Pengaruh Rekomendasi',
        'kelas_kuliah': 'Prediksi Keputusan Mengikuti Kelas Kuliah',
        'pindah_prodi': 'Prediksi Kemungkinan Pindah dari Prodi'
    }

def get_required_columns(analysis_type):
    """Get required columns for specific analysis type"""
    column_mapping = {
        # a. Potensi wilayah
        'potensi_wilayah': ['asal_kec', 'asal_kab', 'asal_prov', 'tahun_lulus_sekolah', 'jalur_daftar'],
        # b. Jumlah pendaftar berdasarkan JK
        'pendaftar_jk': ['jenis_kelamin', 'asal_kec', 'asal_kab', 'asal_sekolah', 'jurusan_1', 'jurusan_2', 'jurusan_3'],
        # c. Lulus & Daftar Ulang (derive from status if needed)
        'lulus_daftar_ulang': ['status', 'jurusan_1', 'jurusan_2', 'jurusan_3', 'kelas_kuliah', 'tahun_lulus_sekolah', 'jurusan_sekolah'],
        # d. Jalur pendaftaran
        'jalur_pendaftaran': ['jalur_daftar', 'asal_sekolah', 'tahun_lulus_sekolah', 'jurusan_1', 'jurusan_2', 'jurusan_3'],
        # e. Mengundurkan diri
        'mengundurkan_diri': ['mengundurkan_diri', 'alasan_mengundurkan_diri', 'jurusan_1', 'jurusan_2', 'jurusan_3', 'pindah_dari_prodi', 'status'],
        # f. Kesesuaian jurusan
        'kesesuaian_jurusan': ['jurusan_1', 'jurusan_2', 'jurusan_3', 'jurusan_sekolah', 'tahun_lulus_sekolah', 'asal_sekolah'],
        # g. Pengaruh rekomendasi
        'pengaruh_rekomendasi': ['info_dari', 'direkomendasikan_oleh', 'kontak', 'hubungan'],
        # h. Keputusan kelas kuliah
        'kelas_kuliah': ['kelas_kuliah', 'jalur_daftar', 'jurusan_1', 'jurusan_2', 'jurusan_3'],
        # i. Pindah prodi (derive lulus from status if needed)
        'pindah_prodi': ['pindah_dari_prodi', 'jurusan_1', 'jurusan_2', 'jurusan_3', 'status']
    }
    
    return column_mapping.get(analysis_type, [])

def run_random_forest_analysis(df, analysis_type, target_year=None):
    """Run Random Forest analysis for specific type"""
    try:
        # Validate required columns first
        required_columns = get_required_columns(analysis_type)
        missing_cols, incomplete_cols, year_error = check_data_completeness(df, required_columns, target_year)
        
        if year_error:
            return {
                'success': False,
                'error': year_error
            }
        
        if missing_cols or incomplete_cols:
            return {
                'success': False,
                'error': f"Data tidak lengkap. Kolom yang hilang: {missing_cols}, Kolom tidak lengkap: {incomplete_cols}"
            }
        
        # Helper to encode categorical features
        def encode_features(features_df):
            label_encoders = {}
            encoded_df = features_df.copy()
            for col in features_df.select_dtypes(include=['object']).columns:
                le = LabelEncoder()
                encoded_df[col] = le.fit_transform(features_df[col].astype(str))
                label_encoders[col] = le
            return encoded_df.fillna(0), label_encoders
        
        # Helper to create model and calculate metrics
        def create_model_and_metrics(X, y, problem_type='regression'):
            # Ensure input data is clean
            X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
            y = pd.Series(y) if not isinstance(y, pd.Series) else y.copy()
            
            # Clean X data
            X = X.replace([np.inf, -np.inf], np.nan)
            
            # Fill NaN values
            for col in X.columns:
                if X[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                    if X[col].isna().all():
                        X[col] = 0
                    else:
                        X[col] = X[col].fillna(X[col].median())
                else:
                    X[col] = X[col].fillna('Unknown')
            
            # Clean y data
            if problem_type == 'regression':
                y = pd.to_numeric(y, errors='coerce')
                y = y.replace([np.inf, -np.inf], np.nan)
                if y.isna().all():
                    y = pd.Series([1] * len(y))
                else:
                    y = y.fillna(y.median())
            
            # Ensure all values are finite
            if not np.all(np.isfinite(X.select_dtypes(include=[np.number]).values)):
                return None, 0, 0
            
            if problem_type == 'regression':
                if not np.all(np.isfinite(y.values)):
                    return None, 0, 0
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            else:
                model = RandomForestClassifier(n_estimators=100, random_state=42)
            
            try:
                model.fit(X, y)
                y_pred = model.predict(X)
                
                if problem_type == 'regression':
                    mse = mean_squared_error(y, y_pred)
                    r2 = r2_score(y, y_pred)
                    rmse = np.sqrt(mse)
                    return model, rmse, r2
                else:
                    accuracy = accuracy_score(y, y_pred)
                    return model, accuracy, None
            except Exception as e:
                print(f"Error in model training: {e}")
                if problem_type == 'regression':
                    return None, 0, 0
                else:
                    return None, 0, None
        
        # Prepare features and target based on analysis type
        if analysis_type == 'potensi_wilayah':
            # a. Prediksi Potensi Pendaftaran Berdasarkan Wilayah
            # Fitur: ASAL KEC., ASAL KAB., ASAL PROV., TAHUN LULUS SEKOLAH, JALUR DAFTAR
            # Target: Jumlah pendaftaran berdasarkan wilayah
            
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
            
        elif analysis_type == 'pendaftar_jk':
            # b. Prediksi Jumlah Pendaftar Berdasarkan Jenis Kelamin
            # Fitur: JENIS KELAMIN, ASAL KEC., ASAL KAB., ASAL SEKOLAH, JURUSAN 1, JURUSAN 2, JURUSAN 3
            # Target: Jumlah pendaftar berdasarkan jenis kelamin dan jurusan
            
            # Buat target: hitung jumlah pendaftar per kombinasi JK dan jurusan
            jk_jurusan_counts = df.groupby(['jenis_kelamin', 'jurusan_1']).size().reset_index(name='jumlah_pendaftar')
            
            if len(jk_jurusan_counts) < 3:
                return {
                    'success': False,
                    'error': f'Data kombinasi JK-Jurusan tidak cukup untuk analisis. Minimal diperlukan 3 kombinasi, tersedia: {len(jk_jurusan_counts)}'
                }
            
            # Buat fitur untuk setiap kombinasi
            jk_features = []
            for _, row in jk_jurusan_counts.iterrows():
                jk = row['jenis_kelamin']
                jurusan = row['jurusan_1']
                
                # Ambil data untuk kombinasi ini
                subset_data = df[(df['jenis_kelamin'] == jk) & (df['jurusan_1'] == jurusan)]
                if len(subset_data) > 0:
                    features_row = {
                        'jenis_kelamin': jk,
                        'asal_kec': subset_data['asal_kec'].mode().iloc[0] if len(subset_data['asal_kec'].mode()) > 0 else 'Tidak Diketahui',
                        'asal_kab': subset_data['asal_kab'].mode().iloc[0] if len(subset_data['asal_kab'].mode()) > 0 else 'Tidak Diketahui',
                        'asal_sekolah': subset_data['asal_sekolah'].mode().iloc[0] if len(subset_data['asal_sekolah'].mode()) > 0 else 'Tidak Diketahui',
                        'jurusan_1': jurusan,
                        'jurusan_2': subset_data['jurusan_2'].mode().iloc[0] if len(subset_data['jurusan_2'].mode()) > 0 else 'Tidak Diketahui',
                        'jurusan_3': subset_data['jurusan_3'].mode().iloc[0] if len(subset_data['jurusan_3'].mode()) > 0 else 'Tidak Diketahui'
                    }
                    jk_features.append(features_row)
            
            features_df = pd.DataFrame(jk_features)
            target_series = jk_jurusan_counts['jumlah_pendaftar']
            
            # Encode features
            X_encoded, encoders = encode_features(features_df)
            y = target_series
            
            # Train model
            model, metric, r2 = create_model_and_metrics(X_encoded, y, 'regression')
            
            # Feature importance
            feature_names = ['JENIS KELAMIN', 'ASAL KEC.', 'ASAL KAB.', 'ASAL SEKOLAH', 'JURUSAN 1', 'JURUSAN 2', 'JURUSAN 3']
            feature_importance = dict(zip(feature_names, model.feature_importances_))
            
            # Chart: distribusi JK
            jk_counts = df['jenis_kelamin'].astype(str).value_counts()
            chart_data = {
                'type': 'pie', 
                'data': {
                    'labels': jk_counts.index.tolist(), 
                    'values': jk_counts.values.tolist(), 
                    'marker': {'colors': ['#5bb53c', '#28a745']}
                }, 
                'layout': {'title': 'Distribusi Pendaftar Berdasarkan Jenis Kelamin'}
            }
            
            model_detail = {
                'problem_type': 'regression',
                'metric': float(metric),
                'feature_importance': feature_importance,
                'feature_names': feature_names,
                'target_summary': {
                    'Total Data': len(df),
                    'Kombinasi JK-Jurusan': len(jk_jurusan_counts),
                    'R² Score': float(r2),
                    'RMSE': float(metric)
                }
            }
            
        elif analysis_type == 'lulus_daftar_ulang':
            # c. Prediksi Lulus dan Daftar Ulang
            # Fitur: LULUS, DAFTAR ULANG, JURUSAN 1, JURUSAN 2, JURUSAN 3, KELAS KULIAH, TAHUN LULUS SEKOLAH, JURUSAN SEKOLAH
            # Target: Prediksi jumlah yang lulus dan daftar ulang
            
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
            
        elif analysis_type == 'jalur_pendaftaran':
            # d. Prediksi Calon Mahasiswa Berdasarkan Jalur Pendaftaran
            # Fitur: JALUR DAFTAR, ASAL SEKOLAH, TAHUN LULUS SEKOLAH, JURUSAN 1, JURUSAN 2, JURUSAN 3
            # Target: Prediksi calon mahasiswa berdasarkan jalur pendaftaran
            
            target_var = df['jalur_daftar'].astype(str)
            if target_var.nunique() < 2:
                return {
                    'success': False, 
                    'error': 'Variasi jalur pendaftaran kurang untuk pelatihan model'
                }
            
            # Prepare features
            features_cols = ['asal_sekolah', 'tahun_lulus_sekolah', 'jurusan_1', 'jurusan_2', 'jurusan_3']
            features_df = df[features_cols].copy()
            
            # Handle missing values
            for col in features_df.columns:
                if features_df[col].dtype == 'object':
                    features_df[col] = features_df[col].fillna('Tidak Diketahui')
                else:
                    features_df[col] = features_df[col].fillna(0)
            
            # Encode features
            X_encoded, encoders = encode_features(features_df)
            y = target_var
            
            # Train model
            model, metric, _ = create_model_and_metrics(X_encoded, y, 'classification')
            
            # Feature importance
            feature_names = ['ASAL SEKOLAH', 'TAHUN LULUS SEKOLAH', 'JURUSAN 1', 'JURUSAN 2', 'JURUSAN 3']
            feature_importance = dict(zip(feature_names, model.feature_importances_))
            
            # Chart distribution by jalur
            counts = target_var.value_counts()
            chart_data = {
                'type': 'pie', 
                'data': {
                    'labels': counts.index.tolist(), 
                    'values': counts.values.tolist(), 
                    'marker': {'colors': ['#5bb53c', '#17a2b8', '#ffc107', '#dc3545']}
                }, 
                'layout': {'title': 'Distribusi Jalur Pendaftaran'}
            }
            
            model_detail = {
                'problem_type': 'classification',
                'metric': float(metric),
                'feature_importance': feature_importance,
                'feature_names': feature_names,
                'target_summary': {
                    'Total Data': len(df),
                    'Jalur Unik': target_var.nunique(),
                    'Accuracy': float(metric)
                }
            }
            
        elif analysis_type == 'mengundurkan_diri':
            # e. Prediksi Mengundurkan Diri
            # Fitur: MENGUNDURKAN DIRI, ALASAN MENGUNDURKAN DIRI, JURUSAN 1, JURUSAN 2, JURUSAN 3, PINDAH DARI PRODI, DAFTAR ULANG
            # Target: Prediksi kemungkinan mengundurkan diri
            
            df_copy = df.copy()
            
            # Buat indikator daftar_ulang dari kolom daftar_ulang
            if 'daftar_ulang' in df_copy.columns:
                df_copy['daftar_ulang_binary'] = df_copy['daftar_ulang'].astype(str).str.upper().str.contains('YA').astype(int)
            else:
                df_copy['daftar_ulang_binary'] = 0
            
            # Target: mengundurkan diri
            target_var = df_copy['mengundurkan_diri'].astype(str).str.upper().replace({'YA': 1, 'TIDAK': 0})
            if target_var.nunique() < 2:
                return {
                    'success': False, 
                    'error': 'Variasi target mengundurkan diri kurang untuk pelatihan model'
                }
            
            # Prepare features
            features_cols = ['alasan_mengundurkan_diri', 'jurusan_1', 'jurusan_2', 'jurusan_3', 'pindah_dari_prodi', 'daftar_ulang_binary']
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
            
            # Train model
            model, metric, _ = create_model_and_metrics(X_encoded, y, 'classification')
            
            # Feature importance
            feature_names = ['ALASAN MENGUNDURKAN DIRI', 'JURUSAN 1', 'JURUSAN 2', 'JURUSAN 3', 'PINDAH DARI PRODI', 'DAFTAR ULANG']
            feature_importance = dict(zip(feature_names, model.feature_importances_))
            
            # Chart
            counts = df_copy['mengundurkan_diri'].astype(str).str.upper().value_counts()
            chart_data = {
                'type': 'bar', 
                'data': {
                    'x': counts.index.tolist(), 
                    'y': counts.values.tolist(), 
                    'marker': {'color': ['#dc3545', '#28a745'], 'opacity': 0.8}
                }, 
                'layout': {
                    'title': 'Kemungkinan Mengundurkan Diri', 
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
                    'Mengundurkan Diri': int(target_var.sum()),
                    'Accuracy': float(metric)
                }
            }
            
        elif analysis_type == 'kesesuaian_jurusan':
            # f. Prediksi Kesesuaian Pilihan Jurusan dengan Latar Belakang Sekolah
            # Fitur: JURUSAN 1, JURUSAN 2, JURUSAN 3, JURUSAN SEKOLAH, TAHUN LULUS SEKOLAH, ASAL SEKOLAH
            # Target: Kesesuaian antara pilihan jurusan dan latar belakang pendidikan
            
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
            
        elif analysis_type == 'pengaruh_rekomendasi':
            # g. Prediksi Pengaruh Rekomendasi terhadap Pendaftaran
            # Fitur: MENDAPATKAN INFORMASI DARI, NAMA REKOM, KONTAK REKOM, HUBUNGAN REKOM
            # Target: Pengaruh rekomendasi terhadap pendaftaran
            
            # Gunakan kolom yang tepat sesuai schema database
            target_var = df['info_dari'].astype(str)  # Menggunakan info_dari sebagai target
            if target_var.nunique() < 2:
                return {
                    'success': False, 
                    'error': 'Variasi sumber informasi kurang untuk pelatihan model'
                }
            
            # Prepare features
            features_cols = ['direkomendasikan_oleh', 'kontak', 'hubungan']
            features_df = df[features_cols].copy()
            
            # Handle missing values
            for col in features_df.columns:
                if features_df[col].dtype == 'object':
                    features_df[col] = features_df[col].fillna('Tidak Ada')
                else:
                    features_df[col] = features_df[col].fillna(0)
            
            # Encode features
            X_encoded, encoders = encode_features(features_df)
            y = target_var
            
            # Train model
            model, metric, _ = create_model_and_metrics(X_encoded, y, 'classification')
            
            # Feature importance
            feature_names = ['NAMA REKOMENDASI', 'KONTAK REKOMENDASI', 'HUBUNGAN REKOMENDASI']
            feature_importance = dict(zip(feature_names, model.feature_importances_))
            
            # Chart
            counts = target_var.value_counts().head(10)
            chart_data = {
                'type': 'bar', 
                'data': {
                    'x': counts.index.tolist(), 
                    'y': counts.values.tolist(), 
                    'marker': {'color': ['#28a745'] * len(counts), 'opacity': 0.8}
                }, 
                'layout': {
                    'title': 'Sumber Informasi Pendaftar', 
                    'xaxis': {'title': 'Sumber'}, 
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
                    'Sumber Unik': target_var.nunique(),
                    'Accuracy': float(metric)
                }
            }
            
        elif analysis_type == 'kelas_kuliah':
            # h. Prediksi Keputusan Mengikuti Kelas Kuliah Berdasarkan Jalur dan Data Pribadi
            # Fitur: KELAS KULIAH, JALUR DAFTAR, JURUSAN 1, JURUSAN 2, JURUSAN 3
            # Target: Prediksi keputusan mengikuti kelas kuliah berdasarkan jalur dan data pribadi
            
            target_var = df['kelas_kuliah'].astype(str)
            if target_var.nunique() < 2:
                return {
                    'success': False, 
                    'error': 'Variasi kelas kuliah kurang untuk pelatihan model'
                }
            
            # Prepare features
            features_cols = ['jalur_daftar', 'jurusan_1', 'jurusan_2', 'jurusan_3']
            features_df = df[features_cols].copy()
            
            # Handle missing values
            for col in features_df.columns:
                if features_df[col].dtype == 'object':
                    features_df[col] = features_df[col].fillna('Tidak Diketahui')
                else:
                    features_df[col] = features_df[col].fillna(0)
            
            # Encode features
            X_encoded, encoders = encode_features(features_df)
            y = target_var
            
            # Train model
            model, metric, _ = create_model_and_metrics(X_encoded, y, 'classification')
            
            # Feature importance
            feature_names = ['JALUR DAFTAR', 'JURUSAN 1', 'JURUSAN 2', 'JURUSAN 3']
            feature_importance = dict(zip(feature_names, model.feature_importances_))
            
            # Chart
            counts = target_var.value_counts()
            chart_data = {
                'type': 'pie', 
                'data': {
                    'labels': counts.index.tolist(), 
                    'values': counts.values.tolist(), 
                    'marker': {'colors': ['#5bb53c', '#17a2b8', '#6c757d']}
                }, 
                'layout': {'title': 'Preferensi Kelas Kuliah'}
            }
            
            model_detail = {
                'problem_type': 'classification',
                'metric': float(metric),
                'feature_importance': feature_importance,
                'feature_names': feature_names,
                'target_summary': {
                    'Total Data': len(df),
                    'Kelas Unik': target_var.nunique(),
                    'Accuracy': float(metric)
                }
            }
            
        elif analysis_type == 'pindah_prodi':
            # i. Prediksi Kemungkinan Pindah dari Prodi
            # Fitur: PINDAH DARI PRODI, JURUSAN 1, JURUSAN 2, JURUSAN 3, LULUS
            # Target: Prediksi kemungkinan pindah program studi
            
            df_copy = df.copy()
            
            # Buat indikator lulus dari status_lulus
            if 'status_lulus' in df_copy.columns:
                df_copy['lulus'] = df_copy['status_lulus'].astype(str).str.upper().str.contains('LULUS').astype(int)
            else:
                df_copy['lulus'] = 0
            
            # Target: pindah dari prodi
            target_var = df_copy['pindah_dari_prodi'].astype(str).str.upper().replace({'YA': 1, 'TIDAK': 0})
            if target_var.nunique() < 2:
                return {
                    'success': False, 
                    'error': 'Variasi target pindah prodi kurang untuk pelatihan model'
                }
            
            # Prepare features
            features_cols = ['jurusan_1', 'jurusan_2', 'jurusan_3', 'lulus']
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
            
            # Train model
            model, metric, _ = create_model_and_metrics(X_encoded, y, 'classification')
            
            # Feature importance
            feature_names = ['JURUSAN 1', 'JURUSAN 2', 'JURUSAN 3', 'LULUS']
            feature_importance = dict(zip(feature_names, model.feature_importances_))
            
            # Chart
            counts = df_copy['pindah_dari_prodi'].astype(str).str.upper().value_counts()
            chart_data = {
                'type': 'bar', 
                'data': {
                    'x': counts.index.tolist(), 
                    'y': counts.values.tolist(), 
                    'marker': {'color': ['#dc3545', '#28a745'], 'opacity': 0.8}
                }, 
                'layout': {
                    'title': 'Kemungkinan Pindah dari Prodi', 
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
                    'Pindah Prodi': int(target_var.sum()),
                    'Accuracy': float(metric)
                }
            }
            
        else:
            # Default analysis for unknown analysis types
            return {
                'success': False,
                'error': f'Jenis analisis "{analysis_type}" tidak dikenali'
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

# Routes
@app.route('/')
def dashboard():
    """Dashboard utama"""
    # Get pagination parameters
    try:
        page = int(request.args.get('page', 1))
    except Exception:
        page = 1
    per_page = 10  # fixed page size
    if page <= 0:
        page = 1

    # Get search parameter
    search = request.args.get('search', '').strip()

    # Get summary statistics
    total_students = db.session.query(func.count(Student.id)).scalar() or 0
    years = [y for (y,) in db.session.query(Student.tahun).filter(Student.tahun.isnot(None)).distinct().order_by(Student.tahun.asc()).all()]

    # Top 5 wilayah
    wilayah_rows = (
        db.session.query(Student.asal_kab, func.count(Student.id))
        .group_by(Student.asal_kab)
        .order_by(func.count(Student.id).desc())
        .limit(5)
        .all()
    )
    top_wilayah_labels = [str(r[0] or 'Tidak Diketahui') for r in wilayah_rows]
    top_wilayah_values = [int(r[1]) for r in wilayah_rows]

    # Jalur pendaftaran ringkas (top 5)
    jalur_rows = (
        db.session.query(Student.jalur_daftar, func.count(Student.id))
        .group_by(Student.jalur_daftar)
        .order_by(func.count(Student.id).desc())
        .limit(5)
        .all()
    )
    top_jalur_labels = [str(r[0] or 'Tidak Diketahui') for r in jalur_rows]
    top_jalur_values = [int(r[1]) for r in jalur_rows]

    # Build query with search filter for uploaded files
    query = UploadedFile.query
    if search:
        search_filter = f"%{search}%"
        query = query.filter(
            db.or_(
                UploadedFile.original_filename.like(search_filter),
                UploadedFile.status.like(search_filter)
            )
        )

    # Get total count for pagination
    total_filtered = query.count()
    
    # Get all uploaded files with pagination
    total_pages = (total_filtered + per_page - 1) // per_page if per_page else 1
    if total_pages == 0:
        total_pages = 1
    if page > total_pages:
        page = total_pages

    offset = (page - 1) * per_page
    uploaded_files = (
        query
        .order_by(UploadedFile.upload_date.desc())
        .offset(offset)
        .limit(per_page)
        .all()
    )

    # Calculate some quick stats for uploaded files
    all_stats = {
        'total_files': db.session.query(func.count(UploadedFile.id)).scalar() or 0,
        'success_files': db.session.query(func.count(UploadedFile.id)).filter(UploadedFile.status == 'SUCCESS').scalar() or 0,
        'error_files': db.session.query(func.count(UploadedFile.id)).filter(UploadedFile.status == 'ERROR').scalar() or 0,
        'total_records': db.session.query(func.sum(UploadedFile.records_count)).scalar() or 0
    }

    return render_template(
        'dashboard.html',
        total_students=total_students,
        years=years,
        top_wilayah_labels=top_wilayah_labels,
        top_wilayah_values=top_wilayah_values,
        top_jalur_labels=top_jalur_labels,
        top_jalur_values=top_jalur_values,
        uploaded_files=uploaded_files,
        all_stats=all_stats,
        page=page,
        total=total_filtered,
        total_pages=total_pages,
        has_prev=page > 1,
        has_next=page < total_pages,
        search=search,
    )

@app.route('/prediksi_potensi')
def prediksi_potensi():
    """Halaman prediksi potensi"""
    # Get pagination parameters
    try:
        page = int(request.args.get('page', 1))
    except Exception:
        page = 1
    try:
        per_page = int(request.args.get('per_page', 10))
    except Exception:
        per_page = 10
    if per_page <= 0:
        per_page = 10
    if page <= 0:
        page = 1

    # Get search parameter
    search = request.args.get('search', '').strip()

    # Populate selectable years from current year going back 100 years (not limited to existing data)
    current_year = datetime.now().year  # Use local time instead of UTC
    years = list(range(current_year, current_year - 100, -1))
    
    # Build query with search filter
    query = AnalysisHistory.query
    if search:
        search_filter = f"%{search}%"
        query = query.filter(
            db.or_(
                AnalysisHistory.nama_analisis.like(search_filter),
                AnalysisHistory.status.like(search_filter)
            )
        )
    
    # Get total count for pagination
    total = query.count()
    total_pages = (total + per_page - 1) // per_page if per_page else 1
    if total_pages == 0:
        total_pages = 1
    if page > total_pages:
        page = total_pages

    offset = (page - 1) * per_page
    history = (
        query
        .order_by(AnalysisHistory.created_at.desc())
        .offset(offset)
        .limit(per_page)
        .all()
    )
    
    return render_template('prediksi_potensi.html', 
                         years=years, 
                         history=history,
                         page=page,
                         per_page=per_page,
                         total=total,
                         total_pages=total_pages,
                         has_prev=page > 1,
                         has_next=page < total_pages,
                         search=search)

@app.route('/delete_analysis/<int:analysis_id>', methods=['POST'])
def delete_analysis(analysis_id):
    """Delete analysis history and its details"""
    try:
        # Find the analysis history
        analysis = AnalysisHistory.query.get_or_404(analysis_id)
        
        # Delete related detail analyses first
        DetailAnalysisHistory.query.filter_by(analysis_history_id=analysis_id).delete()
        
        # Delete the main analysis history
        db.session.delete(analysis)
        db.session.commit()
        
        flash('Analisis berhasil dihapus', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Gagal menghapus analisis: {str(e)}', 'error')
    
    # Redirect back to the previous page with search parameters
    return redirect(request.referrer or url_for('prediksi_potensi'))

@app.route('/data_calon_mahasiswa')
def data_calon_mahasiswa():
    """Halaman data calon mahasiswa"""
    try:
        page = int(request.args.get('page', 1))
    except Exception:
        page = 1
    try:
        per_page = int(request.args.get('per_page', 50))
    except Exception:
        per_page = 50
    if per_page <= 0:
        per_page = 50
    if page <= 0:
        page = 1

    # Search parameter
    search = request.args.get('search', '').strip()

    # Build base query with optional search filters
    query = Student.query
    if search:
        like = f"%{search}%"
        query = query.filter(
            db.or_(
                Student.nama.like(like),
                Student.asal_prov.like(like),
                Student.asal_kab.like(like),
                Student.asal_sekolah.like(like),
                Student.jurusan_1.like(like),
                Student.status.like(like),
                Student.tahun.like(like)
            )
        )

    total = query.count()
    total_pages = (total + per_page - 1) // per_page if per_page else 1
    if total_pages == 0:
        total_pages = 1
    if page > total_pages:
        page = total_pages

    offset = (page - 1) * per_page
    students = (
        query
        .order_by(Student.created_at.desc())
        .offset(offset)
        .limit(per_page)
        .all()
    )

    return render_template(
        'data_calon_mahasiswa.html',
        students=students,
        page=page,
        per_page=per_page,
        total=total,
        total_pages=total_pages,
        has_prev=page > 1,
        has_next=page < total_pages,
        search=search,
    )

@app.route('/test_year')
def test_year():
    """Test route to check current year detection"""
    from datetime import datetime
    current_year_utc = datetime.utcnow().year
    current_year_local = datetime.now().year
    return jsonify({
        'utc_year': current_year_utc,
        'local_year': current_year_local,
        'js_year': 'Check browser console'
    })

@app.route('/hasil_prediksi')
def hasil_prediksi():
    """Halaman riwayat hasil prediksi"""
    analysis_id = request.args.get('analysis_id')
    detail_id = request.args.get('detail_id')
    
    # Get all analysis history for listing
    all_analyses = AnalysisHistory.query.order_by(AnalysisHistory.created_at.desc()).all()
    
    if analysis_id:
        # Get batch analysis results
        analysis = AnalysisHistory.query.get(analysis_id)
        if analysis:
            details = DetailAnalysisHistory.query.filter_by(analysis_history_id=analysis_id).all()
            # Enrich details with parsed error/message
            details_enriched = []
            for d in details:
                try:
                    parsed = json.loads(d.hasil_analisis) if d.hasil_analisis else {}
                except Exception:
                    parsed = {}
                error_message = parsed.get('error') if isinstance(parsed, dict) else None
                details_enriched.append({
                    'id': d.id,
                    'jenis_analisis': d.jenis_analisis,
                    'nama_prediksi': d.nama_prediksi,
                    'status': d.status,
                    'created_at': d.created_at,
                    'error_message': error_message
                })
            return render_template('hasil_prediksi.html', 
                                 analysis=analysis, 
                                 details=details_enriched,
                                 all_analyses=all_analyses,
                                 mode='batch')
    
    elif detail_id:
        # Get specific detail analysis result
        detail = DetailAnalysisHistory.query.get(detail_id)
        if detail:
            try:
                parsed = json.loads(detail.hasil_analisis) if detail.hasil_analisis else {}
            except Exception:
                parsed = {}
            error_message = parsed.get('error') if isinstance(parsed, dict) else None
            detail_enriched = {
                'id': detail.id,
                'jenis_analisis': detail.jenis_analisis,
                'nama_prediksi': detail.nama_prediksi,
                'status': detail.status,
                'created_at': detail.created_at,
                'error_message': error_message
            }
            return render_template('hasil_prediksi.html', 
                                 detail=detail_enriched,
                                 all_analyses=all_analyses,
                                 mode='detail')
    
    # Default: show analysis history list
    return render_template('hasil_prediksi.html', 
                         all_analyses=all_analyses,
                         mode='list')

@app.route('/laporan_dan_statistik')
def laporan_dan_statistik():
    """Laporan dan statistik + PDF reports list"""
    # Basic aggregates for charts
    total_students = db.session.query(func.count(Student.id)).scalar() or 0
    years_labels = [y for (y,) in db.session.query(Student.tahun).filter(Student.tahun.isnot(None)).group_by(Student.tahun).order_by(Student.tahun.asc()).all()]
    years_values = [db.session.query(func.count(Student.id)).filter(Student.tahun == y).scalar() or 0 for y in years_labels]

    jalur_rows = (
        db.session.query(Student.jalur_daftar, func.count(Student.id))
        .group_by(Student.jalur_daftar)
        .order_by(func.count(Student.id).desc())
        .limit(10)
        .all()
    )
    jalur_labels = [str(r[0] or 'Tidak Diketahui') for r in jalur_rows]
    jalur_values = [int(r[1]) for r in jalur_rows]

    gender_rows = (
        db.session.query(Student.jenis_kelamin, func.count(Student.id))
        .group_by(Student.jenis_kelamin)
        .all()
    )
    gender_labels = [str(r[0] or 'Tidak Diketahui') for r in gender_rows]
    gender_values = [int(r[1]) for r in gender_rows]

    jurusan_rows = (
        db.session.query(Student.jurusan_1, func.count(Student.id))
        .group_by(Student.jurusan_1)
        .order_by(func.count(Student.id).desc())
        .limit(10)
        .all()
    )
    jurusan_labels = [str(r[0] or 'Tidak Diketahui') for r in jurusan_rows]
    jurusan_values = [int(r[1]) for r in jurusan_rows]

    wilayah_rows = (
        db.session.query(Student.asal_kab, func.count(Student.id))
        .group_by(Student.asal_kab)
        .order_by(func.count(Student.id).desc())
        .limit(10)
        .all()
    )
    wilayah_labels = [str(r[0] or 'Tidak Diketahui') for r in wilayah_rows]
    wilayah_values = [int(r[1]) for r in wilayah_rows]

    years_available = years_labels

    # Reports list
    reports = ReportFile.query.order_by(ReportFile.uploaded_at.desc()).all()

    return render_template(
        'laporan_dan_statistik.html',
        total_students=total_students,
        years_available=years_available,
        years_labels=years_labels,
        years_values=years_values,
        jalur_labels=jalur_labels,
        jalur_values=jalur_values,
        gender_labels=gender_labels,
        gender_values=gender_values,
        jurusan_labels=jurusan_labels,
        jurusan_values=jurusan_values,
        wilayah_labels=wilayah_labels,
        wilayah_values=wilayah_values,
        reports=reports,
    )

@app.route('/reports/upload', methods=['POST'])
def upload_report_pdf():
    """Upload a PDF report"""
    f = request.files.get('report')
    if not f or f.filename == '':
        flash('Tidak ada file yang dipilih', 'error')
        return redirect(url_for('laporan_dan_statistik'))
    if not allowed_pdf(f.filename):
        flash('Hanya file PDF yang diperbolehkan', 'error')
        return redirect(url_for('laporan_dan_statistik'))
    try:
        original = f.filename
        safe_name = secure_filename(original)
        # Avoid name collision by prefixing timestamp
        ts = datetime.utcnow().strftime('%Y%m%d%H%M%S%f')
        stored_name = f"{ts}_{safe_name}"
        save_path = os.path.join(app.config['REPORTS_FOLDER'], stored_name)
        f.save(save_path)
        size_bytes = os.path.getsize(save_path)

        rec = ReportFile(
            filename=stored_name,
            original_filename=original,
            file_size=size_bytes,
        )
        db.session.add(rec)
        db.session.commit()
        flash('Laporan PDF berhasil diunggah', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Gagal mengunggah laporan: {str(e)}', 'error')
    return redirect(url_for('laporan_dan_statistik'))

@app.route('/reports/<int:report_id>/view')
def view_report_pdf(report_id: int):
    """Serve the PDF file inline"""
    rep = ReportFile.query.get_or_404(report_id)
    return send_file(
        os.path.join(app.config['REPORTS_FOLDER'], rep.filename),
        mimetype='application/pdf',
        download_name=rep.original_filename,
        as_attachment=False,
    )

@app.route('/reports/<int:report_id>/download')
def download_report_pdf(report_id: int):
    """Download the PDF file"""
    rep = ReportFile.query.get_or_404(report_id)
    return send_file(
        os.path.join(app.config['REPORTS_FOLDER'], rep.filename),
        mimetype='application/pdf',
        download_name=rep.original_filename,
        as_attachment=True,
    )

@app.route('/reports/<int:report_id>/delete', methods=['POST'])
def delete_report_pdf(report_id: int):
    rep = ReportFile.query.get_or_404(report_id)
    try:
        # delete file from disk
        path = os.path.join(app.config['REPORTS_FOLDER'], rep.filename)
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass
        # delete record
        db.session.delete(rep)
        db.session.commit()
        flash('Laporan berhasil dihapus', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Gagal menghapus laporan: {str(e)}', 'error')
    return redirect(url_for('laporan_dan_statistik'))

@app.route('/unggah_data', methods=['POST'])
def unggah_data():
    """Handle file upload dengan validasi lengkap"""
    if 'file' not in request.files:
        flash('Tidak ada file yang dipilih', 'error')
        return redirect(url_for('data_calon_mahasiswa'))
    
    file = request.files['file']
    year = request.form.get('year')
    
    if file.filename == '':
        flash('Tidak ada file yang dipilih', 'error')
        return redirect(url_for('data_calon_mahasiswa'))
    
    if not allowed_file(file.filename):
        flash('Format file tidak didukung. Gunakan .xlsx, .xls, atau .csv', 'error')
        return redirect(url_for('data_calon_mahasiswa'))
    
    if not year:
        flash('Tahun harus dipilih', 'error')
        return redirect(url_for('data_calon_mahasiswa'))
    
    try:
        # Simpan file sementara untuk validasi
        temp_filename = secure_filename(file.filename)
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_{temp_filename}")
        file.save(temp_path)
        
        # Import validator
        from data_validation import DataValidator
        
        # Buat instance validator
        validator = DataValidator()
        
        # Validasi file sebelum upload
        is_valid, validation_message = validator.validate_file(temp_path, int(year))
        
        if not is_valid:
            # Hapus file temporary
            os.remove(temp_path)
            flash(f'Validasi gagal: {validation_message}', 'error')
            return redirect(url_for('data_calon_mahasiswa'))
        
        # File valid, lanjutkan dengan upload
        # Read file
        if file.filename.endswith('.csv'):
            df = pd.read_csv(temp_path)
        else:
            df = pd.read_excel(temp_path)
        
        # Preprocess data with flexible header mapping
        df = preprocess_data(df)
        
        # Add year column
        df['tahun'] = int(year)
        
        # Save to database using internal mapped columns (aligned with Excel headers)
        for _, row in df.iterrows():
            student = Student(
                no=str(row.get('no', '')),
                nama=str(row.get('nama', '')),
                no_pendaftaran=str(row.get('no_pendaftaran', row.get('no', ''))),
                tgl_daftar=str(row.get('tgl_daftar', '')),
                jenis_kelamin=str(row.get('jenis_kelamin', 'L')) or 'L',
                gel=str(row.get('gel', '')),
                jurusan_1=str(row.get('jurusan_1', '')),
                jurusan_2=str(row.get('jurusan_2', '')),
                jurusan_3=str(row.get('jurusan_3', '')),
                asal_kec=str(row.get('asal_kec', '')),
                asal_kab=str(row.get('asal_kab', '')),
                asal_prov=str(row.get('asal_prov', '')),
                asal_sekolah=str(row.get('asal_sekolah', '')),
                tahun_lulus_sekolah=str(row.get('tahun_lulus_sekolah', row.get('tahun', ''))),
                jurusan_sekolah=str(row.get('jurusan_sekolah', '')),
                jalur_daftar=str(row.get('jalur_daftar', 'Reguler')) or 'Reguler',
                kelas_kuliah=str(row.get('kelas_kuliah', 'Pagi')) or 'Pagi',
                nama_ortu=str(row.get('nama_ortu', '')),
                kontak_ortu=str(row.get('kontak_ortu', '')),
                info_dari=str(row.get('info_dari', 'Website')) or 'Website',
                direkomendasikan_oleh=str(row.get('direkomendasikan_oleh', '')),
                kontak=str(row.get('kontak', '')),
                hubungan=str(row.get('hubungan', '')),
                mengundurkan_diri=str(row.get('mengundurkan_diri', 'Tidak')) or 'Tidak',
                alasan_mengundurkan_diri=str(row.get('alasan_mengundurkan_diri', '')),
                pindah_dari_prodi=str(row.get('pindah_dari_prodi', 'Tidak')) or 'Tidak',
                upload_berkas=normalize_upload_berkas(row.get('upload_berkas', 'YA')),
                status=str(row.get('status', row.get('status_lulus', 'Diterima'))) or 'Diterima',
                daftar_ulang=normalize_daftar_ulang(row.get('daftar_ulang', ''), status_hint=row.get('status', row.get('status_lulus', ''))),
                tahun=int(row.get('tahun', year))
            )
            db.session.add(student)
        
        # Record file upload
        file.seek(0)  # Reset file pointer
        uploaded_file = UploadedFile(
            filename=secure_filename(file.filename),
            original_filename=file.filename,
            year=int(year),
            records_count=len(df),
            file_size=len(file.read()),
            status='SUCCESS'
        )
        db.session.add(uploaded_file)
        
        db.session.commit()
        
        # Hapus file temporary
        os.remove(temp_path)
        
        flash(f'Berhasil mengunggah {len(df)} data untuk tahun {year}', 'success')
        
    except Exception as e:
        # Record failed upload
        file.seek(0)  # Reset file pointer
        uploaded_file = UploadedFile(
            filename=secure_filename(file.filename),
            original_filename=file.filename,
            year=int(year) if year else 0,
            records_count=0,
            file_size=len(file.read()),
            status='ERROR',
            error_message=str(e)
        )
        db.session.add(uploaded_file)
        db.session.commit()
        
        # Hapus file temporary jika ada
        if 'temp_path' in locals() and os.path.exists(temp_path):
            os.remove(temp_path)
        
        flash(f'Error saat mengunggah file: {str(e)}', 'error')
        db.session.rollback()
    
    return redirect(url_for('data_calon_mahasiswa'))

@app.route('/download_template')
def download_template():
    """Langsung arahkan ke file contoh.xlsx statis di folder static"""
    from flask import send_from_directory
    import os
    # Asumsikan file contoh.xlsx ada di folder 'static' di root project
    static_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
    return send_from_directory(static_folder, 'contoh.xlsx', as_attachment=True)

@app.route('/hapus_data_tahun/<int:year>', methods=['POST'])
def hapus_data_tahun(year):
    """Hapus semua data untuk tahun tertentu"""
    try:
        # Cek apakah ada data untuk tahun tersebut
        count = Student.query.filter_by(tahun=year).count()
        
        if count == 0:
            flash(f'Tidak ada data untuk tahun {year}', 'warning')
            return redirect(url_for('data_calon_mahasiswa'))
        
        # Hapus data
        Student.query.filter_by(tahun=year).delete()
        
        # Hapus file upload yang terkait
        UploadedFile.query.filter_by(year=year).delete()
        
        db.session.commit()
        flash(f'Berhasil menghapus {count} data untuk tahun {year}', 'success')
        
    except Exception as e:
        db.session.rollback()
        flash(f'Error saat menghapus data: {str(e)}', 'error')
    
    return redirect(url_for('data_calon_mahasiswa'))

@app.route('/api/years_available')
def get_available_years():
    """Mendapatkan daftar tahun yang sudah ada di database"""
    try:
        from data_validation import DataValidator
        validator = DataValidator()
        existing_years = validator.get_existing_years()
        
        return jsonify({
            'success': True,
            'years': existing_years,
            'message': f'Ditemukan {len(existing_years)} tahun data'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/student/<int:student_id>')
def get_student_detail(student_id):
    """API untuk mendapatkan detail mahasiswa"""
    student = Student.query.get_or_404(student_id)
    return jsonify({
        'id': student.id,
        'no': student.no,
        'nama': student.nama,
        'no_pendaftaran': student.no_pendaftaran,
        'tgl_daftar': student.tgl_daftar,
        'jenis_kelamin': student.jenis_kelamin,
        'gel': student.gel,
        'jurusan_1': student.jurusan_1,
        'jurusan_2': student.jurusan_2,
        'jurusan_3': student.jurusan_3,
        'asal_kec': student.asal_kec,
        'asal_kab': student.asal_kab,
        'asal_prov': student.asal_prov,
        'asal_sekolah': student.asal_sekolah,
        'tahun_lulus_sekolah': student.tahun_lulus_sekolah,
        'jurusan_sekolah': student.jurusan_sekolah,
        'jalur_daftar': student.jalur_daftar,
        'kelas_kuliah': student.kelas_kuliah,
        'nama_ortu': student.nama_ortu,
        'kontak_ortu': student.kontak_ortu,
        'info_dari': student.info_dari,
        'direkomendasikan_oleh': student.direkomendasikan_oleh,
        'kontak': student.kontak,
        'hubungan': student.hubungan,
        'mengundurkan_diri': student.mengundurkan_diri,
        'alasan_mengundurkan_diri': student.alasan_mengundurkan_diri,
        'pindah_dari_prodi': student.pindah_dari_prodi,
        'upload_berkas': student.upload_berkas,
        'status': student.status
    })

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """API endpoint untuk menjalankan analisis"""
    try:
        data = request.get_json()
        target_year = int(data.get('year'))
        analysis_types = data.get('analyses', [])
        nama_analisis = data.get('nama_analisis', f'Analisis Prediksi Tahun {target_year}')
        
        # Check if data for 3 consecutive years exists (advisory only)
        has_data, missing_years = check_three_year_data(target_year)
        
        results = {}
        successful_count = 0
        failed_count = 0
        
        # Create batch analysis history
        batch_history = AnalysisHistory(
            nama_analisis=nama_analisis,
            tahun_analisis=target_year,
            total_analisis=len(analysis_types),
            berhasil=0,
            gagal=0,
            status='PROCESSING'
        )
        db.session.add(batch_history)
        db.session.flush()  # Get the ID
        
        analysis_names = get_analysis_names()
        
        for analysis_type in analysis_types:
            # Prepare data for analysis
            df, error = prepare_analysis_data(target_year, analysis_type)
            if error:
                results[analysis_type] = {
                    'success': False,
                    'error': error
                }
                failed_count += 1
                
                # Save detail to history
                detail = DetailAnalysisHistory(
                    analysis_history_id=batch_history.id,
                    jenis_analisis=analysis_type,
                    nama_prediksi=analysis_names.get(analysis_type, analysis_type),
                    hasil_analisis=json.dumps({'success': False, 'error': error}),
                    status='ERROR'
                )
                db.session.add(detail)
                continue
            
            # Run analysis
            analysis_result = run_random_forest_analysis(df, analysis_type, target_year=target_year)
            results[analysis_type] = analysis_result
            
            if analysis_result['success']:
                successful_count += 1
                status = 'SUCCESS'
            else:
                failed_count += 1
                status = 'ERROR'
            
            # Save detail to history
            detail = DetailAnalysisHistory(
                analysis_history_id=batch_history.id,
                jenis_analisis=analysis_type,
                nama_prediksi=analysis_names.get(analysis_type, analysis_type),
                hasil_analisis=json.dumps(analysis_result),
                status=status
            )
            db.session.add(detail)
        
        # Update batch history with final counts
        batch_history.berhasil = successful_count
        batch_history.gagal = failed_count
        
        if successful_count == len(analysis_types):
            batch_history.status = 'SUCCESS'
        elif successful_count > 0:
            batch_history.status = 'PARTIAL'
        else:
            batch_history.status = 'ERROR'
        
        db.session.commit()
        
        response = {
            'success': True,
            'results': results,
            'analysis_id': batch_history.id
        }
        if not has_data:
            response['warning'] = f"Data tidak lengkap untuk tiga tahun sebelum {target_year}. Tahun hilang: {missing_years}. Analisis dilanjutkan dengan data yang tersedia."
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/check_data_completeness', methods=['POST'])
def api_check_data_completeness():
    """API endpoint untuk memeriksa kelengkapan data"""
    try:
        data = request.get_json()
        target_year = int(data.get('year'))
        analysis_type = data.get('analysis_type')
        
        # Check if data for 3 consecutive years exists (advisory only)
        has_data, missing_years = check_three_year_data(target_year)
        
        # Prepare data for analysis
        df, error = prepare_analysis_data(target_year, analysis_type)
        if error:
            return jsonify({
                'complete': False,
                'missing_columns': [error],
                'error': error
            })
        
        # Check data completeness based on analysis type
        required_columns = get_required_columns(analysis_type)
        missing_cols, incomplete_cols, year_error = check_data_completeness(df, required_columns, target_year)
        
        if year_error:
            return jsonify({
                'complete': False,
                'missing_columns': [year_error],
                'error': year_error
            })
        
        if missing_cols or incomplete_cols:
            return jsonify({
                'complete': False,
                'missing_columns': missing_cols + incomplete_cols,
                'error': f'Data tidak lengkap. Kolom yang hilang: {missing_cols}, Kolom tidak lengkap: {incomplete_cols}'
            })
        
        payload = {
            'complete': True,
            'missing_columns': [],
            'message': 'Data lengkap untuk analisis'
        }
        if not has_data:
            payload['warning'] = f"Data untuk tiga tahun sebelum {target_year} tidak lengkap. Tahun hilang: {missing_years}. Analisis masih dapat dijalankan dengan data yang ada."
        return jsonify(payload)
        
    except Exception as e:
        return jsonify({
            'complete': False,
            'missing_columns': [str(e)],
            'error': str(e)
        }), 500

@app.route('/api/analysis/<int:analysis_id>')
def get_analysis_result(analysis_id):
    """Get specific analysis result"""
    try:
        history = AnalysisHistory.query.get_or_404(analysis_id)
        details = DetailAnalysisHistory.query.filter_by(analysis_history_id=analysis_id).all()
        
        return jsonify({
            'success': True,
            'data': {
                'id': history.id,
                'nama_analisis': history.nama_analisis,
                'tahun_analisis': history.tahun_analisis,
                'total_analisis': history.total_analisis,
                'berhasil': history.berhasil,
                'gagal': history.gagal,
                'status': history.status,
                'created_at': history.created_at.isoformat(),
                'details': [{
                    'id': detail.id,
                    'jenis_analisis': detail.jenis_analisis,
                    'nama_prediksi': detail.nama_prediksi,
                    'hasil_analisis': json.loads(detail.hasil_analisis),
                    'status': detail.status,
                    'created_at': detail.created_at.isoformat()
                } for detail in details]
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/analysis_detail/<int:detail_id>')
def get_analysis_detail(detail_id):
    """Get specific analysis detail result"""
    try:
        detail = DetailAnalysisHistory.query.get_or_404(detail_id)
        return jsonify({
            'success': True,
            'data': {
                'id': detail.id,
                'jenis_analisis': detail.jenis_analisis,
                'nama_prediksi': detail.nama_prediksi,
                'hasil_analisis': json.loads(detail.hasil_analisis),
                'status': detail.status,
                'created_at': detail.created_at.isoformat()
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/chart_data/<int:analysis_id>/<int:chart_id>')
def get_chart_data(analysis_id, chart_id):
    """Get chart data for specific analysis and chart"""
    try:
        # Get analysis details
        details = DetailAnalysisHistory.query.filter_by(analysis_history_id=analysis_id).order_by(DetailAnalysisHistory.id).all()
        
        if chart_id > len(details):
            return jsonify({'error': 'Chart tidak ditemukan'}), 404
        
        detail = details[chart_id - 1]  # Convert to 0-based index
        
        if detail.status != 'SUCCESS':
            return jsonify({'error': 'Analisis belum berhasil'}), 400
        
        # Parse analysis result
        try:
            result_data = json.loads(detail.hasil_analisis)
        except:
            return jsonify({'error': 'Data analisis tidak valid'}), 400
        
        # Generate chart data based on analysis type
        if detail.jenis_analisis == 'potensi_wilayah':
            # Use computed chart data from analysis result (no dummy)
            if 'chart_data' in result_data:
                chart_data = result_data['chart_data']
            else:
                return jsonify({'error': 'Data chart tidak tersedia'}), 400
            
        elif detail.jenis_analisis == 'pendaftar_jk':
            # Chart 2: Pie chart for gender distribution
            chart_data = {
                'type': 'pie',
                'data': {
                    'labels': ['Laki-laki', 'Perempuan'],
                    'values': [55, 45],
                    'marker': {'colors': ['#5bb53c', '#28a745']}
                },
                'layout': {
                    'title': 'Distribusi Pendaftar Berdasarkan Jenis Kelamin'
                }
            }
            
        elif detail.jenis_analisis == 'lulus_daftar_ulang':
            # Chart 3: Bar chart for graduation and re-registration
            chart_data = {
                'type': 'bar',
                'data': {
                    'x': ['Lulus', 'Daftar Ulang', 'Tidak Lulus'],
                    'y': [70, 20, 10],
                    'marker': {'color': ['#28a745', '#17a2b8', '#dc3545'], 'opacity': 0.8}
                },
                'layout': {
                    'title': 'Prediksi Status Lulus dan Daftar Ulang',
                    'xaxis': {'title': 'Status'},
                    'yaxis': {'title': 'Persentase (%)'}
                }
            }
            
        elif detail.jenis_analisis == 'jalur_pendaftaran':
            # Chart 4: Pie chart for registration pathway
            # Use actual data from analysis result
            if 'chart_data' in result_data and result_data['chart_data']:
                chart_data = result_data['chart_data']
            else:
                # Fallback to sample data
                chart_data = {
                    'type': 'pie',
                    'data': {
                        'labels': ['SNMPTN', 'SBMPTN', 'Mandiri', 'Beasiswa'],
                        'values': [30, 40, 25, 5],
                        'marker': {'colors': ['#5bb53c', '#17a2b8', '#ffc107', '#dc3545']}
                    },
                    'layout': {
                        'title': 'Distribusi Pendaftar Berdasarkan Jalur Pendaftaran'
                    }
                }
            
        elif detail.jenis_analisis == 'mengundurkan_diri':
            # Chart 5: Bar chart for withdrawal prediction
            chart_data = {
                'type': 'bar',
                'data': {
                    'x': ['Ya', 'Tidak'],
                    'y': [15, 85],
                    'marker': {'color': ['#dc3545', '#28a745'], 'opacity': 0.8}
                },
                'layout': {
                    'title': 'Prediksi Kemungkinan Mengundurkan Diri',
                    'xaxis': {'title': 'Status'},
                    'yaxis': {'title': 'Persentase (%)'}
                }
            }
            
        elif detail.jenis_analisis == 'kesesuaian_jurusan':
            # Chart 6: Bar chart for major suitability
            # Use actual data from analysis result
            if 'chart_data' in result_data and result_data['chart_data']:
                chart_data = result_data['chart_data']
            else:
                # Fallback to sample data
                chart_data = {
                    'type': 'bar',
                    'data': {
                        'x': ['Tidak Sesuai', 'Sesuai'],
                        'y': [60, 40],
                        'marker': {'color': ['#dc3545', '#28a745'], 'opacity': 0.8}
                    },
                    'layout': {
                        'title': 'Prediksi Kesesuaian Pilihan Jurusan',
                        'xaxis': {'title': 'Tingkat Kesesuaian'},
                        'yaxis': {'title': 'Jumlah'}
                    }
                }
            
        elif detail.jenis_analisis == 'pengaruh_rekomendasi':
            # Chart 7: Bar chart for recommendation influence
            # Use actual data from analysis result
            if 'chart_data' in result_data and result_data['chart_data']:
                chart_data = result_data['chart_data']
            else:
                # Fallback to sample data
                chart_data = {
                    'type': 'bar',
                    'data': {
                        'x': ['Tinggi', 'Sedang', 'Rendah'],
                        'y': [45, 35, 20],
                        'marker': {'color': ['#28a745', '#ffc107', '#dc3545'], 'opacity': 0.8}
                    },
                    'layout': {
                        'title': 'Prediksi Pengaruh Rekomendasi terhadap Pendaftaran',
                        'xaxis': {'title': 'Tingkat Pengaruh'},
                        'yaxis': {'title': 'Persentase (%)'}
                    }
                }
            
        elif detail.jenis_analisis == 'kelas_kuliah':
            # Chart 8: Pie chart for class preference
            # Use actual data from analysis result
            if 'chart_data' in result_data and result_data['chart_data']:
                chart_data = result_data['chart_data']
            else:
                # Fallback to sample data
                chart_data = {
                    'type': 'pie',
                    'data': {
                        'labels': ['Pagi', 'Siang', 'Malam'],
                        'values': [50, 30, 20],
                        'marker': {'colors': ['#5bb53c', '#17a2b8', '#6c757d']}
                    },
                    'layout': {
                        'title': 'Prediksi Preferensi Kelas Kuliah'
                    }
                }
            
        elif detail.jenis_analisis == 'pindah_prodi':
            # Chart 9: Bar chart for major transfer prediction
            chart_data = {
                'type': 'bar',
                'data': {
                    'x': ['Ya', 'Tidak'],
                    'y': [10, 90],
                    'marker': {'color': ['#dc3545', '#28a745'], 'opacity': 0.8}
                },
                'layout': {
                    'title': 'Prediksi Kemungkinan Pindah dari Prodi',
                    'xaxis': {'title': 'Status'},
                    'yaxis': {'title': 'Persentase (%)'}
                }
            }
            
        else:
            # Default chart
            chart_data = {
                'type': 'bar',
                'data': {
                    'x': ['Data 1', 'Data 2', 'Data 3'],
                    'y': [30, 40, 30],
                    'marker': {'color': '#5bb53c', 'opacity': 0.8}
                },
                'layout': {
                    'title': 'Hasil Analisis',
                    'xaxis': {'title': 'Kategori'},
                    'yaxis': {'title': 'Nilai'}
                }
            }
        
        return jsonify({
            'success': True,
            'chart_data': chart_data,
            'analysis_info': {
                'nama_prediksi': detail.nama_prediksi,
                'jenis_analisis': detail.jenis_analisis,
                'status': detail.status
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/logout')
def logout():
    """Logout route"""
    session.clear()
    return redirect(url_for('login'))

if __name__ == '__main__':
    with app.app_context():
        _load_geocode_cache()
        db.create_all()
    app.run(debug=True, host='0.0.0.0', port=5000)
