# Import library yang diperlukan
import pandas as pd  # Untuk manipulasi data tabel
import numpy as np  # Untuk operasi numerik
from sklearn.preprocessing import StandardScaler  # Untuk standarisasi data
from scipy.stats import zscore  # Untuk deteksi outlier

def preprocess_data(df):
    """
    Fungsi untuk membersihkan dan mempersiapkan data stroke
    
    Parameter:
    df -> DataFrame mentah dari file CSV
    
    Return:
    df -> DataFrame yang sudah dibersihkan
    X_scaled -> Fitur yang sudah dinormalisasi
    y -> Target/label
    """
    
    # Bersihin data yang missing/ga valid
    df.replace(["", " ", "NA", "N/A", "None", "-", "nan", "null", "NULL"], np.nan, inplace=True)
    
    # Isi nilai kosong di kolom BMI dengan rata-rata
    df['bmi'] = df['bmi'].fillna(df['bmi'].mean())
    
    # Buang kolom ID yang ga kepake
    df.drop('id', axis=1, inplace=True, errors='ignore')
    
    # Ganti nilai 'Other' di gender jadi 'Female'
    df['gender'] = df['gender'].replace('Other', 'Female')

    # Tangani outlier pake z-score
    z_score_glucose = zscore(df['avg_glucose_level'])  # Hitung z-score glucose
    z_score_bmi = zscore(df['bmi'])  # Hitung z-score BMI
    
    # Ganti outlier dengan nilai rata-rata
    df['avg_glucose_level'] = np.where(
        np.abs(z_score_glucose) > 3,  # Jika z-score > 3
        df['avg_glucose_level'].mean(),  # Ganti dengan rata-rata
        df['avg_glucose_level']  # Else tetap nilai asli
    )
    
    df['bmi'] = np.where(
        np.abs(z_score_bmi) > 3,  # Jika z-score > 3
        #Cek nilai glucose tiap orang, kalau ada yang terlalu gila (z-score > 3), ganti pakai rata-rata.
        # Kenapa? Karena data yang terlalu ekstrim bisa bikin modeljadi biasa (ga akurat).
        # Rata-rata glucose = 100, standar deviasi = 20
        # Pasien A: glucose = 160 → z = (160-100)/20 = 3
        # Artinya: Nilai 160 itu 3x standar deviasi di atas rata-rata → Jarang

        # Z-Score dipake buat nemuin data yang nilainya "gak normal" (terlalu tinggi/rendah) 
        # dan nge-benerin biar model AI kita ga kebodohan sama data ekstrim
        df['bmi'].mean(),  # Ganti dengan rata-rata
        df['bmi']  # Else tetap nilai asli
    )

    # Ubah data kategorikal jadi numerik
    df['ever_married'] = df['ever_married'].map({'Yes': 1, 'No': 0})  
    df['Residence_type'] = df['Residence_type'].map({'Urban': 1, 'Rural': 0})  # Tipe tempat tinggal
    
    # Ubah kolom kategori jadi one-hot encoding
    df = pd.get_dummies(df, columns=['work_type', 'gender', 'smoking_status'])

    # Pisahkan fitur (X) dan target (y)
    X = df.drop('stroke', axis=1)  # Semua kolom kecuali stroke
    y = df['stroke']  # Kolom target stroke

    # Standarisasi fitur (ubah ke skala yang sama)
    scaler = StandardScaler()  # Buat scaler
    X_scaled = scaler.fit_transform(X)  # Transformasi data

    return df, X_scaled, y  # Return data bersih, fitur, dan target