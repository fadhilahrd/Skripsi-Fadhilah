# Import library yang diperlukan
import numpy as np  # Untuk operasi numerik
from sklearn.model_selection import train_test_split  # Untuk bagi data
from sklearn.neighbors import KNeighborsClassifier  # Model KNN
from sklearn.metrics import f1_score, accuracy_score  # Metrik evaluasi
from sklearn.model_selection import cross_val_score  # Cross validation
from imblearn.over_sampling import SMOTE  # Untuk handle data imbalance

def evaluate_knn(X_scaled, y, k_values, test_size=0.2):
    """
    Fungsi untuk evaluasi model KNN dengan berbagai nilai K
    
    Parameter:
    X_scaled -> Fitur yang sudah dinormalisasi
    y -> Target/label
    k_values -> Daftar nilai K yang mau diuji
    test_size -> Persentase data testing
    
    Return:
    Dictionary berisi hasil evaluasi dan K terbaik
    """
    
    # Bagi data jadi training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, 
        test_size=test_size, 
        random_state=42,  # Biar hasilnya konsisten
        stratify=y  # Jaga proporsi kelas
    )
    
    # Dictionary untuk simpan hasil tiap K
    k_results = {}
    
    # Loop untuk uji tiap nilai K
    for k in k_values:
        # Panggil fungsi evaluasi per K
        eval_result = _evaluate_knn_single(X_train, X_test, y_train, y_test, k)
        
        # Simpan hasilnya
        k_results[k] = {
            'f1_score': eval_result['f1_score'],
            'accuracy': eval_result['accuracy'],
        }
    
    # Cari K dengan F1-score tertinggi
    best_k = max(k_results.items(), key=lambda x: x[1]['f1_score'])
    
    # Return hasil terbaik dan semua hasil
    return {
        'best_k': best_k[0],  # Nilai K terbaik
        'best_f1': best_k[1]['f1_score'],  # F1-score terbaik
        'best_accuracy': best_k[1]['accuracy'],  # Akurasi terbaik
        'all_results': k_results  # Semua hasil evaluasi
    }

def _evaluate_knn_single(X_train, X_test, y_train, y_test, k):
    """
    Fungsi bantu untuk evaluasi satu nilai K
    
    Parameter:
    X_train, X_test -> Data training dan testing
    y_train, y_test -> Label training dan testing
    k -> Nilai K yang mau diuji
    
    Return:
    Dictionary berisi akurasi dan F1-score
    """
    
    # Handle data imbalance pake SMOTE
    smote = SMOTE(random_state=42)  # Buat objek SMOTE
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)  # Balance data
    
    # Buat model KNN
    knn = KNeighborsClassifier(n_neighbors=k)
    
    # Latih model dengan data training
    knn.fit(X_train_smote, y_train_smote)
    
    # Prediksi data testing
    y_pred = knn.predict(X_test)
    
    # Hitung akurasi dan F1-score
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)  # Handle division by zero
    
    return {
        'accuracy': accuracy,
        'f1_score': f1
    }