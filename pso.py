# Import library yang diperlukan
import numpy as np  # Untuk operasi numerik
from sklearn.neighbors import KNeighborsClassifier  # Model KNN
from sklearn.model_selection import cross_val_score, train_test_split  # Cross validation dan split data
from sklearn.metrics import accuracy_score, f1_score  # Metrik evaluasi
from imblearn.over_sampling import SMOTE  # Untuk handle data imbalance

class PSO_KNN_Optimizer:
    """
    Class untuk optimasi nilai K menggunakan algoritma PSO (Particle Swarm Optimization)
    dengan nilai awal K dari hasil tuning KNN
    """
    
    def __init__(self, X_train, y_train, initial_k, n_particles=15, w=0.7, c1=1.5, c2=1.5, max_iter=30, k_range=(1, 30)):
        """
        Inisialisasi parameter PSO dengan nilai K awal dari KNN
        
        Parameter:
        X_train, y_train -> Data training
        initial_k -> Nilai K awal dari hasil tuning KNN
        n_particles -> Jumlah partikel
        w -> Bobot inersia
        c1, c2 -> Koefisien kognitif dan sosial
        max_iter -> Maksimal iterasi
        k_range -> Rentang nilai K yang dicari
        """
        self.X_train = X_train
        self.y_train = y_train
        self.initial_k = initial_k  # Nilai K awal dari KNN
        self.n_particles = n_particles
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.max_iter = max_iter
        self.k_range = k_range
        
    def evaluate_k(self, k):
        """
        Fungsi evaluasi nilai K menggunakan cross-validation dengan balanced accuracy
        
        Parameter:
        k -> Nilai K yang mau dievaluasi
        
        Return:
        Skor negatif balanced accuracy (karena kita mau maksimalkan)
        """
        knn = KNeighborsClassifier(n_neighbors=int(k))  # Buat model KNN
        # 5-fold cross validation dengan balanced accuracy
        scores = cross_val_score(knn, self.X_train, self.y_train, cv=5, scoring='balanced_accuracy')
        return -np.mean(scores)  # Return negatif karena kita mau maksimalkan
    
    def optimize(self):
        """
        Fungsi utama untuk menjalankan optimasi PSO dengan inisialisasi di sekitar K awal
        
        Return:
        best_k -> Nilai K terbaik
        best_score -> Skor terbaik
        """
        # Inisialisasi partikel di sekitar K awal (±5)
        lower = max(self.k_range[0], self.initial_k - 5)
        upper = min(self.k_range[1], self.initial_k + 5)
        particles = np.random.randint(lower, upper+1, self.n_particles)
        
        # Pastikan partikel pertama menggunakan K awal dari KNN
        particles[0] = self.initial_k
        
        velocities = np.zeros(self.n_particles)  # Kecepatan awal = 0
        
        # Inisialisasi best pribadi tiap partikel
        personal_best_positions = particles.copy()
        personal_best_scores = np.array([self.evaluate_k(p) for p in particles])
        
        # Cari best global awal
        global_best_idx = np.argmin(personal_best_scores)
        global_best_position = particles[global_best_idx]
        global_best_score = personal_best_scores[global_best_idx]
        
        # Mulai iterasi optimasi
        for _ in range(self.max_iter):
            for i in range(self.n_particles):
                # Update kecepatan partikel
                r1, r2 = np.random.rand(2)  # Nilai random untuk stochasticity
                cognitive = self.c1 * r1 * (personal_best_positions[i] - particles[i])  # Pengaruh best pribadi
                social = self.c2 * r2 * (global_best_position - particles[i])  # Pengaruh best global
                velocities[i] = self.w * velocities[i] + cognitive + social  # Update kecepatan
                
                # Update posisi partikel
                particles[i] = np.clip(particles[i] + velocities[i], self.k_range[0], self.k_range[1])
                particles[i] = int(round(particles[i]))  # Bulatkan ke integer
                
                # Evaluasi posisi baru
                current_score = self.evaluate_k(particles[i])
                
                # Update best pribadi
                if current_score < personal_best_scores[i]:
                    personal_best_positions[i] = particles[i]
                    personal_best_scores[i] = current_score
                    
                    # Update best global jika perlu
                    if current_score < global_best_score:
                        global_best_position = particles[i]
                        global_best_score = current_score
        
        # Return best K dan skornya (dikali -1 karena tadi di-negatifkan)
        return global_best_position, -global_best_score

def evaluate_with_pso(X_scaled, y, test_size, initial_k, n_particles=15, w=0.7, c1=1.5, c2=1.5, max_iter=30):
    """
    Fungsi untuk evaluasi KNN dengan optimasi PSO menggunakan K awal dari KNN
    
    Parameter:
    X_scaled -> Fitur yang sudah dinormalisasi
    y -> Target/label
    test_size -> Ukuran data testing
    initial_k -> Nilai K awal dari KNN
    n_particles, w, c1, c2, max_iter -> Parameter PSO
    
    Return:
    Dictionary berisi hasil evaluasi
    """
    
    # Bagi data training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, 
        test_size=test_size, 
        random_state=42,  # Untuk reproducibility
        stratify=y  # Stratified split untuk data imbalance
    )
    
    # Jalankan optimasi PSO dengan K awal dari KNN
    pso = PSO_KNN_Optimizer(
        X_train, 
        y_train,
        initial_k=initial_k,  # Gunakan K terbaik dari KNN sebagai titik awal
        n_particles=n_particles,
        w=w,
        c1=c1,
        c2=c2,
        max_iter=max_iter,
        k_range=(1, 30)  # Rentang nilai K yang diperbolehkan
    )
    
    # Dapatkan K terbaik dari PSO
    best_k_pso, best_score_pso = pso.optimize()
    
    # Handle imbalance data dengan SMOTE
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    # Latih model dengan K terbaik dari PSO
    knn = KNeighborsClassifier(n_neighbors=best_k_pso)
    knn.fit(X_train_smote, y_train_smote)
    
    # Prediksi data testing
    y_pred = knn.predict(X_test)
    
    # Hitung metrik evaluasi
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    return {
        'best_k': best_k_pso,  # Nilai K terbaik `dari PSO
        'best_score': best_score_pso,  # Skor terbaik
        'f1_score': f1,  # F1-score
        'accuracy': accuracy  # Akurasi
    }