# Import library yang diperlukan
import streamlit as st  # Framework untuk membuat web app dengan Python
import pandas as pd  # Library untuk manipulasi data tabel
import numpy as np  # Library untuk komputasi numerik
from preprocess import preprocess_data  # Fungsi preprocessing data dari file preprocess.py
from knn import evaluate_knn  # Fungsi evaluasi KNN dari file knn.py
from pso import PSO_KNN_Optimizer, evaluate_with_pso  # Fungsi optimasi PSO dari file pso.py
import matplotlib.pyplot as plt  # Library untuk visualisasi data

# Setting tampilan halaman web
st.set_page_config(
    page_title="Prediksi Stroke",  # Judul di browser tab
    layout="wide"  # Biar lebar full
)

# Menu pilihan di samping
page = st.sidebar.radio(
    "🔍 Menu Pilihan",  # Judul menu
    ["📂 Upload Data", "📊 Uji Model"]  # Daftar pilihan
)

# Tempat nyimpen data biar nggak ilang pas ganti halaman
if 'df' not in st.session_state:  # Kalau belum ada data
    st.session_state.df = None  # Kasih nilai kosong
if 'X_scaled' not in st.session_state:  # Kalau belum ada data fitur
    st.session_state.X_scaled = None  # Kasih nilai kosong
if 'y' not in st.session_state:  # Kalau belum ada data target
    st.session_state.y = None  # Kasih nilai kosong

# Halaman Upload Data
if page == "📂 Upload Data":
    st.title("🎯 Upload Data Stroke")  # Judul besar
    
    # Kotak upload file
    uploaded_file = st.file_uploader(
        "📁 Pilih file CSV",  # Petunjuk
        type="csv"  # Hanya terima file CSV
    )
    
    # Kalau file udah diupload
    if uploaded_file is not None:
        # Baca file CSV
        df = pd.read_csv(uploaded_file)
        # Bersihin data pake fungsi preprocess
        st.session_state.df, st.session_state.X_scaled, st.session_state.y = preprocess_data(df)
        
        # Kasih laporan berhasil
        st.success("✅ Data berhasil dibersihin!")
        
        # Tampilin data yang udah dibersihin
        st.subheader("🧹 Contoh Data")
        st.dataframe(st.session_state.df.head())  # Tampilin 5 baris pertama
        
        # Tampilin info data
        st.subheader("📊 Info Data")
        st.write(f"🧾 Jumlah data: {len(st.session_state.df)}")  # Total data
        st.write(f"🔢 Jumlah fitur: {st.session_state.X_scaled.shape[1]}")  # Jumlah kolom
        st.write(f"🏷️ Pembagian kelas:\n{st.session_state.y.value_counts().to_dict()}")  # Hitung jumlah masing-masing kelas

# Halaman Uji Model
elif page == "📊 Uji Model" and st.session_state.df is not None:
    st.title("📈 Uji Model KNN dengan PSO")  # Judul besar
    
    # Setting bagi data
    st.subheader("⚙️ Bagi Data Training & Testing")
    split_ratio = st.selectbox(
        "🔀 Pilih pembagian data",  # Petunjuk
        options=["90:10", "80:20", "70:30"],  # Pilihan
        index=1  # Default pilihan kedua (80:20)
    )
    
    # Setting nilai K untuk KNN
    st.subheader("⚙️ Pilih Nilai K untuk KNN")
    k_values = st.multiselect(
        "🔎 Pilih beberapa nilai K untuk KNN",  # Petunjuk
        options=[1, 3, 5, 7, 9, 11, 13, 15, 17, 19],  # Pilihan nilai K
        default=[1, 3, 5, 7, 9]  # Yang otomatis terpilih
    )
    
    # Setting algoritma PSO
    st.subheader("🤖 Setting PSO")
    col1, col2, col3 = st.columns(3)
    with col1:
        # Input jumlah partikel
        n_particles = st.number_input(
            "👥 Jumlah partikel",  # Label
            min_value=5, max_value=50, value=15  # Minimal, maksimal, default
        )
    with col2:
        # Input bobot inersia
        w = st.number_input(
            "⚖️ Bobot inersia (w)",  # Label
            min_value=0.1, max_value=1.0, value=0.7, step=0.1  # Batasan
        )
    with col3:
        # Input maksimal iterasi
        max_iter = st.number_input(
            "⏱️ Maks iterasi",  # Label singkat
            min_value=10, max_value=100, value=30  # Batasan
        )
    
    col1, col2 = st.columns(2)
    with col1:
        # Input koefisien kognitif
        c1 = st.number_input(
            "🧠 Koef kognitif (c1)",  # Label singkat
            min_value=0.1, max_value=2.0, value=1.5, step=0.1  # Batasan
        )
    with col2:
        # Input koefisien sosial
        c2 = st.number_input(
            "🤝 Koef sosial (c2)",  # Label singkat
            min_value=0.1, max_value=2.0, value=1.5, step=0.1  # Batasan
        )
    
    # Tombol mulai uji model
    if st.button("🚀 Mulai Uji Model"):
        # Tentukan ukuran data testing
        test_size = 0.2  # Default 80:20
        if split_ratio == "90:10":
            test_size = 0.1  # 10% testing
        elif split_ratio == "70:30":
            test_size = 0.3  # 30% testing
        
        # =============================================
        # LANGKAH 1: JALANKAN KNN UNTUK DAPATKAN K TERBAIK
        # =============================================
        with st.spinner("⏳ Lagi uji KNN..."):
            knn_results = evaluate_knn(
                st.session_state.X_scaled,  # Data fitur
                st.session_state.y,  # Data target
                k_values,  # Nilai-nilai K
                test_size  # Ukuran testing
            )
        
        st.success("✅ Uji KNN selesai!")
        
        # Ambil nilai K terbaik dari KNN
        best_k = knn_results['best_k']
        st.session_state.best_k = best_k  # Simpan di session state
        
        # =============================================
        # LANGKAH 2: GUNAKAN K TERBAIK SEBAGAI INPUT PSO
        # =============================================
        with st.spinner("⚙️ Lagi optimasi PSO dengan K terbaik..."):
            pso_result = evaluate_with_pso(
                st.session_state.X_scaled,
                st.session_state.y,
                test_size,
                initial_k=best_k,  # Gunakan K terbaik dari KNN sebagai titik awal
                n_particles=n_particles,
                w=w,
                c1=c1,
                c2=c2,
                max_iter=max_iter
            )
        
        st.success("✅ Optimasi PSO selesai!")
        
        # =============================================
        # TAMPILKAN HASIL LENGKAP
        # =============================================
        st.subheader("📊 Hasil Lengkap")
        
        # Buat tab untuk organisasi hasil
        tab1, tab2, tab3 = st.tabs(["Hasil KNN", "Hasil PSO", "Perbandingan"])
        
        with tab1:
            # Tampilkan hasil KNN
            st.subheader("📊 Hasil Evaluasi KNN")
            
            # Buat tabel hasil KNN
            knn_df = pd.DataFrame({
                'K': k_values,
                'Akurasi': [res['accuracy'] for res in knn_results['all_results'].values()],
                'F1 Score': [res['f1_score'] for res in knn_results['all_results'].values()]
            })
            
            # Tampilkan tabel dengan highlight nilai terbaik
            st.dataframe(knn_df.style.highlight_max(axis=0, color='lightgreen'))
            
            # Tampilkan K terbaik dari KNN
            st.write(f"🏆 K terbaik dari KNN: {best_k}")
            st.write(f"🎯 F1-score: {knn_results['best_f1']:.4f}")
            st.write(f"📈 Akurasi: {knn_results['best_accuracy']:.4f}")
            
            # Visualisasi performa KNN
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(k_values, knn_df['Akurasi'], 'b-o', label='Akurasi')
            ax.plot(k_values, knn_df['F1 Score'], 'g--s', label='F1 Score')
            ax.axvline(x=best_k, color='r', linestyle=':', label=f'K Terbaik {best_k}')
            ax.set_title(f'Performa KNN ({split_ratio})')
            ax.set_xlabel('Nilai K')
            ax.set_ylabel('Nilai')
            ax.legend()
            ax.grid()
            st.pyplot(fig)
        
        with tab2:
            # Tampilkan hasil PSO
            st.subheader("🤖 Hasil Optimasi PSO")
            
            # Tampilkan parameter PSO yang digunakan
            st.write("⚙️ Parameter PSO yang digunakan:")
            st.write(f"- K awal dari KNN: {best_k}")
            st.write(f"- Jumlah partikel: {n_particles}")
            st.write(f"- Bobot inersia (w): {w}")
            st.write(f"- Koef kognitif (c1): {c1}")
            st.write(f"- Koef sosial (c2): {c2}")
            st.write(f"- Maks iterasi: {max_iter}")
            
            # Tampilkan hasil optimasi
            st.write("\n🎯 Hasil Optimasi PSO:")
            st.write(f"🏆 K terbaik setelah PSO: {pso_result['best_k']}")
            st.write(f"📈 F1-score: {pso_result['f1_score']:.4f}")
            st.write(f"📊 Akurasi: {pso_result['accuracy']:.4f}")
            
            # Tampilkan perubahan nilai K
            st.write(f"\n🔄 Perubahan nilai K:")
            st.write(f"- Sebelum PSO: {best_k}")
            st.write(f"- Setelah PSO: {pso_result['best_k']}")
            st.write(f"- Selisih: {pso_result['best_k'] - best_k}")
        
        with tab3:
            # Tampilkan perbandingan
            st.subheader("🆚 Perbandingan KNN vs KNN+PSO")
            
            # Buat tabel perbandingan
            comparison_df = pd.DataFrame({
                'Model': ['KNN', 'KNN+PSO'],
                'K': [best_k, pso_result['best_k']],
                'F1 Score': [knn_results['best_f1'], pso_result['f1_score']],
                'Akurasi': [knn_results['best_accuracy'], pso_result['accuracy']]
            })
            
            # Tampilkan tabel dengan highlight nilai terbaik
            st.dataframe(comparison_df.style.highlight_max(axis=0, color='lightgreen'))
            
            # Hitung peningkatan performa
            f1_improvement = (pso_result['f1_score'] - knn_results['best_f1']) / knn_results['best_f1'] * 100
            acc_improvement = (pso_result['accuracy'] - knn_results['best_accuracy']) / knn_results['best_accuracy'] * 100
            
            # Tampilkan metrik peningkatan
            col1, col2 = st.columns(2)
            with col1:
                st.metric("🚀 Peningkatan F1-score", f"{f1_improvement:.2f}%")
            with col2:
                st.metric("🚀 Peningkatan Akurasi", f"{acc_improvement:.2f}%")
            
            # Beri kesimpulan
            if f1_improvement > 0 or acc_improvement > 0:
                st.success("🎉 Optimasi PSO berhasil meningkatkan performa model!")
            else:
                st.warning("⚠️ Optimasi PSO tidak memberikan peningkatan performa")

# Kalau belum upload data tapi mau ke halaman uji model
elif page == "📊 Uji Model" and st.session_state.df is None:
    st.warning("⚠️ Upload data dulu di menu 📂 Upload Data")