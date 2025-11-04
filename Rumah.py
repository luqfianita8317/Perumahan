import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="Aplikasi Prediksi Harga Rumah (Regresi Linier)",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Judul Utama Aplikasi ---
st.title("🏡 Prediksi Harga Rumah dengan Regresi Linier")
st.markdown("Aplikasi interaktif ini menggunakan model **Regresi Linier** sederhana untuk memprediksi harga rumah di Jakarta dan sekitarnya.")

# --- 1. Persiapan Data & Pelatihan Model ---
FILE_DATA = "Rumah2024.csv"
try:
    # Memuat data dari file Rumah2024.csv
    # Asumsi kolom Hrg_Mlr sudah dalam satuan Miliar Rupiah.
    df = pd.read_csv(FILE_DATA)
    
    # Memilih fitur (X) dan target (y)
    # Fitur struktural utama: Kamar Tidur (KT), Kamar Mandi (KM), Luas Tanah (LT), Luas Bangunan (LB), Carport
    features = ['KT', 'KM', 'LT', 'LB', 'carport']
    target = 'Hrg_Mlr'

    # Drop baris dengan nilai NaN pada kolom yang relevan
    df_clean = df.dropna(subset=[target] + features)

    X = df_clean[features]
    y = df_clean[target]

    # Split data untuk evaluasi metrik
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Inisialisasi dan Latih Model Regresi Linier
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluasi Model
    y_pred = model.predict(X_test)
    r2   = r2_score(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = math.sqrt(mean_squared_error(y_test, y_pred))

    st.sidebar.success(f"Model Regresi Linier berhasil dilatih pada {len(df_clean)} data.")

except FileNotFoundError:
    st.error(f"⚠️ Error: File '{FILE_DATA}' tidak ditemukan. Pastikan file berada dalam direktori yang sama.")
    st.stop()
except Exception as e:
    st.error(f"⚠️ Terjadi kesalahan saat memproses data atau melatih model: {e}")
    st.stop()


# --- 2. Implementasi Tab UI/UX ---
tab1, tab2 = st.tabs(["💡 Prediksi Harga", "📊 Analisis Data & Grafik"])

with tab1:
    st.header("Prediksi Harga Rumah Baru")
    st.markdown("Gunakan form di bawah ini untuk mendapatkan prediksi harga rumah dalam satuan **Miliar Rupiah** dari **Model Regresi Linier**.")
    
    # Mengatur layout input form dalam kolom
    col_input_1, col_input_2, col_input_3 = st.columns(3)

    with col_input_1:
        kt = st.slider("Jumlah Kamar Tidur (KT)", min_value=1, max_value=10, value=3)
        km = st.slider("Jumlah Kamar Mandi (KM)", min_value=1, max_value=10, value=2)

    with col_input_2:
        # Menetapkan batas wajar untuk Luas Tanah/Bangunan
        lt = st.number_input("Luas Tanah (LT) m²", min_value=20, max_value=500, value=100, step=5)
        lb = st.number_input("Luas Bangunan (LB) m²", min_value=20, max_value=500, value=150, step=5)

    with col_input_3:
        carport = st.slider("Kapasitas Carport", min_value=0, max_value=5, value=1)
        st.info("Model **Regresi Linier** menggunakan fitur struktural utama seperti yang Anda input.")

    # Tombol Prediksi
    if st.button("Hitung Prediksi Harga", help="Klik untuk mendapatkan hasil prediksi dari Model Regresi Linier."):
        
        # Data input untuk prediksi
        new_data = pd.DataFrame([[kt, km, lt, lb, carport]], columns=features)
        
        # Melakukan Prediksi
        predicted_price_billions = model.predict(new_data)[0]
        
        # Pembulatan harga dan pencegahan nilai negatif tidak realistis
        if predicted_price_billions < 0:
            predicted_price_billions = 0.01 
            
        predicted_price_rounded = round(predicted_price_billions, 3)

        st.subheader("🎉 Hasil Prediksi")
        st.success(f"Model **Regresi Linier** memprediksi harga rumah ini adalah:")
        
        # Formatting output sesuai permintaan user (milliar rupiah)
        st.metric(
            label="Harga Prediksi", 
            value=f"Rp {predicted_price_rounded:,.3f} Miliar", 
            help="Nilai prediksi dihasilkan oleh Model Regresi Linier (Linear Regression)."
        )
        
        st.markdown(f"*(**Model yang digunakan adalah Regresi Linier**)*")


with tab2:
    st.header("Analisis Data dan Evaluasi Model Regresi Linier")
    st.markdown("Tab ini menampilkan performa dan visualisasi data yang digunakan untuk melatih model.")
    
    st.subheader("Metrik Kinerja Model Regresi Linier")
    
    col_metrics_1, col_metrics_2, col_metrics_3 = st.columns(3)
    
    with col_metrics_1:
        st.metric(label="R-squared (R²)", value=f"{r2:.4f}", help="Metrik kecocokan Model Regresi Linier.")
    with col_metrics_2:
        st.metric(label="MAE (Mean Absolute Error)", value=f"{mae:.4f} Miliar", help="Error Rata-rata Model Regresi Linier dalam Miliar Rupiah.")
    with col_metrics_3:
        st.metric(label="RMSE (Root Mean Squared Error)", value=f"{rmse:.4f} Miliar", help="Error Kuadrat Rata-rata Model Regresi Linier dalam Miliar Rupiah.")
    
    st.markdown(f"*(Catatan: Semua metrik di atas dihitung berdasarkan hasil Model **Regresi Linier**)*")

    st.subheader("Visualisasi Data")

    # Visualisasi 1: Histogram Harga
    st.markdown("#### 1. Distribusi Harga Rumah (`Hrg_Mlr`)")
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    sns.histplot(df_clean[target], kde=True, ax=ax1, color='skyblue')
    ax1.set_title(f'Distribusi Harga Rumah (Miliar Rupiah)')
    ax1.set_xlabel('Harga (Miliar Rupiah)')
    ax1.set_ylabel('Jumlah Data')
    st.pyplot(fig1)
    plt.close(fig1) # Pembersihan plot

    # Visualisasi 2: Scatter Plot Luas Tanah vs Harga
    st.markdown("#### 2. Hubungan Luas Tanah (`LT`) dengan Harga Rumah")
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x='LT', y=target, data=df_clean, ax=ax2, color='coral')
    
    # Tambahkan garis regresi linier sederhana (LT vs Harga) untuk visualisasi
    # Catatan: Ini adalah visualisasi tren, bukan model multivariat lengkap
    m, b = np.polyfit(df_clean['LT'], df_clean[target], 1)
    ax2.plot(df_clean['LT'], m*df_clean['LT'] + b, color='red', linestyle='--', label='Garis Regresi Linier')
    ax2.legend()
    
    ax2.set_title(f'Scatter Plot Luas Tanah vs Harga (Tren Regresi Linier)')
    ax2.set_xlabel('Luas Tanah (m²)')
    ax2.set_ylabel('Harga (Miliar Rupiah)')
    st.pyplot(fig2)
    plt.close(fig2) # Pembersihan plot
    
    # Visualisasi 3: Scatter Plot Luas Bangunan vs Harga
    st.markdown("#### 3. Hubungan Luas Bangunan (`LB`) dengan Harga Rumah")
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x='LB', y=target, data=df_clean, ax=ax3, color='green')
    
    # Tambahkan garis regresi linier sederhana (LB vs Harga) untuk visualisasi
    m, b = np.polyfit(df_clean['LB'], df_clean[target], 1)
    ax3.plot(df_clean['LB'], m*df_clean['LB'] + b, color='red', linestyle='--', label='Garis Regresi Linier')
    ax3.legend()
    
    ax3.set_title(f'Scatter Plot Luas Bangunan vs Harga (Tren Regresi Linier)')
    ax3.set_xlabel('Luas Bangunan (m²)')
    ax3.set_ylabel('Harga (Miliar Rupiah)')
    st.pyplot(fig3)
    plt.close(fig3) # Pembersihan plot
