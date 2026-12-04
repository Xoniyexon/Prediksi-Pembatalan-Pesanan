from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack


st.set_page_config(page_title="Prediksi Pembatalan Pesanan")
st.title("Prediksi Risiko Pembatalan Pesanan")
st.caption("IS389 Data Analysis - Kelompok 2")
st.write("Masukkan data satu pesanan untuk menentukan prioritas pemeriksaan.")

path_model = Path(__file__).with_name("model_pembatalan.joblib")
paket = joblib.load(path_model)

encoder = paket["encoder_kategori"]
pilihan = dict(zip(paket["fitur_kategorikal"], encoder.categories_))

with st.form("form_pesanan"):
    bulan = st.selectbox("Bulan pesanan (1–12)", pilihan["bulan_pesanan"])
    pembayaran = st.selectbox("Metode pembayaran", pilihan["Metode Pembayaran"])
    provinsi = st.selectbox("Provinsi tujuan", pilihan["Provinsi"])
    produk = st.multiselect("Kategori produk dalam pesanan", paket["encoder_produk"].classes_)
    berat = st.number_input("Berat total pesanan (gram)", min_value=0.0, value=500.0)
    kirim = st.form_submit_button("Hitung risiko")

if kirim:
    if not produk:
        st.warning("Pilih minimal satu kategori produk.")
        st.stop()

    pesanan = pd.DataFrame([{
        "bulan_pesanan": bulan,
        "Metode Pembayaran": pembayaran,
        "Provinsi": provinsi,
        "total_berat_gram": berat,
        "num_product_categories": len(produk)
    }])

    # Urutan ketiga kelompok fitur mengikuti notebook pelatihan
    fitur_kategori = encoder.transform(pesanan[paket["fitur_kategorikal"]])
    fitur_produk = paket["encoder_produk"].transform([produk])
    fitur_numerik = paket["scaler_numerik"].transform(pesanan[paket["fitur_numerik"]])
    fitur = hstack([fitur_kategori, fitur_produk, fitur_numerik], format="csr")

    model = paket["model"]
    indeks_batal = list(model.classes_).index(1)
    skor = model.predict_proba(fitur)[0, indeks_batal]
    ambang = paket["ambang"]

    st.metric("Skor risiko pembatalan", f"{skor:.4f}")
    st.caption(f"Ambang pemeriksaan dari data validasi: {ambang:.4f}")

    if skor >= ambang:
        st.warning(
            "**Prioritas pemeriksaan manual.** "
            "Skor risiko pesanan ini mencapai atau melebihi ambang pemeriksaan. "
            "Model menandai adanya risiko pembatalan, sehingga tim disarankan "
            "memeriksa pesanan ini. Pesanan masih mungkin selesai."
        )
    else:
        st.info(
            "**Di bawah ambang pemeriksaan.** "
            "Skor risiko pesanan ini berada di bawah ambang, sehingga model "
            "tidak memprioritaskannya untuk pemeriksaan manual. "
            "Pesanan tetap dapat dibatalkan."
        )
