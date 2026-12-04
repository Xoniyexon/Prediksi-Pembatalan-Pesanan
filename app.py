from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack


def tampilkan_prediksi():
    st.write("Masukkan data satu pesanan untuk menentukan prioritas pemeriksaan.")

    path_model = Path(__file__).with_name("model_pembatalan.joblib")
    paket = joblib.load(path_model)

    encoder = paket["encoder_kategori"]
    pilihan = dict(zip(paket["fitur_kategorikal"], encoder.categories_))

    with st.form("form_pesanan"):
        bulan = st.selectbox("Bulan pesanan (1–12)", pilihan["bulan_pesanan"])
        pembayaran = st.selectbox("Metode pembayaran", pilihan["Metode Pembayaran"])
        provinsi = st.selectbox("Provinsi tujuan", pilihan["Provinsi"])
        produk = st.multiselect(
            "Kategori produk dalam pesanan",
            paket["encoder_produk"].classes_,
        )
        berat = st.number_input(
            "Berat total pesanan (gram)", min_value=0.0, value=500.0
        )
        kirim = st.form_submit_button("Hitung risiko")

    if kirim:
        if not produk:
            st.warning("Pilih minimal satu kategori produk.")
            return

        pesanan = pd.DataFrame([{
            "bulan_pesanan": bulan,
            "Metode Pembayaran": pembayaran,
            "Provinsi": provinsi,
            "total_berat_gram": berat,
            "num_product_categories": len(produk),
        }])

        # Urutan fitur mengikuti notebook pelatihan.
        fitur_kategori = encoder.transform(pesanan[paket["fitur_kategorikal"]])
        fitur_produk = paket["encoder_produk"].transform([produk])
        fitur_numerik = paket["scaler_numerik"].transform(
            pesanan[paket["fitur_numerik"]]
        )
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


def tampilkan_ringkasan():
    st.subheader("Ringkasan pembatalan pesanan")
    st.caption(
        "Data historis e-commerce Indonesia 2023–2025. "
        "Setiap pesanan berstatus Selesai atau Batal dihitung satu kali."
    )

    # Angka berasal dari tabel payment_cancellation di notebook final.
    # Urutan kolom: metode pembayaran, jumlah pesanan, jumlah dibatalkan.
    data = pd.DataFrame([
        ("Mitra Shopee", 1, 1),
        ("Indomaret/i.Saku", 43, 21),
        ("Alfamart/Alfamidi/Dan+Dan", 36, 17),
        ("BCA OneKlik", 3, 1),
        ("Online Payment", 3140, 588),
        ("SPayLater", 1472, 221),
        ("COD (Bayar di Tempat)", 11366, 1544),
        ("SeaBank Bayar Instan", 630, 85),
        ("Kartu Kredit/Debit", 222, 29),
        ("Saldo ShopeePay", 3664, 322),
        ("Pembayaran dibebaskan", 18, 1),
        ("Cicilan Kartu Kredit", 3, 0),
    ], columns=["metode", "pesanan", "batal"])

    data["tingkat"] = data["batal"] / data["pesanan"]
    data["persentase"] = data["tingkat"].map(
        lambda nilai: f"{nilai:.2%}".replace(".", ",")
    )

    total = data["pesanan"].sum()
    batal = data["batal"].sum()

    kolom_total, kolom_batal, kolom_tingkat = st.columns(3)
    kolom_total.metric("Pesanan berstatus final", f"{total:,}".replace(",", "."))
    kolom_batal.metric("Pesanan dibatalkan", f"{batal:,}".replace(",", "."))
    kolom_tingkat.metric(
        "Tingkat pembatalan", f"{batal / total:.2%}".replace(".", ",")
    )

    st.subheader("Persentase pesanan dibatalkan per metode pembayaran")
    st.caption(
        "Grafik menampilkan metode dengan minimal 100 pesanan. "
        "Arahkan kursor atau ketuk batang untuk melihat jumlah pesanannya."
    )
    grafik = data.loc[data["pesanan"] >= 100]

    st.vega_lite_chart(grafik, {
        "height": {"step": 40},
        "encoding": {
            "y": {
                "field": "metode",
                "type": "nominal",
                "sort": "-x",
                "axis": {"title": None, "labelLimit": 170},
            },
            "x": {
                "field": "tingkat",
                "type": "quantitative",
                "axis": {"title": "Pesanan dibatalkan (%)", "format": ".0%"},
                "scale": {"domain": [0, float(grafik["tingkat"].max()) * 1.35]},
            },
            "tooltip": [
                {"field": "metode", "type": "nominal", "title": "Metode pembayaran"},
                {"field": "pesanan", "type": "quantitative", "title": "Jumlah pesanan"},
                {"field": "batal", "type": "quantitative", "title": "Dibatalkan"},
                {"field": "persentase", "type": "nominal", "title": "Tingkat pembatalan"},
            ],
        },
        "layer": [
            {"mark": {"type": "bar", "color": "#267D85"}},
            {
                "mark": {"type": "text", "align": "left", "dx": 5},
                "encoding": {"text": {"field": "persentase", "type": "nominal"}},
            },
        ],
    }, width="stretch")

    with st.expander("Lihat angka untuk seluruh metode pembayaran"):
        tabel = data[["metode", "pesanan", "batal", "persentase"]].rename(columns={
            "metode": "Metode pembayaran",
            "pesanan": "Jumlah pesanan",
            "batal": "Dibatalkan",
            "persentase": "Tingkat pembatalan",
        })
        st.dataframe(tabel, hide_index=True)


st.set_page_config(page_title="Prediksi Pembatalan Pesanan")
st.title("Prediksi Risiko Pembatalan Pesanan")
st.caption("IS389 Data Analysis - Kelompok 2")

tab_prediksi, tab_ringkasan = st.tabs(["Prediksi Pesanan", "Ringkasan Data"])

with tab_ringkasan:
    tampilkan_ringkasan()

with tab_prediksi:
    tampilkan_prediksi()
