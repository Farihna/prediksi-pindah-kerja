import json
import joblib
import pandas as pd
import streamlit as st
from custom_transformers import IQRClipper  # noqa: F401 (wajib agar joblib bisa memuat pipeline)

st.set_page_config(page_title="Prediksi Keinginan Pindah Kerja", page_icon="🧭", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model_rf_tuned.joblib")


@st.cache_data
def load_meta():
    with open("metadata.json") as f:
        return json.load(f)


model = load_model()
meta = load_meta()
kat, num = meta["kategori"], meta["numerik"]

URUT_UKURAN = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+", "Unknown"]
URUT_PENDIDIKAN = ["SD", "SMA", "S1", "S2", "S3", "Unknown"]
JEDA = {"Belum pernah pindah kerja": 0.0, "1 tahun": 1.0, "2 tahun": 2.0,
        "3 tahun": 3.0, "4 tahun": 4.0, "Lebih dari 4 tahun": 5.0}


def opsi(kolom, urutan=None):
    o = kat[kolom]
    return [x for x in urutan if x in o] if urutan else o


def angka(label, kolom, step=1.0, help=None):
    n = num[kolom]
    return st.number_input(label, min_value=float(n["min"]), max_value=float(n["max"]),
                           value=float(n["median"]), step=step, help=help)


st.title("Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
st.caption("Model: Random Forest (hasil hyperparameter tuning). Bengkel Koding Data Science - UAS.")

tab_pred, tab_model = st.tabs(["Prediksi", "Tentang Model"])

with tab_pred:
    st.write("Isi data peserta, lalu klik **Prediksi**. "
             "Pilih **Unknown** jika informasinya tidak tersedia (misalnya peserta tidak menyebut perusahaan).")

    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("Profil dan Pendidikan")
            jenis_kelamin = st.selectbox("Jenis kelamin", opsi("jenis_kelamin"))
            pendidikan = st.selectbox("Pendidikan", opsi("pendidikan", URUT_PENDIDIKAN))
            jurusan = st.selectbox("Jurusan", opsi("jurusan"))
            status_kuliah = st.selectbox("Status kuliah", opsi("status_kuliah"))
            indeks = angka("Indeks pembangunan kota (0-1)", "indeks_pembangunan_kota", step=0.01)
            jarak = angka("Jarak rumah ke kantor (km)", "jarak_rumah_ke_kantor_km", step=1.0)

        with c2:
            st.subheader("Pekerjaan")
            pengalaman_relevan = st.selectbox("Pengalaman relevan", opsi("pengalaman_relevan"))
            lama = angka("Lama pengalaman kerja (tahun)", "lama_pengalaman_thn", step=0.5,
                         help="Kurang dari 1 tahun = 0,5; lebih dari 20 tahun = 21")
            jeda_label = st.selectbox("Jeda dari pekerjaan sebelumnya", list(JEDA.keys()), index=1)
            ukuran = st.selectbox("Ukuran perusahaan (jumlah karyawan)", opsi("ukuran_perusahaan", URUT_UKURAN))
            tipe = st.selectbox("Tipe perusahaan", opsi("tipe_perusahaan"))

        with c3:
            st.subheader("Kepuasan dan Pelatihan")
            kepuasan = angka("Skor kepuasan kerja", "skor_kepuasan_kerja", step=1.0)
            kenaikan = angka("Persentase kenaikan gaji (%)", "persentase_kenaikan_gaji", step=0.5)
            jam = angka("Jam pelatihan", "jam_pelatihan", step=1.0)
            skor_tes = angka("Skor tes awal", "skor_tes_awal", step=1.0)
            modul = st.number_input("Jumlah modul selesai", min_value=int(num["jumlah_modul_selesai"]["min"]),
                                    max_value=int(num["jumlah_modul_selesai"]["max"]),
                                    value=int(num["jumlah_modul_selesai"]["median"]), step=1)

        kirim = st.form_submit_button("Prediksi", type="primary")

    if kirim:
        data = pd.DataFrame([{
            "indeks_pembangunan_kota": indeks, "jenis_kelamin": jenis_kelamin,
            "pengalaman_relevan": pengalaman_relevan, "status_kuliah": status_kuliah,
            "pendidikan": pendidikan, "jurusan": jurusan, "lama_pengalaman_thn": lama,
            "ukuran_perusahaan": ukuran, "tipe_perusahaan": tipe,
            "jeda_pindah_kerja_thn": JEDA[jeda_label], "jam_pelatihan": jam,
            "skor_tes_awal": skor_tes, "jumlah_modul_selesai": int(modul),
            "skor_kepuasan_kerja": kepuasan, "persentase_kenaikan_gaji": kenaikan,
            "jarak_rumah_ke_kantor_km": jarak,
        }])

        pred = int(model.predict(data)[0])
        proba = float(model.predict_proba(data)[0, 1])

        st.divider()
        st.subheader("Hasil Prediksi")
        m1, m2 = st.columns(2)
        m1.metric("Probabilitas ingin pindah kerja", f"{proba:.1%}")
        m2.metric("Prediksi", "Ingin pindah kerja" if pred == 1 else "Tidak ingin pindah kerja")
        st.progress(min(max(proba, 0.0), 1.0))

        if pred == 1:
            st.warning("Peserta ini **berpotensi ingin pindah kerja**. Pertimbangkan pendekatan retensi atau seleksi lanjutan.")
        else:
            st.success("Peserta ini **cenderung tidak ingin pindah kerja**.")
        st.caption("Prediksi bersifat probabilistik dan menunjukkan asosiasi, bukan sebab-akibat. "
                   "Gunakan sebagai bahan pertimbangan, bukan keputusan tunggal.")

with tab_model:
    st.subheader("Performa pada data uji")
    mt = meta["metrik"]
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{mt['Accuracy']:.3f}")
    b.metric("Precision", f"{mt['Precision']:.3f}")
    c.metric("Recall", f"{mt['Recall']:.3f}")
    d.metric("F1-Score", f"{mt['F1-Score']:.3f}")

    st.subheader("Faktor yang paling mempengaruhi (permutation importance)")
    imp = pd.read_csv("importance.csv", index_col=0).iloc[:, 0].sort_values(ascending=False).head(10)
    st.bar_chart(imp)
    st.markdown("""
- **indeks_pembangunan_kota**, **skor_kepuasan_kerja**, dan **persentase_kenaikan_gaji**: semakin tinggi, peserta cenderung semakin tidak ingin pindah.
- **ukuran_perusahaan** dan **tipe_perusahaan**: peserta yang tidak menyebut perusahaan (Unknown) memiliki tingkat keinginan pindah tertinggi.
- Fitur aktivitas pelatihan (jam, modul, skor tes) hampir tidak berpengaruh.
""")

    st.subheader("Catatan")
    st.markdown("""
- Kolom `sudah_ajukan_resign` dan `akses_lamaran_linkedin` **sengaja tidak dipakai** karena merupakan konsekuensi/proxy dari keinginan pindah (data leakage).
- Ketidakseimbangan kelas (75:25) ditangani dengan `class_weight`; model dioptimalkan dengan F1-score.
""")