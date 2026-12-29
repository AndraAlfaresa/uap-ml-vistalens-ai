import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

# ==========================================================
# 1. KONFIGURASI HALAMAN & PATH OTOMATIS (ANTI FILE NOT FOUND)
# ==========================================================
st.set_page_config(
    page_title="VistaLens — Travel Landscape Intelligence",
    page_icon="▲",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

def find_model_file() -> Path | None:
    """Mencari file model .keras/.h5 secara otomatis di folder models/ maupun root."""
    candidates = [
        BASE_DIR / "models" / "mobilenetv2_vistalens.keras",
        BASE_DIR / "mobilenetv2_vistalens.keras",
    ]
    for path in candidates:
        if path.is_file():
            return path

    # Fallback: cari file .keras atau .h5 apa saja di folder models/ atau root
    for folder in [BASE_DIR / "models", BASE_DIR]:
        if folder.is_dir():
            for ext in ("*.keras", "*.h5"):
                found = sorted(folder.glob(ext))
                if found:
                    return found[0]
    return None

def find_asset_file(filename: str) -> Path | None:
    for path in [BASE_DIR / "assets" / filename, BASE_DIR / filename]:
        if path.is_file():
            return path
    return None

# ==========================================================
# 2. CUSTOM CSS — EDITORIAL TRAVEL AESTHETIC
# ==========================================================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --bg-sand: #F4F1EA;
    --bg-card: #FFFFFF;
    --bg-subtle: #EAE4D7;
    --pine-dark: #163029;
    --pine-main: #1B3B32;
    --sage: #4B6A5E;
    --terracotta: #C26D4A;
    --ink: #1C2421;
    --ink-muted: #5A6560;
    --border-soft: #DFD8C8;
}

/* Dasar & Tipografi */
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ink);
}

.stApp {
    background-color: var(--bg-sand);
}

/* Sembunyikan elemen default yang mengganggu */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: transparent;
}

/* Padding kontainer utama */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background-color: #163029;
    border-right: 1px solid rgba(255,255,255,0.08);
}
section[data-testid="stSidebar"] * {
    color: #EAE4D7 !important;
}
.sidebar-brand {
    font-family: 'Fraunces', serif;
    font-size: 1.55rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #F8F5EE !important;
    margin-bottom: 0.25rem;
}
.sidebar-tag {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #A8C0B5 !important;
    margin-bottom: 1.25rem;
}
.sidebar-card {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.85rem;
    line-height: 1.55;
}
.cat-pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.09);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 999px;
    padding: 0.25rem 0.7rem;
    margin: 0.2rem 0.25rem 0.2rem 0;
    font-size: 0.78rem;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(125deg, #163029 0%, #22473D 55%, #2F564A 100%);
    border-radius: 18px;
    padding: 2.2rem 2.5rem;
    color: #F7F4EC;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 12px 30px rgba(22, 48, 41, 0.14);
}
.hero-banner::after {
    content: "";
    position: absolute;
    right: -40px;
    top: -40px;
    width: 280px;
    height: 280px;
    border-radius: 50%;
    border: 1px solid rgba(244, 241, 234, 0.12);
    box-shadow: 0 0 0 38px rgba(244, 241, 234, 0.03), 0 0 0 76px rgba(244, 241, 234, 0.02);
    pointer-events: none;
}
.hero-eyebrow {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    color: #D79C82;
    font-weight: 600;
    margin-bottom: 0.5rem;
}
.hero-title {
    font-family: 'Fraunces', serif;
    font-size: 2.35rem;
    font-weight: 600;
    line-height: 1.15;
    margin: 0 0 0.65rem 0;
    color: #FAF8F3;
}
.hero-desc {
    font-size: 0.98rem;
    line-height: 1.6;
    color: #D5E0DA;
    max-width: 680px;
    margin: 0;
}

/* Styling Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background-color: var(--bg-subtle);
    padding: 0.35rem;
    border-radius: 12px;
    width: fit-content;
    margin-bottom: 1.25rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    padding: 0.55rem 1.25rem;
    font-weight: 600;
    font-size: 0.9rem;
    color: var(--ink-muted);
    background-color: transparent;
}
.stTabs [aria-selected="true"] {
    background-color: var(--bg-card) !important;
    color: var(--pine-dark) !important;
    box-shadow: 0 2px 8px rgba(22, 48, 41, 0.08);
}

/* File Uploader kustom */
[data-testid="stFileUploader"] {
    background-color: var(--bg-card);
    border: 1.5px dashed #BDB4A0;
    border-radius: 14px;
    padding: 1rem 1.25rem;
    transition: border-color 0.2s ease;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--pine-main);
}

/* Kartu Konten & Hasil Prediksi */
.editorial-card {
    background-color: var(--bg-card);
    border: 1px solid var(--border-soft);
    border-radius: 16px;
    padding: 1.5rem 1.65rem;
    box-shadow: 0 4px 18px rgba(28, 36, 33, 0.04);
    margin-bottom: 1rem;
}
.result-badge {
    display: inline-block;
    background-color: #EDF3F0;
    color: var(--pine-main);
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.6rem;
}
.result-title {
    font-family: 'Fraunces', serif;
    font-size: 1.9rem;
    font-weight: 600;
    color: var(--pine-dark);
    margin: 0 0 0.25rem 0;
    line-height: 1.2;
}
.result-sub {
    font-size: 0.9rem;
    color: var(--ink-muted);
    margin-bottom: 1.1rem;
}

/* Confidence Bar */
.conf-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--ink);
    margin-bottom: 0.35rem;
}
.conf-track {
    width: 100%;
    height: 10px;
    background-color: var(--bg-subtle);
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 1.25rem;
}
.conf-fill {
    height: 100%;
    background: linear-gradient(90deg, #1B3B32, #C26D4A);
    border-radius: 999px;
}

/* Grid Info Perjalanan */
.travel-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.9rem;
    margin-top: 1rem;
}
@media (max-width: 768px) {
    .travel-grid { grid-template-columns: 1fr; }
}
.travel-box {
    background-color: #FAF8F3;
    border: 1px solid var(--border-soft);
    border-radius: 12px;
    padding: 0.95rem 1.05rem;
}
.travel-box-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--terracotta);
    margin-bottom: 0.35rem;
}
.travel-box-text {
    font-size: 0.86rem;
    line-height: 1.5;
    color: var(--ink);
}

/* Probabilitas Horizontal */
.prob-row {
    margin-bottom: 0.65rem;
}
.prob-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    margin-bottom: 0.2rem;
}
.prob-bar-bg {
    width: 100%;
    height: 7px;
    background-color: #ECE7DC;
    border-radius: 999px;
    overflow: hidden;
}
.prob-bar-fg {
    height: 100%;
    border-radius: 999px;
}

/* Kartu KPI Evaluasi */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 1.4rem;
}
@media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
}
.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border-soft);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
}
.kpi-label {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink-muted);
    font-weight: 600;
}
.kpi-value {
    font-family: 'Fraunces', serif;
    font-size: 1.75rem;
    font-weight: 600;
    color: var(--pine-dark);
    margin-top: 0.25rem;
}
.kpi-note {
    font-size: 0.78rem;
    color: var(--sage);
    margin-top: 0.15rem;
}

/* Empty state */
.empty-state {
    background: var(--bg-card);
    border: 1px solid var(--border-soft);
    border-radius: 16px;
    padding: 2.2rem;
    text-align: center;
    margin-top: 1rem;
}
.empty-state h4 {
    font-family: 'Fraunces', serif;
    color: var(--pine-dark);
    margin-bottom: 0.4rem;
}
.empty-state p {
    color: var(--ink-muted);
    font-size: 0.92rem;
    max-width: 520px;
    margin: 0 auto;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==========================================================
# 3. DATA PANDUAN DESTINASI PER KATEGORI
# ==========================================================
DESTINATION_INFO = {
    "mountain": {
        "nama": "Pegunungan & Puncak",
        "en": "Mountain Landscape",
        "deskripsi": "Lanskap dataran tinggi dengan kontur punggung bukit, puncak berbatu, dan udara sejuk yang ideal untuk petualangan luar ruang.",
        "aktivitas": "Pendakian jalur trekking, fotografi matahari terbit (golden hour), berkemah di pos datar, dan pengamatan alam.",
        "perlengkapan": "Jaket windproof berlapis, sepatu trekking anti-selip, air minum cukup, senter kepala, dan pelindung cuaca."
    },
    "glacier": {
        "nama": "Gletser & Pegunungan Salju",
        "en": "Glacier & Alpine Snow",
        "deskripsi": "Kawasan bersuhu dingin ekstrem dengan hamparan salju abadi, lembah es, dan cahaya pantulan yang terang.",
        "aktivitas": "Ekspedisi salju berpemandu, fotografi lanskap musim dingin, wisata kereta gantung, atau olahraga ski.",
        "perlengkapan": "Lapisan pakaian thermal, jaket insulated, sarung tangan tahan air, kacamata anti-UV, dan sepatu bergerigi."
    },
    "forest": {
        "nama": "Hutan & Kawasan Hijau",
        "en": "Forest & Woodland",
        "deskripsi": "Area pepohonan lebat dengan kanopi rindang, kelembapan alami tinggi, dan ekosistem flora-fauna yang tenang.",
        "aktivitas": "Jalan santai di jalur ekowisata, pengamatan burung, forest bathing, serta berkemah di area resmi.",
        "perlengkapan": "Losion anti-serangga, celana panjang nyaman, jas hujan ringan, botol minum isi ulang, dan kotak P3K ringkas."
    },
    "sea": {
        "nama": "Laut & Pesisir Pantai",
        "en": "Sea & Coastal View",
        "deskripsi": "Destinasi garis pantai dengan cakrawala terbuka, angin laut, serta perpaduan warna biru perairan dan langit.",
        "aktivitas": "Relaksasi tepi pantai, snorkeling, berlayar ringan, serta menikmati panorama matahari terbenam.",
        "perlengkapan": "Tabir surya SPF tinggi, kacamata hitam, pakaian berbahan ringan, topi lebar, dan tas tahan cipratan air."
    },
    "buildings": {
        "nama": "Arsitektur & Wisata Kota",
        "en": "Urban Architecture & Buildings",
        "deskripsi": "Kawasan perkotaan dengan deretan bangunan modern maupun bersejarah, pusat kebudayaan, dan landmark ikonik.",
        "aktivitas": "Tur jalan kaki arsitektur, kunjungan museum atau galeri, fotografi urban, dan wisata kuliner kota.",
        "perlengkapan": "Sepatu jalan kaki yang empuk, tas selempang aman, power bank, dan peta transportasi publik lokal."
    },
    "street": {
        "nama": "Koridor Jalan & Ruang Publik",
        "en": "City Street & Promenade",
        "deskripsi": "Ruang jalanan perkotaan yang hidup dengan dinamika aktivitas lokal, deretan toko, kafe, dan kehidupan sehari-hari.",
        "aktivitas": "Eksplorasi kuliner jalanan, street photography, berbelanja kerajinan lokal, dan menyusuri distrik tua.",
        "perlengkapan": "Pakaian kasual nyaman, uang tunai secukupnya untuk UMKM lokal, dan kewaspadaan terhadap lalu lintas sekitar."
    },
}

def load_keras_model_compat(model_path: Path):
    """Memuat model .keras dengan pembersihan otomatis atribut versi Keras terbaru."""
    import re
    import tempfile
    import zipfile

    # 1. Coba muat langsung tanpa compile optimizer
    try:
        return tf.keras.models.load_model(str(model_path), compile=False)
    except Exception as first_err:
        if not zipfile.is_zipfile(model_path):
            raise first_err

        # 2. Hapus atribut baru Keras (seperti input_axes, output_axes, dll.)
        keys_to_remove = {
            "quantization_config",
            "optional",
            "input_axes",
            "output_axes",
        }
        last_err = first_err

        def strip_keys(obj):
            if isinstance(obj, dict):
                return {
                    k: strip_keys(v)
                    for k, v in obj.items()
                    if k not in keys_to_remove
                }
            if isinstance(obj, list):
                return [strip_keys(item) for item in obj]
            return obj

        for _ in range(15):
            err_text = str(last_err)

            # Deteksi otomatis atribut tak dikenal format 1: got an unexpected keyword argument 'xxx'
            unexpected = re.findall(r"unexpected keyword argument '([a-zA-Z0-9_]+)'", err_text)
            keys_to_remove.update(unexpected)

            # Deteksi otomatis atribut tak dikenal format 2: Unrecognized keyword arguments: {...}
            match = re.search(
                r"Unrecognized keyword arguments[^:]*:\s*(\{[^}]+\}|\[[^\]]+\])",
                err_text,
            )
            if match:
                extra_keys = re.findall(r"'([a-zA-Z0-9_]+)'", match.group(1))
                keys_to_remove.update(extra_keys)

            patched_path = Path(tempfile.gettempdir()) / f"compat_{model_path.name}"
            with zipfile.ZipFile(model_path, "r") as zin, zipfile.ZipFile(
                patched_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename == "config.json":
                        cfg = json.loads(data.decode("utf-8"))
                        cfg = strip_keys(cfg)
                        data = json.dumps(cfg).encode("utf-8")
                    zout.writestr(item, data)

            try:
                return tf.keras.models.load_model(str(patched_path), compile=False)
            except Exception as retry_err:
                last_err = retry_err

        raise last_err


@st.cache_resource
def load_resources():
    model_path = find_model_file()
    if model_path is None:
        return None, None, None

    model = load_keras_model_compat(model_path)

    class_file = BASE_DIR / "class_names.json"
    if class_file.is_file():
        with open(class_file, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        class_names = DEFAULT_CLASSES

    return model, class_names, model_path

def predict_image(model, img_pil: Image.Image, class_names: list[str]):
    img_resized = img_pil.convert("RGB").resize((160, 160))
    img_array = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)

    probs = model.predict(img_batch, verbose=0)[0]
    top_idx = int(np.argmax(probs))
    return class_names[top_idx], float(probs[top_idx]) * 100.0, probs

# ==========================================================
# 5. SIDEBAR
# ==========================================================
with st.sidebar:
    st.markdown('<div class="sidebar-brand">VistaLens</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tag">Travel Landscape Intelligence</div>', unsafe_allow_html=True)

    st.markdown(
        """
<div class="sidebar-card">
<strong>Tentang Aplikasi</strong><br>
Sistem klasifikasi foto pemandangan destinasi wisata berbasis <em>Deep Learning</em> menggunakan arsitektur <strong>MobileNetV2 (Fine-Tuned)</strong> yang dibandingkan dengan <strong>Custom CNN</strong>.
</div>
""",
        unsafe_allow_html=True,
    )

    pills_html = "".join(
        f'<span class="cat-pill">{info["nama"]}</span>'
        for info in DESTINATION_INFO.values()
    )
    st.markdown(
        f"""
<div class="sidebar-card">
<strong>6 Kategori Lanskap</strong>
<div style="margin-top:0.5rem;">{pills_html}</div>
</div>
""",
        unsafe_allow_html=True,
    )

    model, class_names, active_model_path = load_resources()

    status_text = (
        f"Aktif &bull; <code>{active_model_path.name}</code>"
        if active_model_path
        else "Model belum ditemukan"
    )
    st.markdown(
        f"""
<div class="sidebar-card">
<strong>Status Model</strong><br>
<span style="font-size:0.82rem;">{status_text}</span>
</div>
<div style="font-size:0.74rem; opacity:0.75; margin-top:1.2rem;">
UAP Pembelajaran Mesin 2026<br>
Tema: Travel &bull; Dataset: Intel Image Classification
</div>
""",
        unsafe_allow_html=True,
    )

# ==========================================================
# 6. HERO BANNER
# ==========================================================
st.markdown(
    """
<div class="hero-banner">
<div class="hero-eyebrow">Deep Learning &bull; Computer Vision for Travel</div>
<h1 class="hero-title">VistaLens Landscape Classifier</h1>
<p class="hero-desc">
Kenali karakter lanskap destinasi wisata secara instan dari sebuah foto—mulai dari pegunungan, gletser, hutan, pesisir laut, hingga ruang kota—dilengkapi panduan persiapan perjalanan dan evaluasi model.
</p>
</div>
""",
    unsafe_allow_html=True,
)

# Validasi ketersediaan model dengan panduan diagnosis yang jelas
if model is None:
    st.error("File model `.keras` belum ditemukan oleh aplikasi.")
    models_dir = BASE_DIR / "models"
    found_in_root = [p.name for p in BASE_DIR.iterdir()] if BASE_DIR.exists() else []
    found_in_models = [p.name for p in models_dir.iterdir()] if models_dir.exists() else ["(folder models/ belum ada)"]
    st.info(
        f"**Lokasi folder aplikasi saat ini:** `{BASE_DIR}`\n\n"
        f"**Isi folder utama:** `{found_in_root}`\n\n"
        f"**Isi folder `models/`:** `{found_in_models}`\n\n"
        "Pindahkan file `mobilenetv2_vistalens.keras` ke dalam folder `models/`, lalu muat ulang halaman ini."
    )
    st.stop()

# ==========================================================
# 7. KONTEN UTAMA (2 TAB)
# ==========================================================
tab_pred, tab_eval = st.tabs(["Identifikasi Lanskap", "Perbandingan & Evaluasi Model"])

with tab_pred:
    uploaded_file = st.file_uploader(
        "Unggah foto pemandangan wisata (format JPG, JPEG, atau PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col_img, col_res = st.columns([1, 1.25], gap="large")

        with col_img:
            st.markdown('<div class="editorial-card">', unsafe_allow_html=True)
            st.image(image, use_container_width=True)
            w, h = image.size
            st.caption(f"Berkas: {uploaded_file.name}  •  Resolusi asli: {w} × {h} px")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_res:
            with st.spinner("Menganalisis pola visual lanskap..."):
                pred_label, confidence, all_probs = predict_image(model, image, class_names)

            info = DESTINATION_INFO.get(
                pred_label,
                {
                    "nama": pred_label.title(),
                    "en": pred_label,
                    "deskripsi": "-",
                    "aktivitas": "-",
                    "perlengkapan": "-",
                },
            )

            # Kartu hasil prediksi utama
            st.markdown(
                f"""
<div class="editorial-card">
<div class="result-badge">Kategori Terdeteksi</div>
<div class="result-title">{info['nama']}</div>
<div class="result-sub">{info['en']} &bull; Kelas dataset: <code>{pred_label}</code></div>

<div class="conf-header">
<span>Tingkat Keyakinan Model</span>
<span>{confidence:.2f}%</span>
</div>
<div class="conf-track">
<div class="conf-fill" style="width: {min(confidence, 100):.2f}%;"></div>
</div>

<p style="font-size:0.92rem; line-height:1.6; color:#2C3632; margin-bottom:0.5rem;">
{info['deskripsi']}
</p>

<div class="travel-grid">
<div class="travel-box">
<div class="travel-box-label">Rekomendasi Aktivitas</div>
<div class="travel-box-text">{info['aktivitas']}</div>
</div>
<div class="travel-box">
<div class="travel-box-label">Perlengkapan Disarankan</div>
<div class="travel-box-text">{info['perlengkapan']}</div>
</div>
</div>
</div>
""",
                unsafe_allow_html=True,
            )

            # Distribusi probabilitas kustom
            prob_items = sorted(
                [(c, float(p) * 100.0) for c, p in zip(class_names, all_probs)],
                key=lambda item: item[1],
                reverse=True,
            )
            bars_html = ""
            for idx, (cls_key, pct) in enumerate(prob_items):
                label_display = DESTINATION_INFO.get(cls_key, {}).get("nama", cls_key.title())
                bar_color = "#1B3B32" if idx == 0 else "#A5B5AD"
                weight = "700" if idx == 0 else "500"
                bars_html += f"""
<div class="prob-row">
<div class="prob-meta" style="font-weight:{weight};">
<span>{label_display}</span>
<span>{pct:.2f}%</span>
</div>
<div class="prob-bar-bg">
<div class="prob-bar-fg" style="width:{min(pct, 100):.2f}%; background-color:{bar_color};"></div>
</div>
</div>
"""
            st.markdown(
                f"""
<div class="editorial-card">
<div style="font-size:0.82rem; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; color:#5A6560; margin-bottom:0.9rem;">
Distribusi Probabilitas Seluruh Kelas
</div>
{bars_html}
</div>
""",
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            """
<div class="empty-state">
<h4>Mulai Analisis Foto Destinasi</h4>
<p>
Pilih atau seret satu foto pemandangan (gunung, gletser, hutan, pantai, bangunan, atau jalanan kota) pada kotak unggah di atas untuk melihat hasil klasifikasi dan panduan perjalanannya.
</p>
</div>
""",
            unsafe_allow_html=True,
        )

with tab_eval:
    metrics_file = BASE_DIR / "model_metrics.json"
    if metrics_file.is_file():
        df_metrics = pd.read_json(metrics_file)

        # Ekstrak angka KPI otomatis dari model_metrics.json
        cnn_row = df_metrics[df_metrics["Model"].str.contains("CNN", case=False, na=False)]
        mob_row = df_metrics[df_metrics["Model"].str.contains("MobileNet", case=False, na=False)]

        cnn_acc = f"{cnn_row.iloc[0]['Accuracy']:.2f}%" if not cnn_row.empty else "-"
        mob_acc = f"{mob_row.iloc[0]['Accuracy']:.2f}%" if not mob_row.empty else "-"
        mob_f1 = f"{mob_row.iloc[0]['F1-Score (Macro)']:.2f}%" if not mob_row.empty else "-"
        gain = (
            f"+{(mob_row.iloc[0]['Accuracy'] - cnn_row.iloc[0]['Accuracy']):.2f}%"
            if (not mob_row.empty and not cnn_row.empty)
            else "-"
        )

        st.markdown(
            f"""
<div class="kpi-grid">
<div class="kpi-card">
<div class="kpi-label">Akurasi MobileNetV2</div>
<div class="kpi-value">{mob_acc}</div>
<div class="kpi-note">Model utama (Fine-Tuned)</div>
</div>
<div class="kpi-card">
<div class="kpi-label">F1-Score MobileNetV2</div>
<div class="kpi-value">{mob_f1}</div>
<div class="kpi-note">Rata-rata makro 6 kelas</div>
</div>
<div class="kpi-card">
<div class="kpi-label">Akurasi Custom CNN</div>
<div class="kpi-value">{cnn_acc}</div>
<div class="kpi-note">Model pembanding (Baseline)</div>
</div>
<div class="kpi-card">
<div class="kpi-label">Peningkatan Akurasi</div>
<div class="kpi-value">{gain}</div>
<div class="kpi-note">Keunggulan Transfer Learning</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="editorial-card">', unsafe_allow_html=True)
        st.markdown("**Ringkasan Metrik Evaluasi pada Data Uji (`seg_test`)**")
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.warning("File `model_metrics.json` belum ditemukan di folder utama proyek.")

    # Galeri Visualisasi Evaluasi
    col_l, col_r = st.columns(2, gap="large")
    img_comp = find_asset_file("model_comparison.png")
    img_curve = find_asset_file("training_curves.png")
    img_cm_cnn = find_asset_file("cm_cnn.png")
    img_cm_mob = find_asset_file("cm_mobilenet.png")

    with col_l:
        if img_comp:
            st.markdown('<div class="editorial-card">', unsafe_allow_html=True)
            st.image(str(img_comp), caption="Perbandingan Metrik Evaluasi (%)", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        if img_cm_cnn:
            st.markdown('<div class="editorial-card">', unsafe_allow_html=True)
            st.image(str(img_cm_cnn), caption="Confusion Matrix — Custom CNN", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    with col_r:
        if img_curve:
            st.markdown('<div class="editorial-card">', unsafe_allow_html=True)
            st.image(str(img_curve), caption="Kurva Akurasi Pelatihan vs Validasi", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        if img_cm_mob:
            st.markdown('<div class="editorial-card">', unsafe_allow_html=True)
            st.image(str(img_cm_mob), caption="Confusion Matrix — MobileNetV2", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)