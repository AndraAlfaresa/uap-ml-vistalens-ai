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
    page_title="VistaLens AI — Travel Landscape Intelligence",
    page_icon="▲",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]


def render_html(html: str):
    """Merender HTML secara aman tanpa terbaca sebagai blok kode Markdown oleh Streamlit."""
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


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
# 2. CUSTOM CSS — DARK MODERN AI STUDIO (OPSI A)
# ==========================================================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg-base: #090E14;
    --bg-elevated: #0F1621;
    --bg-glass: rgba(15, 23, 35, 0.78);
    --bg-glass-soft: rgba(255, 255, 255, 0.03);
    --border-subtle: rgba(148, 163, 184, 0.14);
    --border-glow: rgba(16, 185, 129, 0.38);
    --accent-emerald: #10B981;
    --accent-mint: #34D399;
    --accent-cyan: #06B6D4;
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
}

/* Kanvas & Tipografi Utama */
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

.stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-base) !important;
    background-image:
        radial-gradient(ellipse 80% 50% at 85% -10%, rgba(16, 185, 129, 0.13), transparent 60%),
        radial-gradient(ellipse 60% 45% at 10% 105%, rgba(6, 182, 212, 0.09), transparent 55%);
    background-attachment: fixed;
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent !important; }

.block-container {
    padding-top: 1.75rem !important;
    padding-bottom: 3.5rem !important;
    max-width: 1200px !important;
}

/* Sidebar Dark Studio */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0C121B 0%, #090E14 100%) !important;
    border-right: 1px solid var(--border-subtle) !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.4rem;
}
.sidebar-logo-row {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin-bottom: 0.2rem;
}
.sidebar-logo-mark {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(135deg, #10B981, #06B6D4);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    color: #04120D;
    font-size: 1rem;
    box-shadow: 0 0 20px rgba(16, 185, 129, 0.35);
}
.sidebar-brand {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC !important;
    line-height: 1.1;
}
.sidebar-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--accent-mint) !important;
    margin-bottom: 1.35rem;
}
.sidebar-card {
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.95rem 1.05rem;
    margin-bottom: 0.95rem;
    font-size: 0.83rem;
    line-height: 1.6;
    color: #CBD5E1;
}
.sidebar-card-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    margin-bottom: 0.5rem;
    font-weight: 600;
}
.cat-pill {
    display: inline-block;
    background: rgba(16, 185, 129, 0.08);
    border: 1px solid rgba(16, 185, 129, 0.22);
    color: #A7F3D0 !important;
    border-radius: 999px;
    padding: 0.22rem 0.65rem;
    margin: 0.2rem 0.22rem 0.2rem 0;
    font-size: 0.74rem;
    font-weight: 500;
}
.status-row {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.8rem;
    color: #E2E8F0;
}
.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #10B981;
    box-shadow: 0 0 10px #10B981;
    flex-shrink: 0;
}
.status-dot-err {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #EF4444;
    box-shadow: 0 0 10px #EF4444;
    flex-shrink: 0;
}
.mono-code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.09);
    padding: 0.14rem 0.45rem;
    border-radius: 6px;
    color: #6EE7B7;
}

/* Hero Banner Futuristik */
.hero-banner {
    background:
        linear-gradient(135deg, rgba(16, 25, 39, 0.92) 0%, rgba(11, 27, 33, 0.88) 60%, rgba(13, 35, 38, 0.88) 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 20px;
    padding: 2.1rem 2.4rem;
    margin-bottom: 1.65rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
}
.hero-banner::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(148, 163, 184, 0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.04) 1px, transparent 1px);
    background-size: 36px 36px;
    mask-image: radial-gradient(circle at 85% 30%, black 15%, transparent 72%);
    pointer-events: none;
}
.hero-banner::after {
    content: "";
    position: absolute;
    right: -60px;
    top: -70px;
    width: 300px;
    height: 300px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(16, 185, 129, 0.22) 0%, rgba(6, 182, 212, 0.08) 45%, transparent 72%);
    pointer-events: none;
}
.hero-top-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin-bottom: 0.85rem;
    position: relative;
    z-index: 1;
}
.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #34D399;
    background: rgba(16, 185, 129, 0.1);
    border: 1px solid rgba(16, 185, 129, 0.28);
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    font-weight: 600;
}
.hero-chips {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.hero-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #94A3B8;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(148, 163, 184, 0.14);
    padding: 0.26rem 0.65rem;
    border-radius: 8px;
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 2.35rem;
    font-weight: 700;
    line-height: 1.12;
    letter-spacing: -0.03em;
    margin: 0 0 0.65rem 0;
    background: linear-gradient(95deg, #FFFFFF 0%, #E2E8F0 55%, #6EE7B7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    position: relative;
    z-index: 1;
}
.hero-desc {
    font-size: 0.95rem;
    line-height: 1.65;
    color: #94A3B8;
    max-width: 720px;
    margin: 0;
    position: relative;
    z-index: 1;
}

/* Navigasi Tab Modern Glass Pill */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    background-color: rgba(15, 23, 35, 0.9);
    border: 1px solid var(--border-subtle);
    padding: 0.35rem;
    border-radius: 14px;
    width: fit-content;
    margin-bottom: 1.4rem;
}
.stTabs [data-baseweb="tab"] {
    height: 40px;
    border-radius: 10px !important;
    padding: 0 1.25rem !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    color: #94A3B8 !important;
    background-color: transparent !important;
    border: none !important;
    transition: all 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #F8FAFC !important;
    background-color: rgba(255, 255, 255, 0.04) !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #10B981, #059669) !important;
    color: #03150E !important;
    box-shadow: 0 4px 16px rgba(16, 185, 129, 0.32);
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* File Uploader Dark Glass */
[data-testid="stFileUploader"] label {
    color: #CBD5E1 !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    margin-bottom: 0.4rem;
}
[data-testid="stFileUploaderDropzone"] {
    background: rgba(15, 23, 35, 0.72) !important;
    border: 1.5px dashed rgba(148, 163, 184, 0.28) !important;
    border-radius: 16px !important;
    padding: 1.35rem 1.5rem !important;
    transition: all 0.25s ease !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #10B981 !important;
    background: rgba(16, 185, 129, 0.06) !important;
    box-shadow: 0 0 28px rgba(16, 185, 129, 0.12);
}
[data-testid="stFileUploaderDropzone"] button {
    background: rgba(16, 185, 129, 0.14) !important;
    color: #6EE7B7 !important;
    border: 1px solid rgba(16, 185, 129, 0.35) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
[data-testid="stFileUploaderDropzone"] button:hover {
    background: #10B981 !important;
    color: #03150E !important;
}

/* Container Border Native (Untuk Gambar & Tabel Evaluasi) */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-glass) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 18px !important;
    padding: 1.15rem 1.25rem !important;
    backdrop-filter: blur(12px);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
}

/* Kartu Konten Glassmorphism */
.glass-card {
    background: var(--bg-glass);
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 1.55rem 1.7rem;
    backdrop-filter: blur(12px);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    margin-bottom: 1rem;
}
.result-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.3);
    color: #34D399;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.7rem;
}
.result-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.95rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.02em;
    margin: 0 0 0.25rem 0;
    line-height: 1.18;
}
.result-sub {
    font-size: 0.88rem;
    color: var(--text-secondary);
    margin-bottom: 1.25rem;
}

/* Confidence Bar Neon-Smooth */
.conf-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 0.83rem;
    font-weight: 600;
    color: #CBD5E1;
    margin-bottom: 0.45rem;
}
.conf-score-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 600;
    color: #34D399;
}
.conf-track {
    width: 100%;
    height: 10px;
    background-color: rgba(255, 255, 255, 0.07);
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 1.25rem;
}
.conf-fill {
    height: 100%;
    background: linear-gradient(90deg, #10B981 0%, #06B6D4 100%);
    border-radius: 999px;
    box-shadow: 0 0 14px rgba(16, 185, 129, 0.55);
}

/* Grid Info Perjalanan */
.travel-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.9rem;
    margin-top: 1.1rem;
}
@media (max-width: 768px) {
    .travel-grid { grid-template-columns: 1fr; }
}
.travel-box {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-top: 2px solid rgba(16, 185, 129, 0.45);
    border-radius: 13px;
    padding: 0.95rem 1.05rem;
}
.travel-box-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #34D399;
    margin-bottom: 0.4rem;
}
.travel-box-text {
    font-size: 0.85rem;
    line-height: 1.55;
    color: #CBD5E1;
}

/* Probabilitas Horizontal */
.section-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #94A3B8;
    margin-bottom: 1rem;
}
.prob-row {
    margin-bottom: 0.72rem;
}
.prob-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    margin-bottom: 0.28rem;
}
.prob-pct {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
}
.prob-bar-bg {
    width: 100%;
    height: 7px;
    background-color: rgba(255, 255, 255, 0.06);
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
    background: var(--bg-glass);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.2rem 1.3rem;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, #10B981, #06B6D4);
    opacity: 0.75;
}
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(16, 185, 129, 0.35);
}
.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    font-weight: 600;
}
.kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 0.3rem;
    letter-spacing: -0.02em;
}
.kpi-note {
    font-size: 0.77rem;
    color: #34D399;
    margin-top: 0.2rem;
}

/* Gambar & Grafik */
[data-testid="stImage"] img {
    border-radius: 12px !important;
    border: 1px solid rgba(148, 163, 184, 0.14);
}
[data-testid="stCaptionContainer"] {
    color: #94A3B8 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.75rem !important;
}

/* Empty State Modern */
.empty-state {
    background: var(--bg-glass);
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 2.6rem 2rem;
    text-align: center;
    margin-top: 1.1rem;
}
.empty-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 48px;
    height: 48px;
    border-radius: 14px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.28);
    color: #34D399;
    font-size: 1.25rem;
    margin-bottom: 0.9rem;
}
.empty-state h4 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.2rem;
    color: #F8FAFC;
    margin: 0 0 0.45rem 0;
}
.empty-state p {
    color: #94A3B8;
    font-size: 0.9rem;
    line-height: 1.6;
    max-width: 540px;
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
        "perlengkapan": "Jaket windproof berlapis, sepatu trekking anti-selip, air minum cukup, senter kepala, dan pelindung cuaca.",
    },
    "glacier": {
        "nama": "Gletser & Pegunungan Salju",
        "en": "Glacier & Alpine Snow",
        "deskripsi": "Kawasan bersuhu dingin ekstrem dengan hamparan salju abadi, lembah es, dan cahaya pantulan yang terang.",
        "aktivitas": "Ekspedisi salju berpemandu, fotografi lanskap musim dingin, wisata kereta gantung, atau olahraga ski.",
        "perlengkapan": "Lapisan pakaian thermal, jaket insulated, sarung tangan tahan air, kacamata anti-UV, dan sepatu bergerigi.",
    },
    "forest": {
        "nama": "Hutan & Kawasan Hijau",
        "en": "Forest & Woodland",
        "deskripsi": "Area pepohonan lebat dengan kanopi rindang, kelembapan alami tinggi, dan ekosistem flora-fauna yang tenang.",
        "aktivitas": "Jalan santai di jalur ekowisata, pengamatan burung, forest bathing, serta berkemah di area resmi.",
        "perlengkapan": "Losion anti-serangga, celana panjang nyaman, jas hujan ringan, botol minum isi ulang, dan kotak P3K ringkas.",
    },
    "sea": {
        "nama": "Laut & Pesisir Pantai",
        "en": "Sea & Coastal View",
        "deskripsi": "Destinasi garis pantai dengan cakrawala terbuka, angin laut, serta perpaduan warna biru perairan dan langit.",
        "aktivitas": "Relaksasi tepi pantai, snorkeling, berlayar ringan, serta menikmati panorama matahari terbenam.",
        "perlengkapan": "Tabir surya SPF tinggi, kacamata hitam, pakaian berbahan ringan, topi lebar, dan tas tahan cipratan air.",
    },
    "buildings": {
        "nama": "Arsitektur & Wisata Kota",
        "en": "Urban Architecture & Buildings",
        "deskripsi": "Kawasan perkotaan dengan deretan bangunan modern maupun bersejarah, pusat kebudayaan, dan landmark ikonik.",
        "aktivitas": "Tur jalan kaki arsitektur, kunjungan museum atau galeri, fotografi urban, dan wisata kuliner kota.",
        "perlengkapan": "Sepatu jalan kaki yang empuk, tas selempang aman, power bank, dan peta transportasi publik lokal.",
    },
    "street": {
        "nama": "Koridor Jalan & Ruang Publik",
        "en": "City Street & Promenade",
        "deskripsi": "Ruang jalanan perkotaan yang hidup dengan dinamika aktivitas lokal, deretan toko, kafe, dan kehidupan sehari-hari.",
        "aktivitas": "Eksplorasi kuliner jalanan, street photography, berbelanja kerajinan lokal, dan menyusuri distrik tua.",
        "perlengkapan": "Pakaian kasual nyaman, uang tunai secukupnya untuk UMKM lokal, dan kewaspadaan terhadap lalu lintas sekitar.",
    },
}


# ==========================================================
# 4. LOAD MODEL & PREDIKSI (SISTEM TETAP UTUH)
# ==========================================================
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
    render_html(
        """
        <div class="sidebar-logo-row">
            <div class="sidebar-logo-mark">▲</div>
            <div class="sidebar-brand">VistaLens AI</div>
        </div>
        <div class="sidebar-tag">Travel Landscape Intelligence</div>
        """
    )

    render_html(
        """
        <div class="sidebar-card">
            <div class="sidebar-card-title">Tentang Aplikasi</div>
            Sistem klasifikasi foto pemandangan destinasi wisata berbasis <em>Deep Learning</em> menggunakan arsitektur <strong>MobileNetV2 (Fine-Tuned)</strong> yang dibandingkan dengan <strong>Custom CNN</strong>.
        </div>
        """
    )

    pills_html = "".join(
        f'<span class="cat-pill">{info["nama"]}</span>'
        for info in DESTINATION_INFO.values()
    )
    render_html(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-card-title">6 Kategori Lanskap</div>
            <div>{pills_html}</div>
        </div>
        """
    )

    model, class_names, active_model_path = load_resources()

    if active_model_path:
        status_html = (
            f'<div class="status-row">'
            f'<span class="status-dot"></span>'
            f'<span>Aktif &bull; <span class="mono-code">{active_model_path.name}</span></span>'
            f"</div>"
        )
    else:
        status_html = (
            '<div class="status-row">'
            '<span class="status-dot-err"></span>'
            "<span>Model belum ditemukan</span>"
            "</div>"
        )

    render_html(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-card-title">Status Model</div>
            {status_html}
        </div>
        <div style="font-family:'JetBrains Mono', monospace; font-size:0.7rem; color:#64748B; margin-top:1.1rem; line-height:1.6;">
            UAP Pembelajaran Mesin 2026<br>
            Tema: Travel &bull; Intel Image Classification
        </div>
        """
    )

# ==========================================================
# 6. HERO BANNER
# ==========================================================
render_html(
    """
    <div class="hero-banner">
        <div class="hero-top-row">
            <div class="hero-eyebrow">● Deep Learning &bull; Computer Vision</div>
            <div class="hero-chips">
                <span class="hero-chip">MobileNetV2 Fine-Tuned</span>
                <span class="hero-chip">6 Classes</span>
                <span class="hero-chip">160×160 px</span>
            </div>
        </div>
        <h1 class="hero-title">VistaLens Landscape Classifier</h1>
        <p class="hero-desc">
            Identifikasi karakter lanskap destinasi wisata secara instan dari sebuah foto—mulai dari pegunungan, gletser, hutan, pesisir laut, hingga ruang kota—dilengkapi analisis probabilitas, panduan persiapan perjalanan, dan dasbor evaluasi model.
        </p>
    </div>
    """
)

# Validasi ketersediaan model dengan panduan diagnosis yang jelas
if model is None:
    st.error("File model `.keras` belum ditemukan oleh aplikasi.")
    models_dir = BASE_DIR / "models"
    found_in_root = [p.name for p in BASE_DIR.iterdir()] if BASE_DIR.exists() else []
    found_in_models = (
        [p.name for p in models_dir.iterdir()]
        if models_dir.exists()
        else ["(folder models/ belum ada)"]
    )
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
        "Unggah foto pemandangan wisata (JPG, JPEG, atau PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col_img, col_res = st.columns([1, 1.28], gap="large")

        with col_img:
            with st.container(border=True):
                render_html('<div class="section-eyebrow">Pratinjau Foto Masukan</div>')
                st.image(image, use_container_width=True)
                w, h = image.size
                st.caption(f"Berkas: {uploaded_file.name}  •  Resolusi: {w} × {h} px")

        with col_res:
            with st.spinner("Menganalisis pola visual lanskap..."):
                pred_label, confidence, all_probs = predict_image(
                    model, image, class_names
                )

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
            render_html(
                f"""
                <div class="glass-card">
                    <div class="result-badge">✦ Kategori Terdeteksi</div>
                    <div class="result-title">{info['nama']}</div>
                    <div class="result-sub">{info['en']} &bull; Kelas dataset: <span class="mono-code">{pred_label}</span></div>
                    <div class="conf-header">
                        <span>Tingkat Keyakinan Model</span>
                        <span class="conf-score-num">{confidence:.2f}%</span>
                    </div>
                    <div class="conf-track">
                        <div class="conf-fill" style="width: {min(confidence, 100):.2f}%;"></div>
                    </div>
                    <p style="font-size:0.91rem; line-height:1.65; color:#CBD5E1; margin-bottom:0.4rem;">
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
                """
            )

            # Distribusi probabilitas kustom
            prob_items = sorted(
                [(c, float(p) * 100.0) for c, p in zip(class_names, all_probs)],
                key=lambda item: item[1],
                reverse=True,
            )
            bars_html = ""
            for idx, (cls_key, pct) in enumerate(prob_items):
                label_display = DESTINATION_INFO.get(cls_key, {}).get(
                    "nama", cls_key.title()
                )
                bar_bg = (
                    "linear-gradient(90deg, #10B981, #06B6D4)"
                    if idx == 0
                    else "#334155"
                )
                text_color = "#F8FAFC" if idx == 0 else "#94A3B8"
                weight = "600" if idx == 0 else "400"
                bars_html += (
                    f'<div class="prob-row">'
                    f'<div class="prob-meta" style="font-weight:{weight}; color:{text_color};">'
                    f"<span>{label_display}</span>"
                    f'<span class="prob-pct">{pct:.2f}%</span>'
                    f"</div>"
                    f'<div class="prob-bar-bg">'
                    f'<div class="prob-bar-fg" style="width:{min(pct, 100):.2f}%; background:{bar_bg};"></div>'
                    f"</div>"
                    f"</div>"
                )

            render_html(
                f"""
                <div class="glass-card">
                    <div class="section-eyebrow">Distribusi Probabilitas Seluruh Kelas</div>
                    {bars_html}
                </div>
                """
            )
    else:
        render_html(
            """
            <div class="empty-state">
                <div class="empty-icon">▲</div>
                <h4>Siap Menganalisis Foto Destinasi</h4>
                <p>
                    Pilih atau seret satu foto pemandangan (gunung, gletser, hutan, pantai, bangunan, atau jalanan kota) pada kotak unggah di atas untuk melihat klasifikasi AI beserta rekomendasi perjalanannya.
                </p>
            </div>
            """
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
        mob_f1 = (
            f"{mob_row.iloc[0]['F1-Score (Macro)']:.2f}%"
            if not mob_row.empty
            else "-"
        )
        gain = (
            f"+{(mob_row.iloc[0]['Accuracy'] - cnn_row.iloc[0]['Accuracy']):.2f}%"
            if (not mob_row.empty and not cnn_row.empty)
            else "-"
        )

        render_html(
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
            """
        )

        with st.container(border=True):
            render_html(
                '<div class="section-eyebrow">Ringkasan Metrik Evaluasi pada Data Uji (seg_test)</div>'
            )
            st.dataframe(df_metrics, use_container_width=True, hide_index=True)
    else:
        st.warning("File `model_metrics.json` belum ditemukan di folder utama proyek.")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Galeri Visualisasi Evaluasi
    col_l, col_r = st.columns(2, gap="large")
    img_comp = find_asset_file("model_comparison.png")
    img_curve = find_asset_file("training_curves.png")
    img_cm_cnn = find_asset_file("cm_cnn.png")
    img_cm_mob = find_asset_file("cm_mobilenet.png")

    with col_l:
        if img_comp:
            with st.container(border=True):
                render_html(
                    '<div class="section-eyebrow">Perbandingan Metrik Evaluasi (%)</div>'
                )
                st.image(str(img_comp), use_container_width=True)
        if img_cm_cnn:
            with st.container(border=True):
                render_html(
                    '<div class="section-eyebrow">Confusion Matrix — Custom CNN</div>'
                )
                st.image(str(img_cm_cnn), use_container_width=True)

    with col_r:
        if img_curve:
            with st.container(border=True):
                render_html(
                    '<div class="section-eyebrow">Kurva Pelatihan & Validasi</div>'
                )
                st.image(str(img_curve), use_container_width=True)
        if img_cm_mob:
            with st.container(border=True):
                render_html(
                    '<div class="section-eyebrow">Confusion Matrix — MobileNetV2</div>'
                )
                st.image(str(img_cm_mob), use_container_width=True)