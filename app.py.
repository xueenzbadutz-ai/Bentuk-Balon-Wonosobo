# -*- coding: utf-8 -*-
"""
Kalkulator Pola & 3D Balon Udara Tradisional
=============================================
Aplikasi Streamlit untuk menghitung pola potong (mal) kertas, simulasi 3D,
dan panduan perakitan balon udara kertas tradisional.

Catatan teknis / asumsi yang didokumentasikan secara terbuka di dalam aplikasi:
- Densitas angkat udara panas dataran tinggi diasumsikan ~0,22 kg/m3 (sesuai spesifikasi).
- Kapasitas tahan aman per orang penahan diasumsikan 5 kg gaya angkat per orang
  (asumsi ergonomi lapangan yang bisa diubah di kode bila ada data lapangan lebih akurat).
- Untuk sumber "Foto Asli Lapangan", koreksi proyeksi dilakukan dengan pendekatan
  linierisasi sudut dongak kamera (bukan rekonstruksi fotogrametri penuh), karena
  parameter kamera presisi (intrinsic) tidak tersedia dari satu foto saja.
- Kalibrasi skala piksel->meter untuk gambar (sketsa/foto) memakai tinggi lajur (H)
  yang diinput pengguna sebagai referensi tinggi total profil pada gambar.

Semua perhitungan geometri inti (integrasi panjang busur, interpolasi profil,
integrasi volume) memakai NumPy float64 + SciPy (PchipInterpolator, scipy.integrate).
"""

import io
import math
from datetime import datetime

import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)
from scipy.interpolate import PchipInterpolator
from scipy import integrate
import cv2
from PIL import Image

from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.lib.units import cm as CM
from reportlab.lib.pagesizes import A4

# =====================================================================================
# KONSTANTA & ASUMSI FISIKA / ERGONOMI
# =====================================================================================
LIFT_DENSITY_KG_M3 = 0.22          # daya angkat udara panas dataran tinggi (kg per m3)
HOLD_CAPACITY_PER_PERSON_KG = 22.0  # asumsi gaya angkat aman yang bisa ditahan 1 orang jongkok (kg)
MOUTH_PER_PERSON_CM = 45.0         # keliling mulut per orang penahan (ergonomi jongkok)
SEAM_CM = 1.0                      # kampuh lem per sisi (kiri/kanan)
TOTAL_CLOSURE_CM = 2.0             # lebar potong total ujung atas/bawah (0 bersih + 1+1 kampuh)

PAPER_MODES = {
    "150 cm": {"W_max": 147.0, "H_bar": 100.0},
    "100 cm": {"W_max": 99.0, "H_bar": 75.0},
    "75 cm":  {"W_max": 74.0, "H_bar": 100.0},
}

K_EVEN_OPTIONS = [2, 4, 6, 8, 10, 12, 14, 18, 20, 22, 24, 26]
K_ODD_OPTIONS = ["BEBAS", 3, 5, 7, 9, 11, 13, 15, 17, 19]

# Profil 5 bentuk klasik tradisional: titik kendali (z_norm 0..1 bawah->atas, r_norm 0..1)
# serta rasio diameter-maks terhadap tinggi (aspect ratio) yang representatif.
CLASSIC_SHAPES = {
    "1. Bohlam Standar": {
        "pts": [(0.0, 0.05), (0.05, 0.25), (0.15, 0.55), (0.30, 0.85), (0.45, 1.0),
                (0.60, 0.95), (0.75, 0.75), (0.88, 0.45), (1.0, 0.07)],
        "aspect": 0.62,
    },
    "2. Gendut/Bawang": {
        "pts": [(0.0, 0.04), (0.05, 0.30), (0.15, 0.65), (0.25, 0.92), (0.35, 1.0),
                (0.50, 0.90), (0.65, 0.70), (0.80, 0.45), (0.92, 0.22), (1.0, 0.05)],
        "aspect": 0.75,
    },
    "3. Lonjong Tinggi": {
        "pts": [(0.0, 0.05), (0.08, 0.35), (0.20, 0.65), (0.35, 0.85), (0.5, 0.92),
                (0.65, 0.85), (0.80, 0.65), (0.92, 0.35), (1.0, 0.06)],
        "aspect": 0.45,
    },
    "4. Bahu Lebar": {
        "pts": [(0.0, 0.05), (0.05, 0.45), (0.12, 0.80), (0.20, 0.98), (0.30, 1.0),
                (0.45, 0.92), (0.60, 0.75), (0.75, 0.55), (0.88, 0.32), (1.0, 0.06)],
        "aspect": 0.70,
    },
    "5. Kapsul Peluru": {
        "pts": [(0.0, 0.06), (0.06, 0.55), (0.15, 0.90), (0.25, 1.0), (0.55, 1.0),
                (0.70, 0.90), (0.85, 0.60), (0.95, 0.30), (1.0, 0.08)],
        "aspect": 0.55,
    },
}

N_SAMPLES = 400  # resolusi sampling profil sepanjang tinggi

# =====================================================================================
# STATE AWAL
# =====================================================================================
def init_state():
    defaults = {
        "theme": "light",
        "step": 1,
        "shape_source": None,
        "uploaded_img_bytes": None,
        "classic_shape": None,
        "leaf_height_m": 14.5,
        "paper_mode": "150 cm",
        "crown_type": None,
        "parity": None,
        "K": None,
        "factor_R": 1.00,
        "sym_mode": "Polos",
        "profile_z": None,   # 0..1 bawah->atas
        "profile_r_cm": None,  # radius aktual (cm) sudah termasuk tinggi lajur asli (belum Faktor_R)
        "calc_done": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def goto(step):
    st.session_state.step = step


# =====================================================================================
# TEMA / CSS
# =====================================================================================
def inject_theme_css():
    dark = st.session_state.theme == "dark"
    if dark:
        bg = "#0e1117"; fg = "#f0f2f6"; card = "#1b1f27"; accent = "#f2c14e"
    else:
        bg = "#ffffff"; fg = "#1a1a1a"; card = "#f5f6f8"; accent = "#2563eb"
    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {bg}; color: {fg}; }}
        div[data-testid="stVerticalBlock"] .stMarkdown, p, li, span {{ color: {fg}; }}
        .bu-card {{
            background-color: {card}; border-radius: 10px; padding: 1rem 1.2rem;
            border: 1px solid rgba(128,128,128,0.25); margin-bottom: 0.8rem;
        }}
        .bu-header {{
            display:flex; justify-content:space-between; align-items:center;
            padding: 0.4rem 0 0.8rem 0;
        }}
        .bu-accent {{ color: {accent}; font-weight: 700; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def theme_toggle_header():
    c1, c2 = st.columns([6, 1])
    with c1:
        st.markdown(
            '<div class="bu-header"><h2 class="bu-accent">🎈 Kalkulator Pola & 3D Balon Udara Tradisional</h2></div>',
            unsafe_allow_html=True,
        )
    with c2:
        label = "☀️ Mode Terang" if st.session_state.theme == "dark" else "🌙 Mode Gelap"
        if st.button(label, key="theme_toggle_btn"):
            st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
            st.rerun()


# =====================================================================================
# GEOMETRI PROFIL
# =====================================================================================
def build_profile_interpolator(pts):
    z = np.array([p[0] for p in pts], dtype=np.float64)
    r = np.array([p[1] for p in pts], dtype=np.float64)
    order = np.argsort(z)
    return PchipInterpolator(z[order], r[order])


def classic_profile_curve(name, n=200):
    spec = CLASSIC_SHAPES[name]
    f = build_profile_interpolator(spec["pts"])
    z = np.linspace(0.0, 1.0, n)
    r = np.clip(f(z), 0.0, None)
    return z, r


def render_classic_preview_fig(name):
    z, r = classic_profile_curve(name)
    fig, ax = plt.subplots(figsize=(1.6, 2.6), dpi=110)
    ax.plot(r, z, color="#2563eb", lw=2)
    ax.plot(-r, z, color="#2563eb", lw=2)
    ax.fill_betweenx(z, -r, r, color="#93c5fd", alpha=0.5)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")
    ax.set_title(name.split(". ", 1)[-1], fontsize=8)
    fig.tight_layout(pad=0.2)
    return fig


def extract_profile_from_image(file_bytes, height_m, is_photo):
    """
    Ekstraksi profil setengah-lebar R(z) dari gambar sketsa datar atau foto lapangan.
    Mengembalikan (z_norm 0..1 bawah->atas, r_actual_cm) hasil kalibrasi memakai height_m.
    """
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Gambar tidak dapat dibaca. Pastikan format PNG/JPG valid.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h_px, w_px = gray.shape

    if is_photo:
        # Segmentasi kontras langit vs balon: threshold Otsu + morphology untuk
        # merapikan tepi (mengurangi noise langit berawan).
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Balon biasanya lebih gelap/terang kontras dari langit; pilih komponen
        # terbesar sebagai objek balon (bisa polaritas 0/1, cek keduanya).
        mask_inv = cv2.bitwise_not(mask)
        cnts_a, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts_b, _ = cv2.findContours(mask_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts = (cnts_a or []) + (cnts_b or [])
    else:
        # Sketsa datar: deteksi tepi/kontur garis gambar tangan terhadap latar polos.
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blur, 40, 140)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not cnts:
        raise ValueError("Kontur balon tidak terdeteksi pada gambar. Coba foto/sketsa dengan latar lebih kontras.")

    main_cnt = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(main_cnt)
    if h < 10 or w < 10:
        raise ValueError("Kontur terdeteksi terlalu kecil, periksa kembali gambar.")

    # Koreksi kemiringan sumbu: luruskan berdasarkan sudut kemiringan garis tengah
    # (fit garis tengah massa kontur per baris terhadap vertikal).
    cnt_pts = main_cnt.reshape(-1, 2)
    rows_unique = np.unique(cnt_pts[:, 1])
    centers = []
    for ry in rows_unique:
        xs = cnt_pts[cnt_pts[:, 1] == ry][:, 0]
        centers.append((ry, 0.5 * (xs.min() + xs.max())))
    centers = np.array(centers, dtype=np.float64)
    if len(centers) >= 2:
        slope, intercept = np.polyfit(centers[:, 0], centers[:, 1], 1)
    else:
        slope, intercept = 0.0, float(np.mean(cnt_pts[:, 0]))
    tilt_angle_rad = math.atan(slope)

    M = cv2.getRotationMatrix2D((w_px / 2, h_px / 2), math.degrees(tilt_angle_rad), 1.0)
    mask_img = np.zeros_like(gray)
    cv2.drawContours(mask_img, [main_cnt], -1, 255, thickness=cv2.FILLED)
    mask_rot = cv2.warpAffine(mask_img, M, (w_px, h_px))
    ys, xs = np.where(mask_rot > 0)
    if len(ys) == 0:
        raise ValueError("Gagal meluruskan sumbu kontur balon.")
    y_top, y_bot = ys.min(), ys.max()
    axis_x = 0.5 * (xs.min() + xs.max())

    rows = np.arange(y_top, y_bot + 1)
    half_widths = np.zeros(len(rows), dtype=np.float64)
    for i, ry in enumerate(rows):
        xs_row = np.where(mask_rot[ry, :] > 0)[0]
        if len(xs_row) > 0:
            half_widths[i] = max(abs(xs_row.max() - axis_x), abs(axis_x - xs_row.min()))
        else:
            half_widths[i] = 0.0

    # Curve fairing: penghalus getaran tangan / noise tepi dengan filter rata-rata
    # bergerak ringan sebelum interpolasi Pchip.
    if len(half_widths) > 9:
        kernel = np.ones(9) / 9.0
        half_widths = np.convolve(half_widths, kernel, mode="same")

    z_img = 1.0 - (rows - y_top) / float(y_bot - y_top)  # 1=atas (ry kecil), 0=bawah
    order = np.argsort(z_img)
    z_img = z_img[order]
    half_widths = half_widths[order]

    px_to_m = height_m / float(y_bot - y_top)

    if is_photo:
        # Koreksi invers proyeksi perspektif sederhana: kompensasi sudut dongak
        # kamera HP (lensa ~26mm setara, jarak ambil 35-45 m dari tanah) dengan
        # melinierkan faktor pembesaran vertikal sepanjang tinggi objek, sehingga
        # profil mendekati tampak ortografis (sejajar 1:1). Asumsi sudut dongak
        # efektif diestimasi dari rasio lebar-dasar terhadap lebar puncak kontur
        # mentah (pendekatan, bukan fotogrametri presisi).
        assumed_elev_deg = 12.0  # asumsi sudut dongak kamera tipikal (foto dari tanah)
        elev = math.radians(assumed_elev_deg)
        # faktor koreksi naik mendekati puncak (bagian atas tampak lebih "terpampat"
        # oleh perspektif dongak, maka sedikit diperbesar secara proporsional).
        corr = 1.0 + (1.0 - z_img) * math.tan(elev) * 0.15
        half_widths = half_widths * corr

    r_actual_cm = half_widths * px_to_m * 100.0  # ke cm
    return z_img, r_actual_cm


def resample_profile(z, r_cm, n=N_SAMPLES):
    f = build_profile_interpolator(list(zip(z, r_cm / max(r_cm.max(), 1e-9))))
    z_s = np.linspace(0.0, 1.0, n)
    r_norm_s = np.clip(f(z_s), 0.0, None)
    r_cm_s = r_norm_s * r_cm.max()
    return z_s, r_cm_s


# =====================================================================================
# MESIN PERHITUNGAN POLA (MAL) & FISIKA
# =====================================================================================
def compute_full_profile_cm(height_m, factor_R):
    """Mengembalikan z (0..1 bawah->atas), R aktual (cm, sudah dikali Faktor_R)."""
    src = st.session_state.shape_source
    if src == "5 Bentuk Klasik Tradisional":
        name = st.session_state.classic_shape
        spec = CLASSIC_SHAPES[name]
        f = build_profile_interpolator(spec["pts"])
        z = np.linspace(0.0, 1.0, N_SAMPLES)
        r_norm = np.clip(f(z), 0.0, None)
        # spec["aspect"] = rasio DIAMETER maksimum terhadap tinggi -> radius = aspect/2 * H
        r_max_cm = (spec["aspect"] / 2.0) * height_m * 100.0
        r_cm = r_norm * r_max_cm
    else:
        z_raw, r_cm_raw = st.session_state.profile_z, st.session_state.profile_r_cm
        z, r_cm = resample_profile(z_raw, r_cm_raw, N_SAMPLES)
    return z, r_cm * factor_R


def meridian_arc_length_cm(z_norm, r_cm, height_m):
    """Panjang busur meridian kumulatif (cm) dari bawah (s=0) ke atas, integrasi eksak
    ds = sqrt(dR^2 + dZ^2) memakai scipy.integrate (trapesium kumulatif pada sampel padat)."""
    z_cm = z_norm * height_m * 100.0
    dz = np.gradient(z_cm)
    dr = np.gradient(r_cm)
    ds = np.sqrt(dz ** 2 + dr ** 2)
    s_cum = integrate.cumulative_trapezoid(ds, initial=0.0)
    return s_cum  # cm, index 0 = bawah


def widest_gore_width_cm(r_cm, N):
    r_max = float(np.max(r_cm))
    return 2.0 * r_max * math.sin(math.pi / N)


def candidate_N_list(parity, K):
    if parity == "GENAP":
        base = []
        n = K
        while n <= 400:
            base.append(n)
            n += K
        return base
    else:
        if K == "BEBAS":
            return list(range(3, 401, 2))
        else:
            return [K]


def optimize_N(r_cm, parity, K, W_max):
    candidates = candidate_N_list(parity, K)
    chosen = None
    for N in candidates:
        total_w = widest_gore_width_cm(r_cm, N) + TOTAL_CLOSURE_CM
        if total_w <= W_max:
            chosen = N
            break
    if chosen is None:
        chosen = candidates[-1]  # fallback: N terbesar yang tersedia
    total_w_chosen = widest_gore_width_cm(r_cm, chosen) + TOTAL_CLOSURE_CM
    gap = W_max - total_w_chosen
    suggest_h = None
    if gap > 5.0:
        suggest_h = st.session_state.leaf_height_m * (W_max - TOTAL_CLOSURE_CM) / (
            total_w_chosen - TOTAL_CLOSURE_CM
        )
    return chosen, total_w_chosen, gap, suggest_h


def compute_volume_m3(z_norm, r_cm, height_m):
    r_m = r_cm / 100.0
    z_m = z_norm * height_m
    integrand = math.pi * r_m ** 2
    vol = integrate.simpson(integrand, x=z_m)
    return float(vol)


def compute_centroid_z(z_norm, weight, height_m):
    z_m = z_norm * height_m
    num = integrate.simpson(z_m * weight, x=z_m)
    den = integrate.simpson(weight, x=z_m)
    return float(num / den) if den > 0 else 0.0


def compute_physics(z_norm, r_cm, height_m):
    vol = compute_volume_m3(z_norm, r_cm, height_m)
    lift_kg = vol * LIFT_DENSITY_KG_M3
    n_orang = max(4, math.ceil(lift_kg / HOLD_CAPACITY_PER_PERSON_KG))
    keliling_mulut = n_orang * MOUTH_PER_PERSON_CM
    diameter_mulut = keliling_mulut / math.pi

    # Cari ketinggian potong dari BAWAH: telusuri hanya pada segmen menaik
    # (dari ujung bawah/neka sampai titik radius terbesar), temukan posisi
    # pertama di mana diameter profil sudah mencapai diameter_mulut target.
    diam_profile = 2.0 * r_cm
    idx_peak = int(np.argmax(r_cm))
    rising_diam = diam_profile[: idx_peak + 1]
    idx_candidates = np.where(rising_diam >= diameter_mulut)[0]
    warning_mulut = None
    if len(idx_candidates) > 0:
        idx_cut = int(idx_candidates.min())
    else:
        # target lebih besar dari diameter maksimum balon: pakai titik radius terbesar
        idx_cut = idx_peak
        warning_mulut = (
            "Diameter mulut aman yang dibutuhkan melebihi diameter maksimum balon; "
            "dipakai titik radius terbesar sebagai pendekatan. Pertimbangkan menambah "
            "jumlah penahan di luar keliling mulut atau menyesuaikan desain."
        )
    cut_height_from_bottom_m = z_norm[idx_cut] * height_m
    diameter_jadi = diam_profile[idx_cut]
    keliling_jadi = math.pi * diameter_jadi

    # Stabilitas: pusat gaya apung (centroid volume) vs pusat berat kertas
    # (centroid luas permukaan lateral dA/dz = 2*pi*R*sqrt(1+(dR/dz)^2), sebanding
    # massa kertas per elemen tinggi, memakai turunan dR/dz eksak terhadap z aktual).
    r_m = r_cm / 100.0
    z_m = z_norm * height_m
    drdz = np.gradient(r_m, z_m)
    weight_vol = math.pi * r_m ** 2
    weight_area = 2 * math.pi * r_m * np.sqrt(1.0 + drdz ** 2)
    cb_z = compute_centroid_z(z_norm, weight_vol, height_m)
    cg_z = compute_centroid_z(z_norm, weight_area, height_m)
    stabil = cg_z <= cb_z

    return {
        "volume_m3": vol,
        "lift_kg": lift_kg,
        "n_orang": n_orang,
        "keliling_mulut_aman": keliling_mulut,
        "diameter_mulut_aman": diameter_mulut,
        "cut_height_from_bottom_m": cut_height_from_bottom_m,
        "diameter_jadi_cm": diameter_jadi,
        "keliling_jadi_cm": keliling_jadi,
        "cb_z_m": cb_z,
        "cg_z_m": cg_z,
        "stabil": stabil,
        "warning_mulut": warning_mulut,
    }


def string_recommendation(H_m, W_bersih_cm, paper_mode):
    if H_m <= 7:
        tipe = "Tanpa benang (cukup lem agar ringan terbang)"
    elif H_m <= 12:
        tipe = "Benang jahit katun/nilon tipis"
    elif H_m <= 17:
        tipe = "Benang kasur/layangan tebal + cincin rotan mulut"
    else:
        tipe = "Benang bangunan/nilon kuat + cincin bambu mulut"

    perlu_tengah = False
    keterangan_tengah = "Tidak perlu benang tengah (cukup benang kampuh sambungan utama)."
    if paper_mode == "150 cm" and W_bersih_cm > 115 and H_m >= 16:
        perlu_tengah = True
        keterangan_tengah = "WAJIB pasang 1 benang pengaman tambahan di sela as tengah daun."
    elif paper_mode == "100 cm" and 85 < W_bersih_cm <= 115 and H_m >= 20:
        perlu_tengah = True
        keterangan_tengah = "Disarankan pasang benang tengah tambahan."
    elif paper_mode == "75 cm":
        keterangan_tengah = "Tidak perlu benang tengah pada tinggi berapa pun (cukup benang kampuh sambungan utama)."

    return tipe, perlu_tengah, keterangan_tengah


def estimate_string_length_m(N, H_m, perlu_tengah):
    main = N * H_m * 1.15  # +15% kelonggaran simpul/ikatan
    tengah = (N / 2.0) * H_m * 0.6 if perlu_tengah else 0.0
    return main + tengah


def estimate_paper_sheets(N, s_total_cm, w_avg_cm, H_bar):
    gore_area_cm2 = s_total_cm * w_avg_cm
    total_area_cm2 = gore_area_cm2 * N
    sheet_area_cm2 = 75.0 * 100.0
    sheets = total_area_cm2 / sheet_area_cm2
    sheets_with_buffer = sheets * 1.05
    return total_area_cm2 / 10000.0, sheets_with_buffer


# =====================================================================================
# BENTUK MAL (POLA) 2D UNTUK DIGAMBAR / PDF
# =====================================================================================
def build_gore_outline(z_norm, r_cm, s_cm, N, crown_type, height_m):
    """Menghasilkan koordinat (x,y) setengah-mal (akan dicerminkan) dalam cm,
    sumbu y = posisi sepa# -*- coding: utf-8 -*-
"""
Kalkulator Pola & 3D Balon Udara Tradisional
=============================================
Aplikasi Streamlit untuk menghitung pola potong (mal) kertas, simulasi 3D,
dan panduan perakitan balon udara kertas tradisional.

Catatan teknis / asumsi yang didokumentasikan secara terbuka di dalam aplikasi:
- Densitas angkat udara panas dataran tinggi diasumsikan ~0,22 kg/m3 (sesuai spesifikasi).
- Kapasitas tahan aman per orang penahan diasumsikan 5 kg gaya angkat per orang
  (asumsi ergonomi lapangan yang bisa diubah di kode bila ada data lapangan lebih akurat).
- Untuk sumber "Foto Asli Lapangan", koreksi proyeksi dilakukan dengan pendekatan
  linierisasi sudut dongak kamera (bukan rekonstruksi fotogrametri penuh), karena
  parameter kamera presisi (intrinsic) tidak tersedia dari satu foto saja.
- Kalibrasi skala piksel->meter untuk gambar (sketsa/foto) memakai tinggi lajur (H)
  yang diinput pengguna sebagai referensi tinggi total profil pada gambar.

Semua perhitungan geometri inti (integrasi panjang busur, interpolasi profil,
integrasi volume) memakai NumPy float64 + SciPy (PchipInterpolator, scipy.integrate).
"""

import io
import math
from datetime import datetime

import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)
from scipy.interpolate import PchipInterpolator
from scipy import integrate
import cv2
from PIL import Image

from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.lib.units import cm as CM
from reportlab.lib.pagesizes import A4

# =====================================================================================
# KONSTANTA & ASUMSI FISIKA / ERGONOMI
# =====================================================================================
LIFT_DENSITY_KG_M3 = 0.22          # daya angkat udara panas dataran tinggi (kg per m3)
HOLD_CAPACITY_PER_PERSON_KG = 22.0  # asumsi gaya angkat aman yang bisa ditahan 1 orang jongkok (kg)
MOUTH_PER_PERSON_CM = 45.0         # keliling mulut per orang penahan (ergonomi jongkok)
SEAM_CM = 1.0                      # kampuh lem per sisi (kiri/kanan)
TOTAL_CLOSURE_CM = 2.0             # lebar potong total ujung atas/bawah (0 bersih + 1+1 kampuh)

PAPER_MODES = {
    "150 cm": {"W_max": 147.0, "H_bar": 100.0},
    "100 cm": {"W_max": 99.0, "H_bar": 75.0},
    "75 cm":  {"W_max": 74.0, "H_bar": 100.0},
}

K_EVEN_OPTIONS = [2, 4, 6, 8, 10, 12, 14, 18, 20, 22, 24, 26]
K_ODD_OPTIONS = ["BEBAS", 3, 5, 7, 9, 11, 13, 15, 17, 19]

# Profil 5 bentuk klasik tradisional: titik kendali (z_norm 0..1 bawah->atas, r_norm 0..1)
# serta rasio diameter-maks terhadap tinggi (aspect ratio) yang representatif.
CLASSIC_SHAPES = {
    "1. Bohlam Standar": {
        "pts": [(0.0, 0.05), (0.05, 0.25), (0.15, 0.55), (0.30, 0.85), (0.45, 1.0),
                (0.60, 0.95), (0.75, 0.75), (0.88, 0.45), (1.0, 0.07)],
        "aspect": 0.62,
    },
    "2. Gendut/Bawang": {
        "pts": [(0.0, 0.04), (0.05, 0.30), (0.15, 0.65), (0.25, 0.92), (0.35, 1.0),
                (0.50, 0.90), (0.65, 0.70), (0.80, 0.45), (0.92, 0.22), (1.0, 0.05)],
        "aspect": 0.75,
    },
    "3. Lonjong Tinggi": {
        "pts": [(0.0, 0.05), (0.08, 0.35), (0.20, 0.65), (0.35, 0.85), (0.5, 0.92),
                (0.65, 0.85), (0.80, 0.65), (0.92, 0.35), (1.0, 0.06)],
        "aspect": 0.45,
    },
    "4. Bahu Lebar": {
        "pts": [(0.0, 0.05), (0.05, 0.45), (0.12, 0.80), (0.20, 0.98), (0.30, 1.0),
                (0.45, 0.92), (0.60, 0.75), (0.75, 0.55), (0.88, 0.32), (1.0, 0.06)],
        "aspect": 0.70,
    },
    "5. Kapsul Peluru": {
        "pts": [(0.0, 0.06), (0.06, 0.55), (0.15, 0.90), (0.25, 1.0), (0.55, 1.0),
                (0.70, 0.90), (0.85, 0.60), (0.95, 0.30), (1.0, 0.08)],
        "aspect": 0.55,
    },
}

N_SAMPLES = 400  # resolusi sampling profil sepanjang tinggi

# =====================================================================================
# STATE AWAL
# =====================================================================================
def init_state():
    defaults = {
        "theme": "light",
        "step": 1,
        "shape_source": None,
        "uploaded_img_bytes": None,
        "classic_shape": None,
        "leaf_height_m": 14.5,
        "paper_mode": "150 cm",
        "crown_type": None,
        "parity": None,
        "K": None,
        "factor_R": 1.00,
        "sym_mode": "Polos",
        "profile_z": None,   # 0..1 bawah->atas
        "profile_r_cm": None,  # radius aktual (cm) sudah termasuk tinggi lajur asli (belum Faktor_R)
        "calc_done": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def goto(step):
    st.session_state.step = step


# =====================================================================================
# TEMA / CSS
# =====================================================================================
def inject_theme_css():
    dark = st.session_state.theme == "dark"
    if dark:
        bg = "#0e1117"; fg = "#f0f2f6"; card = "#1b1f27"; accent = "#f2c14e"
    else:
        bg = "#ffffff"; fg = "#1a1a1a"; card = "#f5f6f8"; accent = "#2563eb"
    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {bg}; color: {fg}; }}
        div[data-testid="stVerticalBlock"] .stMarkdown, p, li, span {{ color: {fg}; }}
        .bu-card {{
            background-color: {card}; border-radius: 10px; padding: 1rem 1.2rem;
            border: 1px solid rgba(128,128,128,0.25); margin-bottom: 0.8rem;
        }}
        .bu-header {{
            display:flex; justify-content:space-between; align-items:center;
            padding: 0.4rem 0 0.8rem 0;
        }}
        .bu-accent {{ color: {accent}; font-weight: 700; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def theme_toggle_header():
    c1, c2 = st.columns([6, 1])
    with c1:
        st.markdown(
            '<div class="bu-header"><h2 class="bu-accent">🎈 Kalkulator Pola & 3D Balon Udara Tradisional</h2></div>',
            unsafe_allow_html=True,
        )
    with c2:
        label = "☀️ Mode Terang" if st.session_state.theme == "dark" else "🌙 Mode Gelap"
        if st.button(label, key="theme_toggle_btn"):
            st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
            st.rerun()


# =====================================================================================
# GEOMETRI PROFIL
# =====================================================================================
def build_profile_interpolator(pts):
    z = np.array([p[0] for p in pts], dtype=np.float64)
    r = np.array([p[1] for p in pts], dtype=np.float64)
    order = np.argsort(z)
    return PchipInterpolator(z[order], r[order])


def classic_profile_curve(name, n=200):
    spec = CLASSIC_SHAPES[name]
    f = build_profile_interpolator(spec["pts"])
    z = np.linspace(0.0, 1.0, n)
    r = np.clip(f(z), 0.0, None)
    return z, r


def render_classic_preview_fig(name):
    z, r = classic_profile_curve(name)
    fig, ax = plt.subplots(figsize=(1.6, 2.6), dpi=110)
    ax.plot(r, z, color="#2563eb", lw=2)
    ax.plot(-r, z, color="#2563eb", lw=2)
    ax.fill_betweenx(z, -r, r, color="#93c5fd", alpha=0.5)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")
    ax.set_title(name.split(". ", 1)[-1], fontsize=8)
    fig.tight_layout(pad=0.2)
    return fig


def extract_profile_from_image(file_bytes, height_m, is_photo):
    """
    Ekstraksi profil setengah-lebar R(z) dari gambar sketsa datar atau foto lapangan.
    Mengembalikan (z_norm 0..1 bawah->atas, r_actual_cm) hasil kalibrasi memakai height_m.
    """
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Gambar tidak dapat dibaca. Pastikan format PNG/JPG valid.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h_px, w_px = gray.shape

    if is_photo:
        # Segmentasi kontras langit vs balon: threshold Otsu + morphology untuk
        # merapikan tepi (mengurangi noise langit berawan).
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Balon biasanya lebih gelap/terang kontras dari langit; pilih komponen
        # terbesar sebagai objek balon (bisa polaritas 0/1, cek keduanya).
        mask_inv = cv2.bitwise_not(mask)
        cnts_a, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts_b, _ = cv2.findContours(mask_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts = (cnts_a or []) + (cnts_b or [])
    else:
        # Sketsa datar: deteksi tepi/kontur garis gambar tangan terhadap latar polos.
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blur, 40, 140)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not cnts:
        raise ValueError("Kontur balon tidak terdeteksi pada gambar. Coba foto/sketsa dengan latar lebih kontras.")

    main_cnt = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(main_cnt)
    if h < 10 or w < 10:
        raise ValueError("Kontur terdeteksi terlalu kecil, periksa kembali gambar.")

    # Koreksi kemiringan sumbu: luruskan berdasarkan sudut kemiringan garis tengah
    # (fit garis tengah massa kontur per baris terhadap vertikal).
    cnt_pts = main_cnt.reshape(-1, 2)
    rows_unique = np.unique(cnt_pts[:, 1])
    centers = []
    for ry in rows_unique:
        xs = cnt_pts[cnt_pts[:, 1] == ry][:, 0]
        centers.append((ry, 0.5 * (xs.min() + xs.max())))
    centers = np.array(centers, dtype=np.float64)
    if len(centers) >= 2:
        slope, intercept = np.polyfit(centers[:, 0], centers[:, 1], 1)
    else:
        slope, intercept = 0.0, float(np.mean(cnt_pts[:, 0]))
    tilt_angle_rad = math.atan(slope)

    M = cv2.getRotationMatrix2D((w_px / 2, h_px / 2), math.degrees(tilt_angle_rad), 1.0)
    mask_img = np.zeros_like(gray)
    cv2.drawContours(mask_img, [main_cnt], -1, 255, thickness=cv2.FILLED)
    mask_rot = cv2.warpAffine(mask_img, M, (w_px, h_px))
    ys, xs = np.where(mask_rot > 0)
    if len(ys) == 0:
        raise ValueError("Gagal meluruskan sumbu kontur balon.")
    y_top, y_bot = ys.min(), ys.max()
    axis_x = 0.5 * (xs.min() + xs.max())

    rows = np.arange(y_top, y_bot + 1)
    half_widths = np.zeros(len(rows), dtype=np.float64)
    for i, ry in enumerate(rows):
        xs_row = np.where(mask_rot[ry, :] > 0)[0]
        if len(xs_row) > 0:
            half_widths[i] = max(abs(xs_row.max() - axis_x), abs(axis_x - xs_row.min()))
        else:
            half_widths[i] = 0.0

    # Curve fairing: penghalus getaran tangan / noise tepi dengan filter rata-rata
    # bergerak ringan sebelum interpolasi Pchip.
    if len(half_widths) > 9:
        kernel = np.ones(9) / 9.0
        half_widths = np.convolve(half_widths, kernel, mode="same")

    z_img = 1.0 - (rows - y_top) / float(y_bot - y_top)  # 1=atas (ry kecil), 0=bawah
    order = np.argsort(z_img)
    z_img = z_img[order]
    half_widths = half_widths[order]

    px_to_m = height_m / float(y_bot - y_top)

    if is_photo:
        # Koreksi invers proyeksi perspektif sederhana: kompensasi sudut dongak
        # kamera HP (lensa ~26mm setara, jarak ambil 35-45 m dari tanah) dengan
        # melinierkan faktor pembesaran vertikal sepanjang tinggi objek, sehingga
        # profil mendekati tampak ortografis (sejajar 1:1). Asumsi sudut dongak
        # efektif diestimasi dari rasio lebar-dasar terhadap lebar puncak kontur
        # mentah (pendekatan, bukan fotogrametri presisi).
        assumed_elev_deg = 12.0  # asumsi sudut dongak kamera tipikal (foto dari tanah)
        elev = math.radians(assumed_elev_deg)
        # faktor koreksi naik mendekati puncak (bagian atas tampak lebih "terpampat"
        # oleh perspektif dongak, maka sedikit diperbesar secara proporsional).
        corr = 1.0 + (1.0 - z_img) * math.tan(elev) * 0.15
        half_widths = half_widths * corr

    r_actual_cm = half_widths * px_to_m * 100.0  # ke cm
    return z_img, r_actual_cm


def resample_profile(z, r_cm, n=N_SAMPLES):
    f = build_profile_interpolator(list(zip(z, r_cm / max(r_cm.max(), 1e-9))))
    z_s = np.linspace(0.0, 1.0, n)
    r_norm_s = np.clip(f(z_s), 0.0, None)
    r_cm_s = r_norm_s * r_cm.max()
    return z_s, r_cm_s


# =====================================================================================
# MESIN PERHITUNGAN POLA (MAL) & FISIKA
# =====================================================================================
def compute_full_profile_cm(height_m, factor_R):
    """Mengembalikan z (0..1 bawah->atas), R aktual (cm, sudah dikali Faktor_R)."""
    src = st.session_state.shape_source
    if src == "5 Bentuk Klasik Tradisional":
        name = st.session_state.classic_shape
        spec = CLASSIC_SHAPES[name]
        f = build_profile_interpolator(spec["pts"])
        z = np.linspace(0.0, 1.0, N_SAMPLES)
        r_norm = np.clip(f(z), 0.0, None)
        # spec["aspect"] = rasio DIAMETER maksimum terhadap tinggi -> radius = aspect/2 * H
        r_max_cm = (spec["aspect"] / 2.0) * height_m * 100.0
        r_cm = r_norm * r_max_cm
    else:
        z_raw, r_cm_raw = st.session_state.profile_z, st.session_state.profile_r_cm
        z, r_cm = resample_profile(z_raw, r_cm_raw, N_SAMPLES)
    return z, r_cm * factor_R


def meridian_arc_length_cm(z_norm, r_cm, height_m):
    """Panjang busur meridian kumulatif (cm) dari bawah (s=0) ke atas, integrasi eksak
    ds = sqrt(dR^2 + dZ^2) memakai scipy.integrate (trapesium kumulatif pada sampel padat)."""
    z_cm = z_norm * height_m * 100.0
    dz = np.gradient(z_cm)
    dr = np.gradient(r_cm)
    ds = np.sqrt(dz ** 2 + dr ** 2)
    s_cum = integrate.cumulative_trapezoid(ds, initial=0.0)
    return s_cum  # cm, index 0 = bawah


def widest_gore_width_cm(r_cm, N):
    r_max = float(np.max(r_cm))
    return 2.0 * r_max * math.sin(math.pi / N)


def candidate_N_list(parity, K):
    if parity == "GENAP":
        base = []
        n = K
        while n <= 400:
            base.append(n)
            n += K
        return base
    else:
        if K == "BEBAS":
            return list(range(3, 401, 2))
        else:
            return [K]


def optimize_N(r_cm, parity, K, W_max):
    candidates = candidate_N_list(parity, K)
    chosen = None
    for N in candidates:
        total_w = widest_gore_width_cm(r_cm, N) + TOTAL_CLOSURE_CM
        if total_w <= W_max:
            chosen = N
            break
    if chosen is None:
        chosen = candidates[-1]  # fallback: N terbesar yang tersedia
    total_w_chosen = widest_gore_width_cm(r_cm, chosen) + TOTAL_CLOSURE_CM
    gap = W_max - total_w_chosen
    suggest_h = None
    if gap > 5.0:
        suggest_h = st.session_state.leaf_height_m * (W_max - TOTAL_CLOSURE_CM) / (
            total_w_chosen - TOTAL_CLOSURE_CM
        )
    return chosen, total_w_chosen, gap, suggest_h


def compute_volume_m3(z_norm, r_cm, height_m):
    r_m = r_cm / 100.0
    z_m = z_norm * height_m
    integrand = math.pi * r_m ** 2
    vol = integrate.simpson(integrand, x=z_m)
    return float(vol)


def compute_centroid_z(z_norm, weight, height_m):
    z_m = z_norm * height_m
    num = integrate.simpson(z_m * weight, x=z_m)
    den = integrate.simpson(weight, x=z_m)
    return float(num / den) if den > 0 else 0.0


def compute_physics(z_norm, r_cm, height_m):
    vol = compute_volume_m3(z_norm, r_cm, height_m)
    lift_kg = vol * LIFT_DENSITY_KG_M3
    n_orang = max(4, math.ceil(lift_kg / HOLD_CAPACITY_PER_PERSON_KG))
    keliling_mulut = n_orang * MOUTH_PER_PERSON_CM
    diameter_mulut = keliling_mulut / math.pi

    # Cari ketinggian potong dari BAWAH: telusuri hanya pada segmen menaik
    # (dari ujung bawah/neka sampai titik radius terbesar), temukan posisi
    # pertama di mana diameter profil sudah mencapai diameter_mulut target.
    diam_profile = 2.0 * r_cm
    idx_peak = int(np.argmax(r_cm))
    rising_diam = diam_profile[: idx_peak + 1]
    idx_candidates = np.where(rising_diam >= diameter_mulut)[0]
    warning_mulut = None
    if len(idx_candidates) > 0:
        idx_cut = int(idx_candidates.min())
    else:
        # target lebih besar dari diameter maksimum balon: pakai titik radius terbesar
        idx_cut = idx_peak
        warning_mulut = (
            "Diameter mulut aman yang dibutuhkan melebihi diameter maksimum balon; "
            "dipakai titik radius terbesar sebagai pendekatan. Pertimbangkan menambah "
            "jumlah penahan di luar keliling mulut atau menyesuaikan desain."
        )
    cut_height_from_bottom_m = z_norm[idx_cut] * height_m
    diameter_jadi = diam_profile[idx_cut]
    keliling_jadi = math.pi * diameter_jadi

    # Stabilitas: pusat gaya apung (centroid volume) vs pusat berat kertas
    # (centroid luas permukaan lateral dA/dz = 2*pi*R*sqrt(1+(dR/dz)^2), sebanding
    # massa kertas per elemen tinggi, memakai turunan dR/dz eksak terhadap z aktual).
    r_m = r_cm / 100.0
    z_m = z_norm * height_m
    drdz = np.gradient(r_m, z_m)
    weight_vol = math.pi * r_m ** 2
    weight_area = 2 * math.pi * r_m * np.sqrt(1.0 + drdz ** 2)
    cb_z = compute_centroid_z(z_norm, weight_vol, height_m)
    cg_z = compute_centroid_z(z_norm, weight_area, height_m)
    stabil = cg_z <= cb_z

    return {
        "volume_m3": vol,
        "lift_kg": lift_kg,
        "n_orang": n_orang,
        "keliling_mulut_aman": keliling_mulut,
        "diameter_mulut_aman": diameter_mulut,
        "cut_height_from_bottom_m": cut_height_from_bottom_m,
        "diameter_jadi_cm": diameter_jadi,
        "keliling_jadi_cm": keliling_jadi,
        "cb_z_m": cb_z,
        "cg_z_m": cg_z,
        "stabil": stabil,
        "warning_mulut": warning_mulut,
    }


def string_recommendation(H_m, W_bersih_cm, paper_mode):
    if H_m <= 7:
        tipe = "Tanpa benang (cukup lem agar ringan terbang)"
    elif H_m <= 12:
        tipe = "Benang jahit katun/nilon tipis"
    elif H_m <= 17:
        tipe = "Benang kasur/layangan tebal + cincin rotan mulut"
    else:
        tipe = "Benang bangunan/nilon kuat + cincin bambu mulut"

    perlu_tengah = False
    keterangan_tengah = "Tidak perlu benang tengah (cukup benang kampuh sambungan utama)."
    if paper_mode == "150 cm" and W_bersih_cm > 115 and H_m >= 16:
        perlu_tengah = True
        keterangan_tengah = "WAJIB pasang 1 benang pengaman tambahan di sela as tengah daun."
    elif paper_mode == "100 cm" and 85 < W_bersih_cm <= 115 and H_m >= 20:
        perlu_tengah = True
        keterangan_tengah = "Disarankan pasang benang tengah tambahan."
    elif paper_mode == "75 cm":
        keterangan_tengah = "Tidak perlu benang tengah pada tinggi berapa pun (cukup benang kampuh sambungan utama)."

    return tipe, perlu_tengah, keterangan_tengah


def estimate_string_length_m(N, H_m, perlu_tengah):
    main = N * H_m * 1.15  # +15% kelonggaran simpul/ikatan
    tengah = (N / 2.0) * H_m * 0.6 if perlu_tengah else 0.0
    return main + tengah


def estimate_paper_sheets(N, s_total_cm, w_avg_cm, H_bar):
    gore_area_cm2 = s_total_cm * w_avg_cm
    total_area_cm2 = gore_area_cm2 * N
    sheet_area_cm2 = 75.0 * 100.0
    sheets = total_area_cm2 / sheet_area_cm2
    sheets_with_buffer = sheets * 1.05
    return total_area_cm2 / 10000.0, sheets_with_buffer


# =====================================================================================
# BENTUK MAL (POLA) 2D UNTUK DIGAMBAR / PDF
# =====================================================================================
def build_gore_outline(z_norm, r_cm, s_cm, N, crown_type, height_m):
    """Menghasilkan koordinat (x,y) setengah-mal (akan dicerminkan) dalam cm,
    sumbu y = posisi sepa# -*- coding: utf-8 -*-
"""
Kalkulator Pola & 3D Balon Udara Tradisional
=============================================
Aplikasi Streamlit untuk menghitung pola potong (mal) kertas, simulasi 3D,
dan panduan perakitan balon udara kertas tradisional.

Catatan teknis / asumsi yang didokumentasikan secara terbuka di dalam aplikasi:
- Densitas angkat udara panas dataran tinggi diasumsikan ~0,22 kg/m3 (sesuai spesifikasi).
- Kapasitas tahan aman per orang penahan diasumsikan 5 kg gaya angkat per orang
  (asumsi ergonomi lapangan yang bisa diubah di kode bila ada data lapangan lebih akurat).
- Untuk sumber "Foto Asli Lapangan", koreksi proyeksi dilakukan dengan pendekatan
  linierisasi sudut dongak kamera (bukan rekonstruksi fotogrametri penuh), karena
  parameter kamera presisi (intrinsic) tidak tersedia dari satu foto saja.
- Kalibrasi skala piksel->meter untuk gambar (sketsa/foto) memakai tinggi lajur (H)
  yang diinput pengguna sebagai referensi tinggi total profil pada gambar.

Semua perhitungan geometri inti (integrasi panjang busur, interpolasi profil,
integrasi volume) memakai NumPy float64 + SciPy (PchipInterpolator, scipy.integrate).
"""

import io
import math
from datetime import datetime

import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)
from scipy.interpolate import PchipInterpolator
from scipy import integrate
import cv2
from PIL import Image

from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.lib.units import cm as CM
from reportlab.lib.pagesizes import A4

# =====================================================================================
# KONSTANTA & ASUMSI FISIKA / ERGONOMI
# =====================================================================================
LIFT_DENSITY_KG_M3 = 0.22          # daya angkat udara panas dataran tinggi (kg per m3)
HOLD_CAPACITY_PER_PERSON_KG = 22.0  # asumsi gaya angkat aman yang bisa ditahan 1 orang jongkok (kg)
MOUTH_PER_PERSON_CM = 45.0         # keliling mulut per orang penahan (ergonomi jongkok)
SEAM_CM = 1.0                      # kampuh lem per sisi (kiri/kanan)
TOTAL_CLOSURE_CM = 2.0             # lebar potong total ujung atas/bawah (0 bersih + 1+1 kampuh)

PAPER_MODES = {
    "150 cm": {"W_max": 147.0, "H_bar": 100.0},
    "100 cm": {"W_max": 99.0, "H_bar": 75.0},
    "75 cm":  {"W_max": 74.0, "H_bar": 100.0},
}

K_EVEN_OPTIONS = [2, 4, 6, 8, 10, 12, 14, 18, 20, 22, 24, 26]
K_ODD_OPTIONS = ["BEBAS", 3, 5, 7, 9, 11, 13, 15, 17, 19]

# Profil 5 bentuk klasik tradisional: titik kendali (z_norm 0..1 bawah->atas, r_norm 0..1)
# serta rasio diameter-maks terhadap tinggi (aspect ratio) yang representatif.
CLASSIC_SHAPES = {
    "1. Bohlam Standar": {
        "pts": [(0.0, 0.05), (0.05, 0.25), (0.15, 0.55), (0.30, 0.85), (0.45, 1.0),
                (0.60, 0.95), (0.75, 0.75), (0.88, 0.45), (1.0, 0.07)],
        "aspect": 0.62,
    },
    "2. Gendut/Bawang": {
        "pts": [(0.0, 0.04), (0.05, 0.30), (0.15, 0.65), (0.25, 0.92), (0.35, 1.0),
                (0.50, 0.90), (0.65, 0.70), (0.80, 0.45), (0.92, 0.22), (1.0, 0.05)],
        "aspect": 0.75,
    },
    "3. Lonjong Tinggi": {
        "pts": [(0.0, 0.05), (0.08, 0.35), (0.20, 0.65), (0.35, 0.85), (0.5, 0.92),
                (0.65, 0.85), (0.80, 0.65), (0.92, 0.35), (1.0, 0.06)],
        "aspect": 0.45,
    },
    "4. Bahu Lebar": {
        "pts": [(0.0, 0.05), (0.05, 0.45), (0.12, 0.80), (0.20, 0.98), (0.30, 1.0),
                (0.45, 0.92), (0.60, 0.75), (0.75, 0.55), (0.88, 0.32), (1.0, 0.06)],
        "aspect": 0.70,
    },
    "5. Kapsul Peluru": {
        "pts": [(0.0, 0.06), (0.06, 0.55), (0.15, 0.90), (0.25, 1.0), (0.55, 1.0),
                (0.70, 0.90), (0.85, 0.60), (0.95, 0.30), (1.0, 0.08)],
        "aspect": 0.55,
    },
}

N_SAMPLES = 400  # resolusi sampling profil sepanjang tinggi

# =====================================================================================
# STATE AWAL
# =====================================================================================
def init_state():
    defaults = {
        "theme": "light",
        "step": 1,
        "shape_source": None,
        "uploaded_img_bytes": None,
        "classic_shape": None,
        "leaf_height_m": 14.5,
        "paper_mode": "150 cm",
        "crown_type": None,
        "parity": None,
        "K": None,
        "factor_R": 1.00,
        "sym_mode": "Polos",
        "profile_z": None,   # 0..1 bawah->atas
        "profile_r_cm": None,  # radius aktual (cm) sudah termasuk tinggi lajur asli (belum Faktor_R)
        "calc_done": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def goto(step):
    st.session_state.step = step


# =====================================================================================
# TEMA / CSS
# =====================================================================================
def inject_theme_css():
    dark = st.session_state.theme == "dark"
    if dark:
        bg = "#0e1117"; fg = "#f0f2f6"; card = "#1b1f27"; accent = "#f2c14e"
    else:
        bg = "#ffffff"; fg = "#1a1a1a"; card = "#f5f6f8"; accent = "#2563eb"
    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {bg}; color: {fg}; }}
        div[data-testid="stVerticalBlock"] .stMarkdown, p, li, span {{ color: {fg}; }}
        .bu-card {{
            background-color: {card}; border-radius: 10px; padding: 1rem 1.2rem;
            border: 1px solid rgba(128,128,128,0.25); margin-bottom: 0.8rem;
        }}
        .bu-header {{
            display:flex; justify-content:space-between; align-items:center;
            padding: 0.4rem 0 0.8rem 0;
        }}
        .bu-accent {{ color: {accent}; font-weight: 700; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def theme_toggle_header():
    c1, c2 = st.columns([6, 1])
    with c1:
        st.markdown(
            '<div class="bu-header"><h2 class="bu-accent">🎈 Kalkulator Pola & 3D Balon Udara Tradisional</h2></div>',
            unsafe_allow_html=True,
        )
    with c2:
        label = "☀️ Mode Terang" if st.session_state.theme == "dark" else "🌙 Mode Gelap"
        if st.button(label, key="theme_toggle_btn"):
            st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
            st.rerun()


# =====================================================================================
# GEOMETRI PROFIL
# =====================================================================================
def build_profile_interpolator(pts):
    z = np.array([p[0] for p in pts], dtype=np.float64)
    r = np.array([p[1] for p in pts], dtype=np.float64)
    order = np.argsort(z)
    return PchipInterpolator(z[order], r[order])


def classic_profile_curve(name, n=200):
    spec = CLASSIC_SHAPES[name]
    f = build_profile_interpolator(spec["pts"])
    z = np.linspace(0.0, 1.0, n)
    r = np.clip(f(z), 0.0, None)
    return z, r


def render_classic_preview_fig(name):
    z, r = classic_profile_curve(name)
    fig, ax = plt.subplots(figsize=(1.6, 2.6), dpi=110)
    ax.plot(r, z, color="#2563eb", lw=2)
    ax.plot(-r, z, color="#2563eb", lw=2)
    ax.fill_betweenx(z, -r, r, color="#93c5fd", alpha=0.5)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")
    ax.set_title(name.split(". ", 1)[-1], fontsize=8)
    fig.tight_layout(pad=0.2)
    return fig


def extract_profile_from_image(file_bytes, height_m, is_photo):
    """
    Ekstraksi profil setengah-lebar R(z) dari gambar sketsa datar atau foto lapangan.
    Mengembalikan (z_norm 0..1 bawah->atas, r_actual_cm) hasil kalibrasi memakai height_m.
    """
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Gambar tidak dapat dibaca. Pastikan format PNG/JPG valid.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h_px, w_px = gray.shape

    if is_photo:
        # Segmentasi kontras langit vs balon: threshold Otsu + morphology untuk
        # merapikan tepi (mengurangi noise langit berawan).
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Balon biasanya lebih gelap/terang kontras dari langit; pilih komponen
        # terbesar sebagai objek balon (bisa polaritas 0/1, cek keduanya).
        mask_inv = cv2.bitwise_not(mask)
        cnts_a, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts_b, _ = cv2.findContours(mask_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts = (cnts_a or []) + (cnts_b or [])
    else:
        # Sketsa datar: deteksi tepi/kontur garis gambar tangan terhadap latar polos.
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blur, 40, 140)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not cnts:
        raise ValueError("Kontur balon tidak terdeteksi pada gambar. Coba foto/sketsa dengan latar lebih kontras.")

    main_cnt = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(main_cnt)
    if h < 10 or w < 10:
        raise ValueError("Kontur terdeteksi terlalu kecil, periksa kembali gambar.")

    # Koreksi kemiringan sumbu: luruskan berdasarkan sudut kemiringan garis tengah
    # (fit garis tengah massa kontur per baris terhadap vertikal).
    cnt_pts = main_cnt.reshape(-1, 2)
    rows_unique = np.unique(cnt_pts[:, 1])
    centers = []
    for ry in rows_unique:
        xs = cnt_pts[cnt_pts[:, 1] == ry][:, 0]
        centers.append((ry, 0.5 * (xs.min() + xs.max())))
    centers = np.array(centers, dtype=np.float64)
    if len(centers) >= 2:
        slope, intercept = np.polyfit(centers[:, 0], centers[:, 1], 1)
    else:
        slope, intercept = 0.0, float(np.mean(cnt_pts[:, 0]))
    tilt_angle_rad = math.atan(slope)

    M = cv2.getRotationMatrix2D((w_px / 2, h_px / 2), math.degrees(tilt_angle_rad), 1.0)
    mask_img = np.zeros_like(gray)
    cv2.drawContours(mask_img, [main_cnt], -1, 255, thickness=cv2.FILLED)
    mask_rot = cv2.warpAffine(mask_img, M, (w_px, h_px))
    ys, xs = np.where(mask_rot > 0)
    if len(ys) == 0:
        raise ValueError("Gagal meluruskan sumbu kontur balon.")
    y_top, y_bot = ys.min(), ys.max()
    axis_x = 0.5 * (xs.min() + xs.max())

    rows = np.arange(y_top, y_bot + 1)
    half_widths = np.zeros(len(rows), dtype=np.float64)
    for i, ry in enumerate(rows):
        xs_row = np.where(mask_rot[ry, :] > 0)[0]
        if len(xs_row) > 0:
            half_widths[i] = max(abs(xs_row.max() - axis_x), abs(axis_x - xs_row.min()))
        else:
            half_widths[i] = 0.0

    # Curve fairing: penghalus getaran tangan / noise tepi dengan filter rata-rata
    # bergerak ringan sebelum interpolasi Pchip.
    if len(half_widths) > 9:
        kernel = np.ones(9) / 9.0
        half_widths = np.convolve(half_widths, kernel, mode="same")

    z_img = 1.0 - (rows - y_top) / float(y_bot - y_top)  # 1=atas (ry kecil), 0=bawah
    order = np.argsort(z_img)
    z_img = z_img[order]
    half_widths = half_widths[order]

    px_to_m = height_m / float(y_bot - y_top)

    if is_photo:
        # Koreksi invers proyeksi perspektif sederhana: kompensasi sudut dongak
        # kamera HP (lensa ~26mm setara, jarak ambil 35-45 m dari tanah) dengan
        # melinierkan faktor pembesaran vertikal sepanjang tinggi objek, sehingga
        # profil mendekati tampak ortografis (sejajar 1:1). Asumsi sudut dongak
        # efektif diestimasi dari rasio lebar-dasar terhadap lebar puncak kontur
        # mentah (pendekatan, bukan fotogrametri presisi).
        assumed_elev_deg = 12.0  # asumsi sudut dongak kamera tipikal (foto dari tanah)
        elev = math.radians(assumed_elev_deg)
        # faktor koreksi naik mendekati puncak (bagian atas tampak lebih "terpampat"
        # oleh perspektif dongak, maka sedikit diperbesar secara proporsional).
        corr = 1.0 + (1.0 - z_img) * math.tan(elev) * 0.15
        half_widths = half_widths * corr

    r_actual_cm = half_widths * px_to_m * 100.0  # ke cm
    return z_img, r_actual_cm


def resample_profile(z, r_cm, n=N_SAMPLES):
    f = build_profile_interpolator(list(zip(z, r_cm / max(r_cm.max(), 1e-9))))
    z_s = np.linspace(0.0, 1.0, n)
    r_norm_s = np.clip(f(z_s), 0.0, None)
    r_cm_s = r_norm_s * r_cm.max()
    return z_s, r_cm_s


# =====================================================================================
# MESIN PERHITUNGAN POLA (MAL) & FISIKA
# =====================================================================================
def compute_full_profile_cm(height_m, factor_R):
    """Mengembalikan z (0..1 bawah->atas), R aktual (cm, sudah dikali Faktor_R)."""
    src = st.session_state.shape_source
    if src == "5 Bentuk Klasik Tradisional":
        name = st.session_state.classic_shape
        spec = CLASSIC_SHAPES[name]
        f = build_profile_interpolator(spec["pts"])
        z = np.linspace(0.0, 1.0, N_SAMPLES)
        r_norm = np.clip(f(z), 0.0, None)
        # spec["aspect"] = rasio DIAMETER maksimum terhadap tinggi -> radius = aspect/2 * H
        r_max_cm = (spec["aspect"] / 2.0) * height_m * 100.0
        r_cm = r_norm * r_max_cm
    else:
        z_raw, r_cm_raw = st.session_state.profile_z, st.session_state.profile_r_cm
        z, r_cm = resample_profile(z_raw, r_cm_raw, N_SAMPLES)
    return z, r_cm * factor_R


def meridian_arc_length_cm(z_norm, r_cm, height_m):
    """Panjang busur meridian kumulatif (cm) dari bawah (s=0) ke atas, integrasi eksak
    ds = sqrt(dR^2 + dZ^2) memakai scipy.integrate (trapesium kumulatif pada sampel padat)."""
    z_cm = z_norm * height_m * 100.0
    dz = np.gradient(z_cm)
    dr = np.gradient(r_cm)
    ds = np.sqrt(dz ** 2 + dr ** 2)
    s_cum = integrate.cumulative_trapezoid(ds, initial=0.0)
    return s_cum  # cm, index 0 = bawah


def widest_gore_width_cm(r_cm, N):
    r_max = float(np.max(r_cm))
    return 2.0 * r_max * math.sin(math.pi / N)


def candidate_N_list(parity, K):
    if parity == "GENAP":
        base = []
        n = K
        while n <= 400:
            base.append(n)
            n += K
        return base
    else:
        if K == "BEBAS":
            return list(range(3, 401, 2))
        else:
            return [K]


def optimize_N(r_cm, parity, K, W_max):
    candidates = candidate_N_list(parity, K)
    chosen = None
    for N in candidates:
        total_w = widest_gore_width_cm(r_cm, N) + TOTAL_CLOSURE_CM
        if total_w <= W_max:
            chosen = N
            break
    if chosen is None:
        chosen = candidates[-1]  # fallback: N terbesar yang tersedia
    total_w_chosen = widest_gore_width_cm(r_cm, chosen) + TOTAL_CLOSURE_CM
    gap = W_max - total_w_chosen
    suggest_h = None
    if gap > 5.0:
        suggest_h = st.session_state.leaf_height_m * (W_max - TOTAL_CLOSURE_CM) / (
            total_w_chosen - TOTAL_CLOSURE_CM
        )
    return chosen, total_w_chosen, gap, suggest_h


def compute_volume_m3(z_norm, r_cm, height_m):
    r_m = r_cm / 100.0
    z_m = z_norm * height_m
    integrand = math.pi * r_m ** 2
    vol = integrate.simpson(integrand, x=z_m)
    return float(vol)


def compute_centroid_z(z_norm, weight, height_m):
    z_m = z_norm * height_m
    num = integrate.simpson(z_m * weight, x=z_m)
    den = integrate.simpson(weight, x=z_m)
    return float(num / den) if den > 0 else 0.0


def compute_physics(z_norm, r_cm, height_m):
    vol = compute_volume_m3(z_norm, r_cm, height_m)
    lift_kg = vol * LIFT_DENSITY_KG_M3
    n_orang = max(4, math.ceil(lift_kg / HOLD_CAPACITY_PER_PERSON_KG))
    keliling_mulut = n_orang * MOUTH_PER_PERSON_CM
    diameter_mulut = keliling_mulut / math.pi

    # Cari ketinggian potong dari BAWAH: telusuri hanya pada segmen menaik
    # (dari ujung bawah/neka sampai titik radius terbesar), temukan posisi
    # pertama di mana diameter profil sudah mencapai diameter_mulut target.
    diam_profile = 2.0 * r_cm
    idx_peak = int(np.argmax(r_cm))
    rising_diam = diam_profile[: idx_peak + 1]
    idx_candidates = np.where(rising_diam >= diameter_mulut)[0]
    warning_mulut = None
    if len(idx_candidates) > 0:
        idx_cut = int(idx_candidates.min())
    else:
        # target lebih besar dari diameter maksimum balon: pakai titik radius terbesar
        idx_cut = idx_peak
        warning_mulut = (
            "Diameter mulut aman yang dibutuhkan melebihi diameter maksimum balon; "
            "dipakai titik radius terbesar sebagai pendekatan. Pertimbangkan menambah "
            "jumlah penahan di luar keliling mulut atau menyesuaikan desain."
        )
    cut_height_from_bottom_m = z_norm[idx_cut] * height_m
    diameter_jadi = diam_profile[idx_cut]
    keliling_jadi = math.pi * diameter_jadi

    # Stabilitas: pusat gaya apung (centroid volume) vs pusat berat kertas
    # (centroid luas permukaan lateral dA/dz = 2*pi*R*sqrt(1+(dR/dz)^2), sebanding
    # massa kertas per elemen tinggi, memakai turunan dR/dz eksak terhadap z aktual).
    r_m = r_cm / 100.0
    z_m = z_norm * height_m
    drdz = np.gradient(r_m, z_m)
    weight_vol = math.pi * r_m ** 2
    weight_area = 2 * math.pi * r_m * np.sqrt(1.0 + drdz ** 2)
    cb_z = compute_centroid_z(z_norm, weight_vol, height_m)
    cg_z = compute_centroid_z(z_norm, weight_area, height_m)
    stabil = cg_z <= cb_z

    return {
        "volume_m3": vol,
        "lift_kg": lift_kg,
        "n_orang": n_orang,
        "keliling_mulut_aman": keliling_mulut,
        "diameter_mulut_aman": diameter_mulut,
        "cut_height_from_bottom_m": cut_height_from_bottom_m,
        "diameter_jadi_cm": diameter_jadi,
        "keliling_jadi_cm": keliling_jadi,
        "cb_z_m": cb_z,
        "cg_z_m": cg_z,
        "stabil": stabil,
        "warning_mulut": warning_mulut,
    }


def string_recommendation(H_m, W_bersih_cm, paper_mode):
    if H_m <= 7:
        tipe = "Tanpa benang (cukup lem agar ringan terbang)"
    elif H_m <= 12:
        tipe = "Benang jahit katun/nilon tipis"
    elif H_m <= 17:
        tipe = "Benang kasur/layangan tebal + cincin rotan mulut"
    else:
        tipe = "Benang bangunan/nilon kuat + cincin bambu mulut"

    perlu_tengah = False
    keterangan_tengah = "Tidak perlu benang tengah (cukup benang kampuh sambungan utama)."
    if paper_mode == "150 cm" and W_bersih_cm > 115 and H_m >= 16:
        perlu_tengah = True
        keterangan_tengah = "WAJIB pasang 1 benang pengaman tambahan di sela as tengah daun."
    elif paper_mode == "100 cm" and 85 < W_bersih_cm <= 115 and H_m >= 20:
        perlu_tengah = True
        keterangan_tengah = "Disarankan pasang benang tengah tambahan."
    elif paper_mode == "75 cm":
        keterangan_tengah = "Tidak perlu benang tengah pada tinggi berapa pun (cukup benang kampuh sambungan utama)."

    return tipe, perlu_tengah, keterangan_tengah


def estimate_string_length_m(N, H_m, perlu_tengah):
    main = N * H_m * 1.15  # +15% kelonggaran simpul/ikatan
    tengah = (N / 2.0) * H_m * 0.6 if perlu_tengah else 0.0
    return main + tengah


def estimate_paper_sheets(N, s_total_cm, w_avg_cm, H_bar):
    gore_area_cm2 = s_total_cm * w_avg_cm
    total_area_cm2 = gore_area_cm2 * N
    sheet_area_cm2 = 75.0 * 100.0
    sheets = total_area_cm2 / sheet_area_cm2
    sheets_with_buffer = sheets * 1.05
    return total_area_cm2 / 10000.0, sheets_with_buffer


# =====================================================================================
# BENTUK MAL (POLA) 2D UNTUK DIGAMBAR / PDF
# =====================================================================================
def build_gore_outline(z_norm, r_cm, s_cm, N, crown_type, height_m):
    """Menghasilkan koordinat (x,y) setengah-mal (akan dicerminkan) dalam cm,
    sumbu y = posisi sepa
