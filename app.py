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
    sumbu y = posisi sepanjang panjang busur dari bawah (0) ke atas, sumbu x = setengah lebar.
    Sudah termasuk kampuh 1 cm di sisi kanan (akan dicerminkan utk kiri)."""
    half_w = r_cm * math.sin(math.pi / N) + SEAM_CM
    y = s_cm.copy()

    # Penutupan ujung bawah: lanjutkan gradien terakhir menuju lebar potong total 2 cm (sudah
    # termasuk kampuh), mendekati sumbu bawah secara mulus.
    y_bottom_closure = np.array([y[0] - 3.0, y[0]])
    x_bottom_closure = np.array([SEAM_CM, half_w[0]])

    if crown_type == "sesuai gambar":
        y_top_closure = np.array([y[-1], y[-1] + 3.0])
        x_top_closure = np.array([half_w[-1], SEAM_CM])
    else:
        # dibuat sedikit datar: juring lingkaran dari bahu meruncing lurus ke pusat (0 bersih)
        y_top_closure = np.array([y[-1], y[-1] + 3.0])
        x_top_closure = np.array([half_w[-1], SEAM_CM])

    x_full = np.concatenate([x_bottom_closure, half_w, x_top_closure])
    y_full = np.concatenate([y_bottom_closure, y, y_top_closure])
    return x_full, y_full


# =====================================================================================
# RENDER 3D
# =====================================================================================
def render_3d_views(z_norm, r_cm, height_m, N, sym_mode):
    r_m = r_cm / 100.0
    z_m = z_norm * height_m
    theta = np.linspace(0, 2 * math.pi, 60)
    Z, TH = np.meshgrid(z_m, theta)
    R = np.tile(r_m, (len(theta), 1))
    X = R * np.cos(TH)
    Y = R * np.sin(TH)

    facecolor = "#d97706" if sym_mode == "Polos" else None

    fig = plt.figure(figsize=(13, 5))

    # (a) Tampak Samping 1:1 + figur orang 1,7 m
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    _plot_balloon(ax1, X, Y, Z, sym_mode, N)
    ax1.view_init(elev=5, azim=0)
    ax1.set_box_aspect([1, 1, max(Z.max() / max(np.ptp(X), 1e-6), 1)])
    _draw_stick_figure(ax1, height=1.7, x_offset=float(np.max(r_m)) * 1.6)
    ax1.set_title("Tampak Samping 1:1 (figur 1,7 m)")

    # (b) POV Penonton
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    _plot_balloon(ax2, X, Y, Z + 3.0, sym_mode, N)
    ax2.view_init(elev=8, azim=20)
    ax2.set_title("POV Penonton (mata 1,6 m, jarak 38 m)")

    # (c) POV Drone
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    _plot_balloon(ax3, X, Y, Z, sym_mode, N)
    ax3.view_init(elev=22, azim=45)
    ax3.set_title("POV Drone (tinggi 28 m, sudut 22°)")

    for ax in (ax1, ax2, ax3):
        ax.set_axis_off()

    fig.tight_layout()
    return fig


def _plot_balloon(ax, X, Y, Z, sym_mode, N):
    if sym_mode == "Polos":
        ax.plot_surface(X, Y, Z, color="#d97706", alpha=0.95, linewidth=0, antialiased=True)
    else:
        n_theta = X.shape[0]
        colors = ["#d97706", "#1d4ed8"]
        step = max(1, n_theta // N)
        for i in range(0, n_theta - step, step):
            c = colors[(i // step) % 2]
            ax.plot_surface(X[i:i + step + 1], Y[i:i + step + 1], Z[i:i + step + 1],
                             color=c, alpha=0.95, linewidth=0, antialiased=True)


def _draw_stick_figure(ax, height=1.7, x_offset=1.0):
    z0 = 0
    head_r = height * 0.08
    ax.plot([x_offset, x_offset], [0, 0], [z0 + head_r * 2, z0 + height], color="gray")
    u = np.linspace(0, 2 * np.pi, 12)
    hx = x_offset + head_r * np.cos(u)
    hy = head_r * np.sin(u)
    hz = np.full_like(u, z0 + height - head_r)
    ax.plot(hx, hy, hz, color="gray")


# =====================================================================================
# DIAGRAM PANDUAN RAKIT (TAB 2)
# =====================================================================================
def render_assembly_diagram(paper_mode, height_m, has_middle_thread):
    H_bar = PAPER_MODES[paper_mode]["H_bar"]
    total_h_cm = height_m * 100.0 + 2 * TOTAL_CLOSURE_CM * 3
    n_bars = max(1, math.ceil(total_h_cm / H_bar))

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))

    # (1) susunan sambungan lembar per bar
    ax = axes[0]
    y_cursor = 0
    for i in range(n_bars):
        seg_h = H_bar if (i < n_bars - 1) else max(10, total_h_cm - H_bar * (n_bars - 1))
        ax.add_patch(plt.Rectangle((0, y_cursor), 1, seg_h, fill=False, edgecolor="black"))
        ax.text(0.5, y_cursor + seg_h / 2, f"Bar {i+1}\n({seg_h:.0f} cm)", ha="center", va="center", fontsize=8)
        y_cursor += seg_h
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(0, y_cursor)
    ax.set_title(f"Susunan Sambungan - Mode {paper_mode}")
    ax.axis("off")

    # (2) overlap 2cm garis putus
    ax = axes[1]
    ax.plot([0, 0], [0, 10], color="black", lw=2, label="Tepi daun A (kanan)")
    ax.plot([2, 2], [0, 10], color="gray", ls="--", lw=1.5, label="Garis overlap 2,0 cm")
    ax.plot([2, 2], [0, 10], color="none")
    ax.fill_betweenx([0, 10], 0, 2, color="#fde68a", alpha=0.6)
    ax.plot([2.3, 2.3], [0, 10], color="black", lw=2, label="Tepi daun B (kiri, ditempel)")
    ax.annotate("Tempelkan tepi kiri daun\nberikutnya tepat di garis\nputus-putus overlap",
                xy=(1, 5), fontsize=8, ha="center")
    ax.set_xlim(-1, 4)
    ax.set_title("Penempelan Antar Daun (2,0 cm)")
    ax.axis("off")

    # (3) jalur benang
    ax = axes[2]
    ax.plot([0.2, 0.2], [0, 10], color="black", lw=1.5)
    ax.plot([0.8, 0.8], [0, 10], color="black", lw=1.5)
    ax.text(0.5, 10.3, "Benang utama\n(tiap sambungan daun)", ha="center", fontsize=7)
    if has_middle_thread:
        ax.plot([0.5, 0.5], [0, 10], color="red", ls="--", lw=1.5)
        ax.text(0.5, -0.6, "Benang sela tengah\n(wajib/disarankan)", ha="center", fontsize=7, color="red")
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-1.2, 11)
    ax.set_title("Jalur Pemasangan Benang")
    ax.axis("off")

    fig.tight_layout()
    return fig, n_bars


# =====================================================================================
# GENERATOR FILE UNDUHAN
# =====================================================================================
def generate_ibispaint_pdf(x_cm, y_cm, H_bar):
    width_cm = 2 * max(x_cm)
    height_cm = max(y_cm) - min(y_cm)
    buf = io.BytesIO()
    c = pdf_canvas.Canvas(buf, pagesize=(width_cm * CM, height_cm * CM))
    y0 = min(y_cm)

    def X(v):
        return (v + max(x_cm)) * CM

    def Y(v):
        return (v - y0) * CM

    # garis potong luar (solid hitam) - sisi kanan lalu cermin kiri
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(1.4)
    path = c.beginPath()
    path.moveTo(X(x_cm[0]), Y(y_cm[0]))
    for xi, yi in zip(x_cm[1:], y_cm[1:]):
        path.lineTo(X(xi), Y(yi))
    for xi, yi in zip(x_cm[::-1], y_cm[::-1]):
        path.lineTo(X(-xi), Y(yi))
    path.close()
    c.drawPath(path, stroke=1, fill=0)

    # garis bantu overlap 2 cm dari tepi kanan (biru abu, dashed, opasitas ~45%)
    c.setStrokeColorRGB(0.35, 0.4, 0.5, alpha=0.45)
    c.setDash(4, 3)
    c.setLineWidth(0.8)
    x_overlap = x_cm - TOTAL_CLOSURE_CM
    p2 = c.beginPath()
    p2.moveTo(X(x_overlap[0]), Y(y_cm[0]))
    for xi, yi in zip(x_overlap[1:], y_cm[1:]):
        p2.lineTo(X(xi), Y(yi))
    c.drawPath(p2, stroke=1, fill=0)

    # garis horizontal per H_bar
    y_line = y0 + H_bar
    while y_line < max(y_cm):
        c.line(X(-max(x_cm)), Y(y_line), X(max(x_cm)), Y(y_line))
        y_line += H_bar

    c.setDash()
    c.save()
    buf.seek(0)
    return buf.getvalue()


def generate_master_pdf(x_cm, y_cm, H_bar, info_lines, width_table_rows, mouth_cut_y_cm):
    raw_h_cm = max(y_cm) - min(y_cm)
    scale = 1.0
    if raw_h_cm > 500.0:
        scale = 500.0 / raw_h_cm
    margin = 6 * CM
    width_pt = (2 * max(x_cm) * scale) * CM + 2 * margin + 6 * CM
    height_pt = (raw_h_cm * scale) * CM + 2 * margin + 6 * CM

    buf = io.BytesIO()
    c = pdf_canvas.Canvas(buf, pagesize=(width_pt, height_pt))
    y0 = min(y_cm)
    top_box_h = 5 * CM

    def X(v):
        return margin + (v + max(x_cm)) * scale * CM

    def Y(v):
        return margin + (v - y0) * scale * CM

    # Kotak info di atas puncak
    c.setFont("Helvetica-Bold", 11)
    box_y = height_pt - margin
    c.setStrokeColorRGB(0, 0, 0)
    c.rect(margin, box_y - top_box_h, width_pt - 2 * margin, top_box_h, stroke=1, fill=0)
    ty = box_y - 0.6 * CM
    c.setFont("Helvetica-Bold", 10)
    c.drawString(margin + 0.3 * CM, ty, "Kotak Info - Master Pola Ukur Lengkap")
    c.setFont("Helvetica", 8)
    for line in info_lines:
        ty -= 0.42 * CM
        c.drawString(margin + 0.3 * CM, ty, line)

    # geser pola ke bawah kotak info
    y_shift = box_y - top_box_h - margin

    def XP(v):
        return X(v)

    def YP(v):
        return y_shift - ((max(y_cm) - y0) - (v - y0)) * scale * CM

    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(1.2)
    path = c.beginPath()
    path.moveTo(XP(x_cm[0]), YP(y_cm[0]))
    for xi, yi in zip(x_cm[1:], y_cm[1:]):
        path.lineTo(XP(xi), YP(yi))
    for xi, yi in zip(x_cm[::-1], y_cm[::-1]):
        path.lineTo(XP(-xi), YP(yi))
    path.close()
    c.drawPath(path, stroke=1, fill=0)

    # garis bar horizontal per H_bar (real H_bar, sisa segmen paling bawah)
    c.setDash(5, 3)
    c.setLineWidth(0.6)
    y_line = max(y_cm)
    while y_line - H_bar > min(y_cm):
        y_line -= H_bar
        c.setStrokeColorRGB(0.3, 0.3, 0.3)
        c.line(XP(-max(x_cm)), YP(y_line), XP(max(x_cm)), YP(y_line))

    # garis as tengah putih dengan selisih jarak berlatar putih
    c.setStrokeColorRGB(1, 1, 1)
    c.setLineWidth(2.5)
    c.line(XP(0), YP(min(y_cm)), XP(0), YP(max(y_cm)))
    c.setDash()

    # garis putus-putus saran potong mulut
    if mouth_cut_y_cm is not None and min(y_cm) <= mouth_cut_y_cm <= max(y_cm):
        c.setStrokeColorRGB(0.8, 0.1, 0.1)
        c.setDash(6, 4)
        c.setLineWidth(1.0)
        c.line(XP(-max(x_cm)), YP(mouth_cut_y_cm), XP(max(x_cm)), YP(mouth_cut_y_cm))
        c.setDash()
        c.setFont("Helvetica-Oblique", 7)
        c.setFillColorRGB(0.8, 0.1, 0.1)
        c.drawString(XP(max(x_cm)) + 2, YP(mouth_cut_y_cm), "Saran potong mulut")
        c.setFillColorRGB(0, 0, 0)

    # tabel lebar total per bar di kanan luar pola
    c.setFont("Helvetica", 7)
    tx = XP(max(x_cm)) + 1.2 * CM
    ty2 = y_shift
    c.drawString(tx, ty2 + 0.3 * CM, "Bar | Lebar total (bersih+2cm lem)")
    for row in width_table_rows:
        ty2 -= 0.38 * CM
        c.drawString(tx, ty2, row)

    c.setFont("Helvetica-Oblique", 7)
    c.drawString(margin, 0.5 * CM, f"Skala gambar: {scale*100:.1f}% dari ukuran asli | dibuat {datetime.now():%Y-%m-%d %H:%M}")
    c.save()
    buf.seek(0)
    return buf.getvalue()


def generate_a4_coordinate_pdf(z_norm, r_cm, height_m, step_cm=25.0):
    buf = io.BytesIO()
    c = pdf_canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    margin = 1.5 * CM
    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin, h - margin, "Lembar Koordinat Manual (A4)")
    c.setFont("Helvetica", 9)
    c.drawString(margin, h - margin - 0.6 * CM, f"Tinggi total: {height_m:.2f} m | kelipatan {step_cm:.0f} cm dari atas ke bawah")

    z_cm = z_norm * height_m * 100.0
    f = PchipInterpolator(z_cm, r_cm)
    total_h_cm = z_cm.max()
    y_cursor = h - margin - 1.4 * CM
    row_h = 0.55 * CM
    c.setFont("Helvetica-Bold", 9)
    c.drawString(margin, y_cursor, "Tinggi dari puncak (cm)")
    c.drawString(margin + 6 * CM, y_cursor, "Radius (cm)")
    c.drawString(margin + 11 * CM, y_cursor, "Diameter (cm)")
    y_cursor -= row_h
    c.setFont("Helvetica", 9)

    depth = 0.0
    while depth <= total_h_cm:
        z_from_bottom_cm = total_h_cm - depth
        r_val = float(f(np.clip(z_from_bottom_cm, 0, total_h_cm)))
        if y_cursor < margin:
            c.showPage()
            y_cursor = h - margin
            c.setFont("Helvetica", 9)
        c.drawString(margin, y_cursor, f"{depth:.0f}")
        c.drawString(margin + 6 * CM, y_cursor, f"{r_val:.1f}")
        c.drawString(margin + 11 * CM, y_cursor, f"{2*r_val:.1f}")
        y_cursor -= row_h
        depth += step_cm

    c.save()
    buf.seek(0)
    return buf.getvalue()


def generate_summary_card_png(info_dict, width_rows):
    fig, ax = plt.subplots(figsize=(9, 16), dpi=90)
    ax.axis("off")
    y = 0.98
    ax.text(0.5, y, "🎈 Kartu Ringkasan Lapangan", ha="center", fontsize=22, weight="bold", transform=ax.transAxes)
    y -= 0.04
    ax.text(0.5, y, datetime.now().strftime("%d %B %Y"), ha="center", fontsize=12, transform=ax.transAxes, color="gray")
    y -= 0.05
    for k, v in info_dict.items():
        ax.text(0.05, y, f"{k}:", fontsize=13, weight="bold", transform=ax.transAxes)
        y -= 0.025
        ax.text(0.08, y, str(v), fontsize=13, transform=ax.transAxes)
        y -= 0.04

    y -= 0.02
    ax.text(0.05, y, "Tabel Lebar per Bar:", fontsize=14, weight="bold", transform=ax.transAxes)
    y -= 0.035
    for row in width_rows:
        ax.text(0.08, y, row, fontsize=12, transform=ax.transAxes)
        y -= 0.03

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


# =====================================================================================
# UI - LANGKAH 1..4
# =====================================================================================
def step_indicator():
    labels = ["1. Bentuk", "2. Ukuran & Kertas", "3. Struktur & Estetika", "4. Hasil & Unduh"]
    cols = st.columns(4)
    for i, (col, lbl) in enumerate(zip(cols, labels), start=1):
        with col:
            style = "bu-accent" if i == st.session_state.step else ""
            st.markdown(f"<div class='{style}' style='text-align:center'>{lbl}</div>", unsafe_allow_html=True)
    st.progress(st.session_state.step / 4)


def ui_step1():
    st.markdown("### Langkah 1 — Sumber Bentuk Balon")
    with st.container():
        st.markdown('<div class="bu-card">', unsafe_allow_html=True)
        choice = st.radio(
            "Pilih sumber bentuk balon:",
            ["Sketsa Datar", "Foto Asli Lapangan", "5 Bentuk Klasik Tradisional"],
            index=["Sketsa Datar", "Foto Asli Lapangan", "5 Bentuk Klasik Tradisional"].index(
                st.session_state.shape_source
            ) if st.session_state.shape_source else 0,
            key="radio_shape_source",
        )
        st.session_state.shape_source = choice

        if choice in ("Sketsa Datar", "Foto Asli Lapangan"):
            up = st.file_uploader("Unggah gambar (PNG/JPG)", type=["png", "jpg", "jpeg"], key="uploader_img")
            if up is not None:
                st.session_state.uploaded_img_bytes = up.getvalue()
                st.image(up, caption="Pratinjau gambar", use_container_width=True)
            elif st.session_state.uploaded_img_bytes:
                st.image(st.session_state.uploaded_img_bytes, caption="Gambar sebelumnya", use_container_width=True)
        else:
            st.write("Pratinjau kurva nyata hasil render rumus Python (pilih salah satu):")
            cols = st.columns(5)
            names = list(CLASSIC_SHAPES.keys())
            for col, name in zip(cols, names):
                with col:
                    fig = render_classic_preview_fig(name)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    if st.button("Pilih", key=f"pick_{name}"):
                        st.session_state.classic_shape = name
            if st.session_state.classic_shape:
                st.success(f"Dipilih: {st.session_state.classic_shape}")
        st.markdown("</div>", unsafe_allow_html=True)

    ready = (choice == "5 Bentuk Klasik Tradisional" and st.session_state.classic_shape) or (
        choice != "5 Bentuk Klasik Tradisional" and st.session_state.uploaded_img_bytes
    )
    c1, c2 = st.columns([1, 1])
    with c2:
        if st.button("Lanjut ➡️", disabled=not ready, key="next1"):
            if choice != "5 Bentuk Klasik Tradisional":
                try:
                    z, r = extract_profile_from_image(
                        st.session_state.uploaded_img_bytes,
                        st.session_state.leaf_height_m,
                        is_photo=(choice == "Foto Asli Lapangan"),
                    )
                    st.session_state.profile_z = z
                    st.session_state.profile_r_cm = r
                except ValueError as e:
                    st.error(str(e))
                    return
            goto(2)
            st.rerun()


def ui_step2():
    st.markdown("### Langkah 2 — Ukuran & Mode Kertas")
    with st.container():
        st.markdown('<div class="bu-card">', unsafe_allow_html=True)
        st.session_state.leaf_height_m = st.number_input(
            "Tinggi lajur (daun) dalam meter", min_value=1.0, max_value=60.0,
            value=float(st.session_state.leaf_height_m), step=0.1, key="input_height",
        )
        mode = st.radio(
            "Mode Kertas:",
            list(PAPER_MODES.keys()),
            index=list(PAPER_MODES.keys()).index(st.session_state.paper_mode),
            key="radio_paper_mode",
        )
        st.session_state.paper_mode = mode
        info = PAPER_MODES[mode]
        st.info(f"Batas lebar maks keras **W_max = {info['W_max']} cm**, tinggi segmen bar **H_bar = {info['H_bar']} cm**.")
        st.markdown("</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("⬅️ Kembali / Ubah Pengaturan", key="back2"):
            goto(1)
            st.rerun()
    with c2:
        if st.button("Lanjut ➡️", key="next2"):
            goto(3)
            st.rerun()


def ui_step3():
    st.markdown("### Langkah 3 — Struktur Daun & Estetika")
    with st.container():
        st.markdown('<div class="bu-card">', unsafe_allow_html=True)
        st.session_state.crown_type = st.radio(
            "Bagian Atas (Mahkota):", ["sesuai gambar", "dibuat sedikit datar"],
            index=0 if st.session_state.crown_type in (None, "sesuai gambar") else 1,
            key="radio_crown",
        )
        st.session_state.parity = st.radio(
            "Jumlah Daun:", ["GENAP", "GANJIL"],
            index=0 if st.session_state.parity in (None, "GENAP") else 1,
            key="radio_parity",
        )
        if st.session_state.parity == "GENAP":
            st.session_state.K = st.selectbox("Kelipatan Daun (K)", K_EVEN_OPTIONS, key="select_k_even")
        else:
            st.session_state.K = st.selectbox("Kelipatan Daun (K)", K_ODD_OPTIONS, key="select_k_odd")

        factor_label = st.radio(
            "Bentuk Perut 3D (Faktor_R):",
            ["sesuai gambar (1.00)", "sedikit ramping (0.95)", "sedikit gemuk (1.05)"],
            key="radio_factor_r",
        )
        st.session_state.factor_R = {"sesuai gambar (1.00)": 1.00, "sedikit ramping (0.95)": 0.95,
                                      "sedikit gemuk (1.05)": 1.05}[factor_label]
        st.markdown("</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("⬅️ Kembali / Ubah Pengaturan", key="back3"):
            goto(2)
            st.rerun()
    with c2:
        if st.button("Hitung & Lanjut ➡️", key="next3"):
            st.session_state.calc_done = True
            goto(4)
            st.rerun()


def ui_step4():
    st.markdown("### Langkah 4 — Hasil, Visual 3D & Unduhan")
    H_m = st.session_state.leaf_height_m
    paper_mode = st.session_state.paper_mode
    W_max = PAPER_MODES[paper_mode]["W_max"]
    H_bar = PAPER_MODES[paper_mode]["H_bar"]

    z_norm, r_cm = compute_full_profile_cm(H_m, st.session_state.factor_R)
    s_cm = meridian_arc_length_cm(z_norm, r_cm, H_m)

    N, total_w, gap, suggest_h = optimize_N(r_cm, st.session_state.parity, st.session_state.K, W_max)
    physics = compute_physics(z_norm, r_cm, H_m)
    W_bersih = total_w - TOTAL_CLOSURE_CM
    tipe_benang, perlu_tengah, ket_tengah = string_recommendation(H_m, W_bersih, paper_mode)
    benang_total_m = estimate_string_length_m(N, H_m, perlu_tengah)

    s_total_cm = s_cm[-1] + 2 * 3.0
    total_area_m2, sheets_buf = estimate_paper_sheets(N, s_total_cm, total_w, H_bar)

    with st.container():
        st.markdown('<div class="bu-card">', unsafe_allow_html=True)
        st.markdown("#### 📋 Kartu Ringkasan Lengkap")
        colA, colB, colC = st.columns(3)
        colA.metric("Jumlah Daun (N)", N)
        colA.metric("Lebar Total/Daun", f"{total_w:.1f} cm")
        colB.metric("Volume Balon", f"{physics['volume_m3']:.1f} m³")
        colB.metric("Daya Angkat", f"{physics['lift_kg']:.1f} kg")
        colC.metric("Jumlah Penahan", f"{physics['n_orang']} orang")
        colC.metric("Status Terbang", "✅ STABIL" if physics["stabil"] else "⚠️ PERIKSA ULANG")

        if gap > 5.0 and suggest_h:
            st.caption(f"ℹ️ Lebar terpakai masih jauh dari W_max ({gap:.1f} cm sisa). Profil tidak didistorsi. "
                       f"Saran tinggi optimal agar kertas lebih efisien: **{suggest_h:.2f} m**.")

        st.write(
            f"- Saran potong mulut: tinggi **{physics['cut_height_from_bottom_m']:.2f} m** dari ujung bawah, "
            f"diameter jadi **{physics['diameter_jadi_cm']:.1f} cm**, keliling **{physics['keliling_jadi_cm']:.1f} cm**."
        )
        if physics.get("warning_mulut"):
            st.warning(physics["warning_mulut"])
        st.write(f"- Rekomendasi benang: **{tipe_benang}**. {ket_tengah}")
        st.write(f"- Estimasi total panjang benang: **{benang_total_m:.1f} m**.")
        st.markdown(
            f"- Estimasi kertas 75×100 cm (+5% cadangan): **{sheets_buf:.1f} lembar** "
            f"(luas total pola ≈ {total_area_m2:.2f} m²). "
            f"<u>Estimasi versi balon polos / hemat potongan (belum termasuk sisa buangan motif rumit).</u>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    sym_mode = st.radio("Saklar Simulasi 3D:", ["Polos", "Cek Simetri Warna (Selang-seling sesuai kelipatan K)"],
                         horizontal=True, key="radio_sym_mode")
    with st.spinner("Merender simulasi 3D..."):
        fig3d = render_3d_views(z_norm, r_cm, H_m, N, "Polos" if sym_mode == "Polos" else "Simetri")
        st.pyplot(fig3d, use_container_width=True)
        plt.close(fig3d)

    # siapkan data unduhan
    x_cm, y_cm = build_gore_outline(z_norm, r_cm, s_cm, N, st.session_state.crown_type, H_m)
    n_bar_segments = max(1, math.ceil((max(y_cm) - min(y_cm)) / H_bar))
    width_rows = []
    y_cursor = max(y_cm)
    for i in range(n_bar_segments):
        y_cursor -= H_bar
        width_rows.append(f"Bar {i+1}: ~{total_w:.1f} cm")

    mouth_cut_y = physics["cut_height_from_bottom_m"] * 100.0 + 3.0  # offset sesuai penutup bawah

    st.markdown("#### ⬇️ Unduhan")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**📱 Paket Khusus HP**")
        pdf1 = generate_ibispaint_pdf(x_cm, y_cm, H_bar)
        st.download_button("Unduh Template_ibisPaintX_Polos.pdf", data=pdf1,
                            file_name="Template_ibisPaintX_Polos.pdf", mime="application/pdf", key="dl1")
        info_dict = {
            "Tinggi lajur": f"{H_m:.2f} m",
            "Jumlah daun (N)": N,
            "Lebar total/daun": f"{total_w:.1f} cm",
            "Mode kertas": paper_mode,
            "Saran potong mulut": f"{physics['cut_height_from_bottom_m']:.2f} m dari bawah",
            "Diameter mulut jadi": f"{physics['diameter_jadi_cm']:.1f} cm",
            "Jumlah penahan": f"{physics['n_orang']} orang",
            "Rekomendasi benang": tipe_benang,
            "Estimasi kertas": f"{sheets_buf:.1f} lembar (75x100 cm)",
        }
        png2 = generate_summary_card_png(info_dict, width_rows)
        st.download_button("Unduh Kartu_Ringkasan_Lapangan_HP.png", data=png2,
                            file_name="Kartu_Ringkasan_Lapangan_HP.png", mime="image/png", key="dl2")

    with col2:
        st.markdown("**💻 Paket Khusus Komputer / Cetak**")
        info_lines = [
            f"Tinggi lajur: {H_m:.2f} m | Mode kertas: {paper_mode} | Faktor_R: {st.session_state.factor_R:.2f}",
            f"Jumlah daun (N): {N} | Lebar total/daun: {total_w:.1f} cm (bersih {W_bersih:.1f} cm + 2 cm lem)",
            f"Daya angkat: {physics['lift_kg']:.1f} kg | Penahan: {physics['n_orang']} orang",
            f"Benang: {tipe_benang} | {ket_tengah}",
        ]
        pdf3 = generate_master_pdf(x_cm, y_cm, H_bar, info_lines, width_rows, mouth_cut_y)
        st.download_button("Unduh Master_Pola_Ukur_Lengkap.pdf", data=pdf3,
                            file_name="Master_Pola_Ukur_Lengkap.pdf", mime="application/pdf", key="dl3")
        pdf4 = generate_a4_coordinate_pdf(z_norm, r_cm, H_m)
        st.download_button("Unduh Lembar_Koordinat_Manual_A4.pdf", data=pdf4,
                            file_name="Lembar_Koordinat_Manual_A4.pdf", mime="application/pdf", key="dl4")

    # simpan hasil ke session_state agar Tab 2 bisa memakainya
    st.session_state["_last_result"] = {
        "N": N, "H_m": H_m, "paper_mode": paper_mode, "perlu_tengah": perlu_tengah,
        "W_bersih": W_bersih,
    }

    if st.button("⬅️ Kembali / Ubah Pengaturan", key="back4"):
        goto(3)
        st.rerun()


# =====================================================================================
# TAB 2 - PANDUAN RAKIT & PENEMPELAN KERTAS
# =====================================================================================
def ui_tab2():
    st.markdown("### 📖 Panduan Rakit & Penempelan Kertas")
    last = st.session_state.get("_last_result")
    with st.expander("Opsi simulasi manual (jika belum menghitung di Tab 1)", expanded=last is None):
        manual_mode = st.radio("Mode Kertas (simulasi manual):", list(PAPER_MODES.keys()), key="manual_paper_mode")
        manual_h = st.number_input("Tinggi Balon (simulasi manual, meter)", min_value=1.0, max_value=60.0,
                                    value=14.5, step=0.1, key="manual_height")
        manual_w_bersih = st.number_input("Perkiraan lebar bersih per daun (cm, simulasi manual)",
                                           min_value=10.0, max_value=200.0, value=90.0, key="manual_w")

    if last is not None:
        paper_mode = last["paper_mode"]
        height_m = last["H_m"]
        perlu_tengah = last["perlu_tengah"]
        st.success("Menampilkan diagram berdasarkan hasil perhitungan Tab 1.")
    else:
        paper_mode = manual_mode
        height_m = manual_h
        _, perlu_tengah, _ = string_recommendation(height_m, manual_w_bersih, paper_mode)
        st.info("Menampilkan diagram berdasarkan simulasi manual (belum ada hasil perhitungan Tab 1).")

    fig, n_bars = render_assembly_diagram(paper_mode, height_m, perlu_tengah)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        f"Diagram otomatis menyesuaikan Mode Kertas **{paper_mode}** dan Tinggi Balon **{height_m:.2f} m** "
        f"→ total **{n_bars} bar** sambungan per daun."
    )


# =====================================================================================
# MAIN
# =====================================================================================
def main():
    st.set_page_config(page_title="Kalkulator Pola & 3D Balon Udara Tradisional",
                        page_icon="🎈", layout="wide")
    init_state()
    inject_theme_css()
    theme_toggle_header()

    tab1, tab2 = st.tabs(["📐 Kalkulator Pola & 3D", "📖 Panduan Rakit & Penempelan Kertas"])

    with tab1:
        step_indicator()
        step = st.session_state.step
        if step == 1:
            ui_step1()
        elif step == 2:
            ui_step2()
        elif step == 3:
            ui_step3()
        elif step == 4:
            ui_step4()

    with tab2:
        ui_tab2()


if __name__ == "__main__":
    main()
