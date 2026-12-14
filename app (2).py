# app.py  -  1D MULTI-SOIL CONSOLIDATION SIMULATOR (Streamlit)
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import streamlit as st

st.set_page_config(page_title="Simulator Konsolidasi 1D", layout="wide")

# ============================================================
# 1. BACA DATA DARI FILE TXT (sama seperti kode asli)
# ============================================================
nama_file = "data_konsolidasi.txt"
with open(nama_file, "w") as file:
    file.write("Case 1 : H=4.0, e0=0.90, Cc=0.30, sigma0=100, ds=50\n")
with open(nama_file, "r") as file:
    isi_file = file.read()

data_kasus = {}
for baris in isi_file.splitlines():
    baris = baris.strip()
    if baris == "" or " : " not in baris:
        continue
    nama_case, parameter_str = baris.split(" : ", 1)
    data_kasus[nama_case] = {}
    for bagian in parameter_str.split(","):
        if "=" in bagian:
            kunci, nilai = bagian.split("=")
            data_kasus[nama_case][kunci.strip()] = float(nilai.strip())

data_awal = data_kasus["Case 1"]

# ============================================================
# 2. TEMA WARNA
# ============================================================
LIGHT_BLUE = "#DCEEFF"
SOFT_BLUE = "#B8D8F0"
MEDIUM_BLUE = "#5B9BD5"
BLUE = "#2878B8"
DARK_BLUE = "#174A72"
NAVY = "#102F4A"
PALE_BLUE = "#F3F8FD"
STEEL_BLUE = "#789AB5"

SOIL_COLORS = {"Lempung": DARK_BLUE, "Pasir": BLUE,
               "Lanau": MEDIUM_BLUE, "Organik": STEEL_BLUE}

plt.rcParams["figure.facecolor"] = LIGHT_BLUE
plt.rcParams["axes.facecolor"] = PALE_BLUE
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["text.color"] = NAVY
plt.rcParams["axes.labelcolor"] = NAVY
plt.rcParams["xtick.color"] = NAVY
plt.rcParams["ytick.color"] = NAVY
plt.rcParams["axes.edgecolor"] = STEEL_BLUE

# ============================================================
# 3. PARAMETER TANAH
# ============================================================
SOIL_DATA = {
    "Lempung": {"model": "Terzaghi 1D", "e0": 0.90, "Cc": 0.30, "Cv": 0.50,
                "Es": None, "nu": None, "Ca": 0.000},
    "Pasir": {"model": "Elastic Settlement 1D", "e0": 0.65, "Cc": None,
              "Cv": None, "Es": 20000.0, "nu": 0.30, "Ca": 0.000},
    "Lanau": {"model": "Terzaghi 1D", "e0": 0.80, "Cc": 0.20, "Cv": 1.50,
              "Es": None, "nu": None, "Ca": 0.000},
    "Organik": {"model": "Primary + Secondary Consolidation", "e0": 1.50,
                "Cc": 0.50, "Cv": 0.15, "Es": None, "nu": None, "Ca": 0.04},
}

# ============================================================
# 4. FUNGSI PERHITUNGAN
# ============================================================
def hitung_Sc(H, e0, Cc, sigma0, ds):
    return H / (1 + e0) * Cc * np.log10((sigma0 + ds) / sigma0)


def hitung_U(Tv):
    if Tv <= 0:
        return 0.0
    jumlah = 0.0
    for m in range(100):
        M = (2 * m + 1) * np.pi / 2
        jumlah += 2 / M**2 * np.exp(-(M**2) * Tv)
    return float(np.clip(1 - jumlah, 0, 1))


def hitung_air(z, Tv):
    z = np.asarray(z)
    if Tv <= 0:
        return np.ones(len(z))
    tekanan = np.zeros(len(z))          # (diperbaiki: sebelumnya ada di bawah return)
    for m in range(100):
        M = (2 * m + 1) * np.pi / 2
        tekanan += 2 / M * np.sin(M * z) * np.exp(-(M**2) * Tv)
    return np.clip(tekanan, 0, 1)


def hitung_t90(Hdr, Cv):
    return 0.848 * Hdr**2 / Cv


def hitung_t99(Hdr, Cv):
    return 1.78 * Hdr**2 / Cv

# ============================================================
# 5. MODEL TANAH
# ============================================================
def model_konsolidasi(H, e0, Cc, sigma0, ds, Cv, waktu):
    Hdr = H / 2
    Sc = hitung_Sc(H, e0, Cc, sigma0, ds)
    Tv = Cv * waktu / Hdr**2
    U = hitung_U(Tv)
    St = U * Sc
    return {"Sc": Sc, "St": St, "Tv": Tv, "U": U,
            "t90": hitung_t90(Hdr, Cv), "t99": hitung_t99(Hdr, Cv),
            "Hdr": Hdr, "St_primary": St, "St_secondary": 0.0}


def model_pasir(H, ds, Es, nu):
    M = Es * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    Sc = H * ds / M
    return {"Sc": Sc, "St": Sc, "Tv": None, "U": None, "t90": None,
            "t99": None, "Hdr": H / 2, "St_primary": Sc, "St_secondary": 0.0}


def model_organik(H, e0, Cc, sigma0, ds, Cv, Ca, waktu):
    Hdr = H / 2
    Sc_primary = hitung_Sc(H, e0, Cc, sigma0, ds)
    Tv = Cv * waktu / Hdr**2
    U = hitung_U(Tv)
    St_primary = U * Sc_primary
    t90 = hitung_t90(Hdr, Cv)
    t99 = hitung_t99(Hdr, Cv)
    if waktu > t90:
        St_secondary = Ca * H / (1 + e0) * np.log10(waktu / t90)
    else:
        St_secondary = 0.0
    return {"Sc": Sc_primary, "St": St_primary + St_secondary, "Tv": Tv,
            "U": U, "t90": t90, "t99": t99, "Hdr": Hdr,
            "St_primary": St_primary, "St_secondary": St_secondary}


def hitung_tanah(jenis, H, e0, Cc, sigma0, ds, Cv, Es, nu, Ca, waktu):
    if jenis in ["Lempung", "Lanau"]:
        return model_konsolidasi(H, e0, Cc, sigma0, ds, Cv, waktu)
    elif jenis == "Pasir":
        return model_pasir(H, ds, Es, nu)
    elif jenis == "Organik":
        return model_organik(H, e0, Cc, sigma0, ds, Cv, Ca, waktu)

# ============================================================
# 6. FUNGSI GRAFIK
# ============================================================
def grafik_tanah(ax, St, H, jenis):
    warna = SOIL_COLORS[jenis]
    tinggi_akhir = max(H - St, 0)

    ax.add_patch(Rectangle((0.2, 0), 1.1, H, facecolor=SOFT_BLUE,
                           edgecolor=NAVY, linewidth=1.5))
    ax.add_patch(Rectangle((2.0, 0), 1.1, tinggi_akhir, facecolor=warna,
                           edgecolor=NAVY, linewidth=1.5))
    ax.add_patch(Rectangle((0.2, -0.15), 2.9, 0.15, facecolor=NAVY,
                           edgecolor=NAVY))
    ax.add_patch(Rectangle((2.0, tinggi_akhir), 1.1, 0.20,
                           facecolor=STEEL_BLUE, edgecolor=NAVY))
    ax.add_patch(Rectangle((2.22, tinggi_akhir + 0.20), 0.66, 0.85,
                           facecolor=BLUE, edgecolor=NAVY))
    ax.plot([2.15, 2.55, 2.95],
            [tinggi_akhir + 1.05, tinggi_akhir + 1.35, tinggi_akhir + 1.05],
            color=NAVY, linewidth=2)
    ax.annotate("", xy=(1.65, tinggi_akhir), xytext=(1.65, H),
                arrowprops=dict(arrowstyle="<->", color=BLUE, linewidth=2))

    ax.text(0.75, -0.48, "SEBELUM", ha="center", fontweight="bold")
    ax.text(2.55, -0.48, "SESUDAH", ha="center", fontweight="bold")
    ax.text(0.5, 0.95, f"Penurunan: {St*100:.2f} cm",
            transform=ax.transAxes, color=BLUE, fontweight="bold")
    ax.set_title(f"01 | VISUALISASI TANAH {jenis.upper()}",
                 color=DARK_BLUE, fontweight="bold")
    ax.set_xlim(0, 3.5)
    ax.set_ylim(-0.7, H + 1.8)
    ax.set_ylabel("Ketinggian / Kedalaman (m)")
    ax.grid(alpha=0.2)


def grafik_air(ax, jenis, H, ds, Cv, waktu):
    ax.set_title("02 | TEKANAN AIR PORI", color=DARK_BLUE, fontweight="bold")

    if jenis == "Pasir":
        ax.text(0.5, 0.5,
                "PASIR\n\nRespons diasumsikan drained.\n"
                "Tidak dimodelkan dengan\npersamaan konsolidasi Terzaghi.",
                ha="center", va="center", transform=ax.transAxes,
                color=DARK_BLUE, fontsize=10)
        ax.set_xlabel("Tekanan air pori (kPa)")
        ax.set_ylabel("Kedalaman (m)")
        ax.set_ylim(H, 0)
        ax.grid(alpha=0.2)
        return

    Hdr = H / 2
    z = np.linspace(0, 1, 150)
    kedalaman = z * Hdr
    Tv = Cv * waktu / Hdr**2
    tekanan = hitung_air(z, Tv) * ds

    ax.fill_betweenx(kedalaman, 0, tekanan, color=SOFT_BLUE, alpha=0.8)
    ax.plot(tekanan, kedalaman, color=BLUE, linewidth=2.5,
            label="Tekanan saat ini")
    ax.axvline(ds, color=NAVY, linestyle="--", label="Tekanan awal")
    ax.set_xlabel("Tekanan air pori (kPa)")
    ax.set_ylabel("Jarak dari batas drainase (m)")
    ax.set_xlim(0, max(ds * 1.15, 10))
    ax.set_ylim(Hdr, 0)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)


def grafik_konsolidasi(ax, jenis, H, sigma0, ds, e0, Cc, Cv, Es, nu, Ca,
                       waktu, hasil):
    t = np.linspace(0, 30, 300)
    penurunan = [hitung_tanah(jenis, H, e0, Cc, sigma0, ds, Cv, Es, nu, Ca,
                              ti)["St"] * 100 for ti in t]
    warna = SOIL_COLORS[jenis]

    ax.plot(t, penurunan, color=warna, linewidth=3, label="Progres Penurunan")
    ax.fill_between(t, 0, penurunan, color=SOFT_BLUE, alpha=0.5)
    ax.axhline(hasil["Sc"] * 100, color=DARK_BLUE, linestyle="--",
               label="Penurunan Primer Maks")
    if hasil["t90"] is not None:
        ax.axvline(hasil["t90"], color=STEEL_BLUE, linestyle=":", linewidth=2,
                   label=f"U90% ({hasil['t90']:.2f} thn)")
    ax.plot(waktu, hasil["St"] * 100, "o", color=NAVY, markersize=9,
            label="Waktu Saat Ini")
    ax.set_title("03 | KURVA PENURUNAN", color=DARK_BLUE, fontweight="bold")
    ax.set_xlabel("Waktu (tahun)")
    ax.set_ylabel("Penurunan (cm)")
    ax.set_xlim(0, 30)
    ax.set_ylim(-0.5, max(max(penurunan) * 1.2, 1))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

# ============================================================
# 7. SIMULASI (menggambar + ringkasan)
# ============================================================
def parameter_valid(jenis, H, e0, Cc, sigma0, ds, Cv, Es, nu, Ca):
    if H <= 0 or sigma0 <= 0 or ds < 0 or e0 <= -1 or Ca < 0:
        return False
    if jenis != "Pasir" and (Cc <= 0 or Cv <= 0):
        return False
    if jenis == "Pasir" and (Es <= 0 or nu <= -1 or nu >= 0.5):
        return False
    return True


def gambar_simulasi(jenis, H, e0, Cc, sigma0, ds, Cv, Es, nu, Ca, waktu):
    hasil = hitung_tanah(jenis, H, e0, Cc, sigma0, ds, Cv, Es, nu, Ca, waktu)

    fig, ax = plt.subplots(1, 3, figsize=(17, 6),
                           gridspec_kw={"width_ratios": [1, 1, 1.4]})
    grafik_tanah(ax[0], hasil["St"], H, jenis)
    grafik_air(ax[1], jenis, H, ds, Cv, waktu)
    grafik_konsolidasi(ax[2], jenis, H, sigma0, ds, e0, Cc, Cv, Es, nu, Ca,
                       waktu, hasil)
    fig.suptitle(f"1D SOIL CONSOLIDATION SIMULATOR | {jenis.upper()}",
                 fontsize=14, fontweight="bold", color=NAVY)
    fig.tight_layout()
    return fig, hasil


def tampil_ringkasan(jenis, H, waktu, hasil):
    st.subheader("Ringkasan Hasil Simulasi")
    c1, c2, c3 = st.columns(3)
    c1.metric("Penurunan saat ini", f"{hasil['St']*100:.2f} cm")
    c2.metric("Penurunan primer maks", f"{hasil['Sc']*100:.2f} cm")
    if hasil["U"] is not None:
        c3.metric("Derajat konsolidasi (U)", f"{hasil['U']*100:.2f} %")
    else:
        c3.metric("Derajat konsolidasi (U)", "Tidak dihitung")

    baris = [
        f"Jenis Tanah               : {jenis}",
        f"Model Perhitungan         : {SOIL_DATA[jenis]['model']}",
        f"Tebal Lapisan (H)         : {H:.2f} m",
        "Kondisi Drainase          : Double Drainage",
        f"Waktu Simulasi            : {waktu:.2f} tahun",
    ]
    if hasil["U"] is not None:
        baris += [
            f"Faktor Waktu (Tv)         : {hasil['Tv']:.4f}",
            f"Estimasi Waktu U90%       : {hasil['t90']:.2f} tahun",
            f"Estimasi Waktu U99%       : {hasil['t99']:.2f} tahun",
        ]
    if jenis == "Organik":
        baris.append(
            f"Penurunan Sekunder        : {hasil['St_secondary']*100:.2f} cm")
    st.code("\n".join(baris))

    if jenis == "Pasir":
        st.info("Penurunan elastis diasumsikan terjadi segera.")
    elif hasil["U"] < 0.90:
        st.warning("Konsolidasi belum mencapai 90%.")
    elif hasil["U"] < 0.99:
        st.success("Konsolidasi telah mencapai 90%.")
    else:
        st.success("Konsolidasi primer telah mencapai 99%.")

# ============================================================
# 8. ANTARMUKA STREAMLIT
# ============================================================
st.markdown(
    """
    <div style="background:linear-gradient(135deg,#174A72,#2878B8);color:white;
    padding:18px;border-radius:12px;text-align:center;margin-bottom:15px;">
    <h2 style="margin:0;">1D MULTI-SOIL CONSOLIDATION SIMULATOR</h2>
    <p style="margin:5px 0 0 0;">Interactive Soil Mechanics App | Blue Ocean Edition</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Input")
    pilihan = {"Tanah Lempung (Clay)": "Lempung", "Tanah Pasir (Sand)": "Pasir",
               "Tanah Lanau (Silt)": "Lanau", "Tanah Organik (Organic Soil)": "Organik"}
    jenis = pilihan[st.selectbox("Jenis Tanah", list(pilihan.keys()))]
    d = SOIL_DATA[jenis]

    st.subheader("Parameter Umum")
    H = st.number_input("H (m)", value=data_awal["H"], key="H")
    sigma0 = st.number_input("σ0' (kPa)", value=data_awal["sigma0"], key="s0")
    ds = st.number_input("Δσ (kPa)", value=data_awal["ds"], key="ds")

    # key memuat nama jenis tanah -> nilai default ikut berganti saat tanah diganti
    st.subheader(f"Parameter Tanah {jenis}")
    e0, Cc, Cv, Es, nu, Ca = d["e0"], 0.30, 0.50, 20000.0, 0.30, d["Ca"]
    if jenis == "Pasir":
        Es = st.number_input("Es (kPa)", value=d["Es"], key=f"Es_{jenis}")
        nu = st.number_input("ν", value=d["nu"], key=f"nu_{jenis}")
        st.caption("e0, Cc, dan Cv tidak digunakan pada model pasir.")
    else:
        e0 = st.number_input("e0", value=d["e0"], key=f"e0_{jenis}")
        Cc = st.number_input("Cc", value=d["Cc"], key=f"Cc_{jenis}")
        Cv = st.number_input("Cv (m²/thn)", value=d["Cv"], key=f"Cv_{jenis}")
        if jenis == "Organik":
            Ca = st.number_input("Cα", value=d["Ca"], key=f"Ca_{jenis}",
                                 format="%.3f")

    st.subheader("Waktu")
    if "waktu" not in st.session_state:
        st.session_state["waktu"] = 0
    waktu = st.slider("Waktu (tahun)", 0, 30, key="waktu")
    putar = st.button("▶ Play animasi")

if not parameter_valid(jenis, H, e0, Cc, sigma0, ds, Cv, Es, nu, Ca):
    st.error("PERINGATAN: Periksa kembali nilai parameter.")
    st.stop()

tempat_grafik = st.empty()
tempat_ringkasan = st.container()

if putar:
    for tahun in range(0, 31):
        fig, hasil = gambar_simulasi(jenis, H, e0, Cc, sigma0, ds, Cv, Es,
                                     nu, Ca, float(tahun))
        tempat_grafik.pyplot(fig)
        plt.close(fig)
        time.sleep(0.15)
    waktu_tampil = 30.0
else:
    waktu_tampil = float(waktu)
    fig, hasil = gambar_simulasi(jenis, H, e0, Cc, sigma0, ds, Cv, Es, nu,
                                 Ca, waktu_tampil)
    tempat_grafik.pyplot(fig)
    plt.close(fig)

with tempat_ringkasan:
    tampil_ringkasan(jenis, H, waktu_tampil, hasil)
