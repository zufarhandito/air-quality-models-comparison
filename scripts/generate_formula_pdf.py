"""Generate a clean, publication-grade 5-page A4 PDF summarizing all formulas,
architecture, tensor shapes, and algorithm steps of CIST-GNN + Future Weather Fusion.

Output:
    outputs/Rumus_dan_Algoritma_CIST_GNN_Future_Weather_Fusion.pdf
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

NAVY = "#1B365D"
TEAL = "#0E7C7B"
SLATE = "#334155"
MUTED = "#64748B"
LIGHT_BG = "#F8FAFC"
ACCENT_BG = "#EFF6FF"
TEAL_BG = "#ECFDF5"
WARN_BG = "#FFFBEB"
BORDER = "#CBD5E1"
DARK = "#0F172A"

A4_W, A4_H = 8.27, 11.69  # inches


def _new_page(page_num: int, total_pages: int, section_tag: str) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(A4_W, A4_H), dpi=200)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Top accent bar
    ax.add_patch(patches.Rectangle((0.0, 0.965), 1.0, 0.035, facecolor=NAVY, edgecolor="none"))
    ax.text(
        0.05,
        0.982,
        "CIST-GNN + Future Weather Fusion  |  Panduan Rumus & Algoritma",
        color="white",
        fontsize=9.5,
        fontweight="bold",
        va="center",
    )
    ax.text(
        0.95,
        0.982,
        section_tag,
        color="#CBD5E1",
        fontsize=8.5,
        va="center",
        ha="right",
    )

    # Footer
    ax.plot([0.05, 0.95], [0.038, 0.038], color=BORDER, linewidth=0.8)
    ax.text(
        0.05,
        0.022,
        "Chauhan et al. (2026) Backbone + Yogyakarta BAB 3 Extension (B5_CIST_Gauss_Gated)",
        color=MUTED,
        fontsize=7.5,
        va="center",
    )
    ax.text(
        0.95,
        0.022,
        f"Halaman {page_num} / {total_pages}",
        color=MUTED,
        fontsize=8.0,
        fontweight="bold",
        va="center",
        ha="right",
    )
    return fig, ax


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = LIGHT_BG,
    edgecolor: str = BORDER,
    lw: float = 1.0,
    ls: str = "-",
) -> None:
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.01",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
    )
    ax.add_patch(patch)


def _formula_card(
    ax: plt.Axes,
    y_top: float,
    height: float,
    title: str,
    formula_lines: list[str],
    note: str,
    accent: str = NAVY,
    bg: str = LIGHT_BG,
) -> float:
    y_bot = y_top - height
    _box(ax, 0.055, y_bot, 0.89, height, facecolor=bg, edgecolor=BORDER, lw=0.9)
    # Left color stripe
    ax.add_patch(patches.Rectangle((0.055, y_bot), 0.008, height, facecolor=accent, edgecolor="none"))
    ax.text(0.075, y_top - 0.018, title, color=accent, fontsize=9.8, fontweight="bold", va="top")

    curr_y = y_top - 0.044
    step = 0.036 if len(formula_lines) <= 2 else 0.031
    for line in formula_lines:
        ax.text(0.50, curr_y, line, color=DARK, fontsize=10.5, ha="center", va="top")
        curr_y -= step

    ax.text(
        0.075,
        y_bot + 0.012,
        note,
        color=SLATE,
        fontsize=8.2,
        va="bottom",
        linespacing=1.35,
    )
    return y_bot - 0.016


def _page_1_architecture(pdf: PdfPages, total_pages: int) -> None:
    fig, ax = _new_page(1, total_pages, "1. Arsitektur & Peta Tensor")

    ax.text(
        0.055,
        0.935,
        "Arsitektur CIST-GNN + Node-Wise Future Weather Fusion",
        color=NAVY,
        fontsize=14.5,
        fontweight="bold",
        va="top",
    )
    ax.text(
        0.055,
        0.905,
        "Bagaimana backbone CIST-GNN milik Chauhan et al. (2026) digabungkan secara paralel (Late Fusion)\n"
        "dengan prakiraan cuaca operasional (Open-Meteo / BMKG) dan konteks kalender WIB untuk 3 stasiun Yogyakarta.",
        color=SLATE,
        fontsize=9.0,
        va="top",
        linespacing=1.4,
    )

    # Visual Architecture Diagram with exact tensor shapes
    # Left branch: Historical
    _box(ax, 0.06, 0.77, 0.40, 0.085, facecolor=ACCENT_BG, edgecolor=NAVY, lw=1.2)
    ax.text(0.26, 0.835, "CABANG 1: Data Historis (t - L + 1 .. t)", color=NAVY, fontsize=9.2, fontweight="bold", ha="center", va="center")
    ax.text(0.26, 0.808, "PM2.5 + Cuaca Lokal Teramati (L = 12 jam)", color=SLATE, fontsize=8.3, ha="center", va="center")
    ax.text(0.26, 0.785, r"Tensor: $X_{\mathrm{hist}} \in \mathbb{R}^{B \times 3 \times 12 \times 10}$", color=NAVY, fontsize=8.5, ha="center", va="center")

    # Right branch: Future Weather
    _box(ax, 0.54, 0.77, 0.40, 0.085, facecolor=TEAL_BG, edgecolor=TEAL, lw=1.2, ls="--")
    ax.text(0.74, 0.835, "CABANG 2: Prakiraan Cuaca (as-of <= t)", color=TEAL, fontsize=9.2, fontweight="bold", ha="center", va="center")
    ax.text(0.74, 0.808, "Open-Meteo (1j) / BMKG (12j rilis) + Kalender WIB", color=SLATE, fontsize=8.3, ha="center", va="center")
    ax.text(0.74, 0.785, r"$W_{t+h|t} \in \mathbb{R}^{B \times 3 \times 15}$  &  $C_{t+h} \in \mathbb{R}^{B \times 3 \times 6}$", color=TEAL, fontsize=8.5, ha="center", va="center")

    # Arrows down
    ax.annotate("", xy=(0.26, 0.725), xytext=(0.26, 0.768), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4))
    ax.annotate("", xy=(0.74, 0.725), xytext=(0.74, 0.768), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4))

    # Left encoder: CIST-GNN backbone
    _box(ax, 0.06, 0.615, 0.40, 0.105, facecolor="white", edgecolor=NAVY, lw=1.3)
    ax.text(0.26, 0.70, "Backbone CIST-GNN (Chauhan + Modifikasi)", color=NAVY, fontsize=9.2, fontweight="bold", ha="center", va="center")
    ax.text(0.26, 0.672, "1. Feature Attention (Softmax, 10 fitur)", color=SLATE, fontsize=8.2, ha="center", va="center")
    ax.text(0.26, 0.650, "2. Distance-Modulated Gaussian GAT (4 heads)", color=TEAL, fontsize=8.2, fontweight="bold", ha="center", va="center")
    ax.text(0.26, 0.628, r"3. Temporal GRU (d=32)  $\rightarrow$  $H_t \in \mathbb{R}^{B \times 3 \times 32}$", color=SLATE, fontsize=8.2, ha="center", va="center")

    # Right encoder: Future Weather Encoder
    _box(ax, 0.54, 0.615, 0.40, 0.105, facecolor="white", edgecolor=TEAL, lw=1.3)
    ax.text(0.74, 0.70, "Future Weather Encoder (MLP 2 Lapis)", color=TEAL, fontsize=9.2, fontweight="bold", ha="center", va="center")
    ax.text(0.74, 0.672, "Linear(15 -> 16) -> ReLU -> Dropout", color=SLATE, fontsize=8.2, ha="center", va="center")
    ax.text(0.74, 0.650, "Linear(16 -> 16) -> ReLU", color=SLATE, fontsize=8.2, ha="center", va="center")
    ax.text(0.74, 0.628, r"Output: $Z_{t+h|t} \in \mathbb{R}^{B \times 3 \times 16}$  (+ $C_{t+h}$)", color=TEAL, fontsize=8.3, ha="center", va="center")

    # Merging arrows to Fusion
    ax.annotate("", xy=(0.35, 0.562), xytext=(0.26, 0.612), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4))
    ax.annotate("", xy=(0.65, 0.562), xytext=(0.74, 0.612), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4))

    # Fusion Block (Dark hero box matching user's diagram)
    _box(ax, 0.10, 0.475, 0.80, 0.082, facecolor=DARK, edgecolor=DARK, lw=1.2)
    ax.text(0.50, 0.535, "NODE-WISE FUTURE WEATHER FUSION (NOVELTI SKRIPSI)", color="white", fontsize=9.8, fontweight="bold", ha="center", va="center")
    ax.text(0.50, 0.509, "Komparasi H1:  Concatenation [H || Z || C] (Pers. 2.10)   vs   Gated Fusion g(C) (Pers. 2.11)", color="#E2E8F0", fontsize=8.4, ha="center", va="center")
    ax.text(0.50, 0.488, r"Output Terfusi per Stasiun: $F_{t+h} \in \mathbb{R}^{B \times 3 \times 32}$  +  Diagnostik Gate $g \in (0,1)^{32}$", color="#5EEAD4", fontsize=8.4, ha="center", va="center")

    # Arrow down to Head
    ax.annotate("", xy=(0.50, 0.432), xytext=(0.50, 0.472), arrowprops=dict(arrowstyle="->", color=DARK, lw=1.5))

    # Prediction Head
    _box(ax, 0.18, 0.365, 0.64, 0.062, facecolor=WARN_BG, edgecolor="#D97706", lw=1.2)
    ax.text(0.50, 0.408, "MLP Regression Head + Denormalisasi Z-Score", color="#92400E", fontsize=9.2, fontweight="bold", ha="center", va="center")
    ax.text(0.50, 0.382, r"Linear(32 -> 16) -> ReLU -> Dropout -> Linear(16 -> 1)  $\rightarrow$  $\hat{y}_{t+h} \in \mathbb{R}^{B \times 3 \times 1}$ ($\mu\mathrm{g/m}^3$)", color=DARK, fontsize=8.4, ha="center", va="center")

    # Feature Inventory Box
    _box(ax, 0.055, 0.065, 0.89, 0.275, facecolor=LIGHT_BG, edgecolor=BORDER, lw=1.0)
    ax.text(0.075, 0.325, "Rincian Lengkap 3 Blok Fitur Input (Total 31 Fitur Terstruktur)", color=NAVY, fontsize=10.0, fontweight="bold", va="top")

    feat_text = (
        "1. Fitur Historis X_hist (10 fitur x 12 jam terakhir, per stasiun):\n"
        "   • Kontinu (di-scale Z-score train-only): PM2.5 (ug/m3), TEMP (C), RH (%), PRES (hPa), WSPM (m/s)\n"
        "   • Siklikal & Kualitas Data (tidak di-scale): WD_SIN, WD_COS, STALE_FLAG, PM25_MASK, WX_MASK\n\n"
        "2. Fitur Prakiraan Cuaca Masa Depan W_{t+h|t} (15 fitur operasional, terbit <= t):\n"
        "   • Kondisi tepat di jam target t+h (10 fitur): suhu, RH, curah hujan (precip), rain, peluang hujan (%),\n"
        "     kecepatan angin (m/s), sin/cos arah angin, tekanan permukaan (hPa), tutupan awan (%).\n"
        "   • Ringkasan trajektori sepanjang t+1 .. t+h (5 fitur): rata-rata suhu, rata-rata RH, rata-rata angin,\n"
        "     TOTAL akumulasi curah hujan (efek washout polutan), dan rata-rata tutupan awan.\n\n"
        "3. Fitur Kalender Target C_{t+h} (6 fitur siklikal WIB):\n"
        "   • sin/cos Jam (P=24), sin/cos Hari dalam Minggu (P=7), sin/cos Bulan (P=12)."
    )
    ax.text(0.075, 0.295, feat_text, color=DARK, fontsize=8.1, va="top", linespacing=1.42)

    pdf.savefig(fig)
    plt.close(fig)


def _page_2_preprocessing_graph(pdf: PdfPages, total_pages: int) -> None:
    fig, ax = _new_page(2, total_pages, "2. Anti-Leakage & Graf Gaussian")

    ax.text(
        0.055,
        0.935,
        "Tahap 0: Preprocessing Anti-Leakage & Graf Spasial Gaussian",
        color=NAVY,
        fontsize=14.0,
        fontweight="bold",
        va="top",
    )

    y = 0.895
    y = _formula_card(
        ax,
        y,
        0.165,
        "Persamaan (3.1) — Strict Causal As-Of Join (Prakiraan Cuaca Operasional)",
        [
            r"$t_{\mathrm{issue}}^{*} = \max\{\, t_{\mathrm{issue}} \;|\; t_{\mathrm{issue}} \leq t \;\mathrm{dan}\; (t+h) \in \mathrm{Valid}(t_{\mathrm{issue}}) \,\}$",
            r"$W_{t+h|t} = \mathrm{ExtractFeatures}\!\left(\,\mathrm{Forecast}(t_{\mathrm{issue}}^{*}),\; t+1 \dots t+h\,\right)$",
        ],
        "Makna: Saat memprediksi dari jam origin t, model HANYA boleh memakai ramalan cuaca yang sudah terbit\n"
        "pada atau sebelum t (bukan cuaca aktual masa depan / hindsight). Menjamin evaluasi 100% jujur & operasional.",
        accent=TEAL,
        bg=TEAL_BG,
    )

    y = _formula_card(
        ax,
        y,
        0.150,
        "Persamaan (3.2) — Encoding Siklikal Kalender WIB & Arah Angin",
        [
            r"$x_{\sin} = \sin\!\left(\frac{2\pi \cdot x}{P}\right), \qquad x_{\cos} = \cos\!\left(\frac{2\pi \cdot x}{P}\right)$",
        ],
        "Dengan periode P = 24 (jam WIB), P = 7 (hari), P = 12 (bulan), dan P = 360 (derajat arah angin).\n"
        "Menjaga kontinuitas siklikal: misalnya jam 23:00 dan 00:00 tetap berdekatan secara matematis.",
        accent=NAVY,
    )

    y = _formula_card(
        ax,
        y,
        0.155,
        "Normalisasi Z-Score Khusus Training Split (Anti Data Leakage)",
        [
            r"$\tilde{x}_{c} = \frac{x_{c} - \mu_{c,\mathrm{train}}}{\sigma_{c,\mathrm{train}}}, \qquad \hat{y}_{\mu\mathrm{g/m}^3} = \hat{y}_{\mathrm{norm}} \cdot \sigma_{\mathrm{PM2.5,train}} + \mu_{\mathrm{PM2.5,train}}$",
        ],
        "Rata-rata (mu) dan simpangan baku (sigma) dihitung HANYA dari partisi Train (70%), lalu dipakai untuk Val (15%),\n"
        "Test (15%), dan Live Inference. Target PM2.5 pada Val & Test memiliki 0% imputasi (murni observasi asli).",
        accent=NAVY,
    )

    y = _formula_card(
        ax,
        y,
        0.295,
        "Persamaan (2.4) — Graf Spasial: Jarak Haversine & Kernel Gaussian (Modifikasi Utama 1)",
        [
            r"$d_{ij} = 2 R \arcsin\!\left(\sqrt{\sin^2\!\left(\frac{\Delta\phi}{2}\right) + \cos\phi_i\cos\phi_j\sin^2\!\left(\frac{\Delta\lambda}{2}\right)}\right), \quad R = 6371\;\mathrm{km}$",
            r"$A_{ij}^{\mathrm{Gauss}} = \exp\!\left(-\frac{d_{ij}^{2}}{2\sigma^{2}}\right), \qquad A_{ii} = 1, \qquad \sigma = \mathrm{median}_{i\neq j}(d_{ij}) = 14{,}71\;\mathrm{km}$",
        ],
        "Mengapa Gaussian? Pada metode asli Chauhan (d < 30 km -> 1), ketiga stasiun Jogja semuanya < 30 km sehingga\n"
        "menjadi graf lengkap biner K3 (semua bernilai 1, buta jarak). Dengan kernel Gaussian, jarak tetap terbedakan:\n"
        "  • BMKG Sleman <-> DTETI UGM (4,36 km)          : A_01 = 0,957  (pengaruh spasial sangat kuat)\n"
        "  • DTETI UGM   <-> Amaranta Prambanan (14,72 km): A_12 = 0,607  (pengaruh spasial sedang)\n"
        "  • BMKG Sleman <-> Amaranta Prambanan (17,22 km): A_02 = 0,504  (pengaruh spasial lebih lemah)",
        accent=TEAL,
        bg=TEAL_BG,
    )

    pdf.savefig(fig)
    plt.close(fig)


def _page_3_backbone(pdf: PdfPages, total_pages: int) -> None:
    fig, ax = _new_page(3, total_pages, "3. Backbone CIST-GNN + Gaussian GAT")

    ax.text(
        0.055,
        0.935,
        "Cabang 1: Backbone CIST-GNN (Chauhan et al., 2026 + Gaussian GAT)",
        color=NAVY,
        fontsize=13.8,
        fontweight="bold",
        va="top",
    )
    ax.text(
        0.055,
        0.907,
        "Cabang ini bertugas merangkum pola historis 12 jam terakhir dari 3 stasiun menjadi satu vektor representasi H_t.",
        color=SLATE,
        fontsize=8.8,
        va="top",
    )

    y = 0.875
    y = _formula_card(
        ax,
        y,
        0.175,
        "Tahap 1 — Interpretable Feature Attention (Chauhan Pers. 7–8)",
        [
            r"$\alpha = \mathrm{Softmax}\!\left(W_f X_{\mathrm{hist}} + b_f\right) \in [0, 1]^{B \times N \times L \times F}, \qquad \sum_{f=1}^{F} \alpha_f = 1$",
            r"$X' = \alpha \odot X_{\mathrm{hist}}$",
        ],
        "Setiap fitur historis (PM2.5, suhu, RH, angin, dll.) diberi bobot kepentingan otomatis yang jumlahnya = 1.\n"
        "Bobot alpha ini juga disimpan untuk interpretabilitas (fitur mana yang paling dominan memengaruhi prediksi).",
        accent=NAVY,
    )

    y = _formula_card(
        ax,
        y,
        0.285,
        "Tahap 2 — Distance-Modulated Multi-Head Gaussian GAT (BAB 3 Pers. 3.3)",
        [
            r"$e_{ij}^{(k)} = \mathrm{LeakyReLU}\!\left(a_{\mathrm{src}}^{(k)\top}(W^{(k)} x'_{i,\tau}) + a_{\mathrm{dst}}^{(k)\top}(W^{(k)} x'_{j,\tau})\right)$",
            r"$\alpha_{ij}^{(k)} = \frac{A_{ij}\exp\!\left(e_{ij}^{(k)}\right)}{\sum_{m=1}^{N} A_{im}\exp\!\left(e_{im}^{(k)}\right)} = \mathrm{Softmax}_j\!\left(e_{ij}^{(k)} + \log A_{ij}\right)$",
            r"$s_{i,\tau} = \mathrm{Dropout}\!\left(\mathrm{ReLU}\!\left(\frac{1}{K}\sum_{k=1}^{K}\sum_{j=1}^{N} \alpha_{ij}^{(k)} W^{(k)} x'_{j,\tau} + b\right)\right) \in \mathbb{R}^{d}$",
        ],
        "Diterapkan pada setiap langkah waktu tau = 1..L dengan K = 4 head dan d = 32.\n"
        "• Jika A_ij = biner K3 (1 semua), maka log(A_ij) = 0 (GAT standar Chauhan).\n"
        "• Jika A_ij = Gaussian, maka log(A_ij) menyuntikkan prior jarak: stasiun dekat (Sleman-UGM, log 0.957 = -0.044)\n"
        "  lebih diprioritaskan daripada stasiun jauh (Sleman-Prambanan, log 0.504 = -0.685), namun tetap adaptif terhadap data!",
        accent=TEAL,
        bg=TEAL_BG,
    )

    y = _formula_card(
        ax,
        y,
        0.285,
        "Tahap 3 — Temporal GRU (Chauhan Pers. 12–15) -> Representasi Historis H_t",
        [
            r"$r_{\tau} = \sigma\!\left(W_r s_{i,\tau} + U_r h_{i,\tau-1} + b_r\right), \qquad z_{\tau} = \sigma\!\left(W_z s_{i,\tau} + U_z h_{i,\tau-1} + b_z\right)$",
            r"$\tilde{h}_{i,\tau} = \tanh\!\left(W_h s_{i,\tau} + U_h (r_{\tau} \odot h_{i,\tau-1}) + b_h\right)$",
            r"$h_{i,\tau} = (1 - z_{\tau}) \odot h_{i,\tau-1} + z_{\tau} \odot \tilde{h}_{i,\tau}, \qquad H_{t,i} = h_{i,L} \in \mathbb{R}^{32}$",
        ],
        "GRU membaca urutan fitur spasial [s_{i,1}, s_{i,2}, ..., s_{i,12}] secara kronologis untuk menangkap tren naik/turun PM2.5.\n"
        "Status tersembunyi terakhir pada jam ke-L (H_t) merangkum seluruh informasi spatio-temporal masa lalu.\n"
        "Pada paper Chauhan asli, H_t langsung masuk lapisan Linear(d -> 1). Di skripsi kita, H_t diteruskan ke modul Fusion!",
        accent=NAVY,
    )

    pdf.savefig(fig)
    plt.close(fig)


def _page_4_fusion(pdf: PdfPages, total_pages: int) -> None:
    fig, ax = _new_page(4, total_pages, "4. Future Weather Fusion & Head")

    ax.text(
        0.055,
        0.935,
        "Cabang 2 & Node-Wise Future Weather Fusion (Novelti Utama Skripsi)",
        color=NAVY,
        fontsize=13.5,
        fontweight="bold",
        va="top",
    )
    ax.text(
        0.055,
        0.907,
        "Inti penggabungan: representasi masa lalu H_t dari CIST-GNN digabung secara node-wise (per stasiun)\n"
        "dengan representasi prakiraan cuaca masa depan Z_{t+h|t} dan kalender target C_{t+h}.",
        color=SLATE,
        fontsize=8.8,
        va="top",
        linespacing=1.35,
    )

    y = 0.865
    y = _formula_card(
        ax,
        y,
        0.155,
        "Tahap 4A — Future Weather Encoder (MLP 2 Lapis)",
        [
            r"$Z_{t+h|t} = \mathrm{ReLU}\!\left(W_2 \,\mathrm{Dropout}\!\left(\mathrm{ReLU}(W_1 W_{t+h|t} + b_1)\right) + b_2\right) \in \mathbb{R}^{B \times N \times 16}$",
        ],
        "Mengubah 15 fitur prakiraan cuaca operasional (suhu, RH, curah hujan, angin, awan, trajektori) menjadi\n"
        "vektor laten cuaca Z_{t+h|t} berdimensi 16 untuk masing-masing stasiun.",
        accent=TEAL,
        bg=TEAL_BG,
    )

    y = _formula_card(
        ax,
        y,
        0.150,
        "Tahap 4B (Pembanding) — Concatenation Fusion (Pers. 2.10: A7, B5_Concat)",
        [
            r"$F_{t+h}^{\mathrm{concat}} = \left[\, H_t \;\|\; Z_{t+h|t} \;\|\; C_{t+h} \,\right] \in \mathbb{R}^{B \times N \times (32 + 16 + 6)}$",
        ],
        "Cara standar: menempelkan vektor histori, cuaca masa depan, dan kalender secara statis.\n"
        "Kelemahan: porsi cuaca bersifat tetap, sehingga pada horizon pendek (+1j) rawan terpengaruh noise ramalan cuaca.",
        accent=NAVY,
    )

    y = _formula_card(
        ax,
        y,
        0.285,
        "Tahap 4C (Hero Model) — Calendar-Conditioned Gated Fusion (Pers. 2.11: A8, B5_Gated)",
        [
            r"$\tilde{H}_t = W_h H_t + b_h \in \mathbb{R}^{32}, \qquad \tilde{Z}_{t+h|t} = W_z Z_{t+h|t} + b_z \in \mathbb{R}^{32}$",
            r"$g = \sigma\!\left(W_g \left[\,\tilde{H}_t \;\|\; \tilde{Z}_{t+h|t} \;\|\; C_{t+h}\,\right] + b_g\right) \in (0, 1)^{32}$",
            r"$F_{t+h}^{\mathrm{gated}} = (1 - g) \odot \tilde{H}_t \;+\; g \odot \tilde{Z}_{t+h|t} \in \mathbb{R}^{32}$",
        ],
        "Mekanisme 'keran adaptif' (gate g) yang sadar konteks waktu/kalender C_{t+h}:\n"
        "• Jika g -> 0: model lebih mengandalkan pola historis (cocok untuk horizon pendek +1 jam).\n"
        "• Jika g -> 1: model lebih mengandalkan prakiraan cuaca masa depan (cocok untuk +6/+12/+24 jam atau saat hujan).\n"
        "• Nilai rata-rata g per horizon & per stasiun dapat diplot langsung sebagai bukti interpretabilitas (S4).",
        accent=TEAL,
        bg=TEAL_BG,
    )

    y = _formula_card(
        ax,
        y,
        0.160,
        "Tahap 5 — MLP Prediction Head & Denormalisasi ke Satuan Asli",
        [
            r"$\hat{y}_{\mathrm{norm}} = W_{\mathrm{out}}\,\mathrm{Dropout}\!\left(\mathrm{ReLU}(W_{\mathrm{mid}} F_{t+h} + b_{\mathrm{mid}})\right) + b_{\mathrm{out}} \in \mathbb{R}^{B \times N \times 1}$",
            r"$\hat{y}_{t+h} = \max\!\left(0,\; \hat{y}_{\mathrm{norm}} \cdot \sigma_{\mathrm{PM2.5,train}} + \mu_{\mathrm{PM2.5,train}}\right) \quad [\mu\mathrm{g/m}^3]$",
        ],
        "Prediksi akhir dikembalikan ke satuan asli ug/m3 (dengan batas fisik >= 0 saat inferensi operasional live).",
        accent="#B45309",
        bg=WARN_BG,
    )

    pdf.savefig(fig)
    plt.close(fig)


def _page_5_algorithm_example(pdf: PdfPages, total_pages: int) -> None:
    fig, ax = _new_page(5, total_pages, "5. Algoritma, Uji Statistik & Contoh")

    ax.text(
        0.055,
        0.935,
        "Algoritma Lengkap, Fungsi Loss, Evaluasi & Contoh Nyata",
        color=NAVY,
        fontsize=14.0,
        fontweight="bold",
        va="top",
    )

    # Pseudocode Algorithm Box
    _box(ax, 0.055, 0.565, 0.89, 0.345, facecolor="#0F172A", edgecolor=NAVY, lw=1.2)
    ax.text(0.075, 0.895, "ALGORITMA 1: Forward Pass & Training B5_CIST_Gauss_Gated", color="#5EEAD4", fontsize=9.8, fontweight="bold", va="top")
    algo_lines = (
        "Input : X_hist [B, 3, 12, 10], W_fut [B, 3, 15], C_cal [B, 3, 6], A_gauss [3, 3]\n"
        "Output: Prediksi PM2.5 y_hat [B, 3, 1] + Diagnostik (feature_attn, spatial_attn, gate g)\n"
        "------------------------------------------------------------------------------------------\n"
        " 1. [Pre-process]  Normalisasi X_hist & W_fut dengan scaler Train-only (as-of join <= t).\n"
        " 2. [Feat. Attn]   alpha_f = Softmax(Linear(X_hist))  ;  X' = alpha_f * X_hist\n"
        " 3. [Gauss. GAT]   Untuk setiap langkah waktu tau = 1..12 (4 attention heads):\n"
        "                     logits_ij = LeakyReLU(a_src^T W x'_i + a_dst^T W x'_j) + log(A_gauss[i,j])\n"
        "                     alpha_ij  = Softmax_j(logits_ij)\n"
        "                     s_tau     = Dropout(ReLU(MeanHeads(alpha_ij @ W x'_j) + b))\n"
        " 4. [Temporal GRU] H_t = GRU(s_1 .. s_12)[:, -1, :]                  # [B, 3, 32]\n"
        " 5. [Wx Encoder]   Z_fut = MLP_2layer(W_fut)                         # [B, 3, 16]\n"
        " 6. [Gated Fusion] H_tilde = Linear(H_t) ; Z_tilde = Linear(Z_fut)   # [B, 3, 32]\n"
        "                   g = Sigmoid(Linear([H_tilde || Z_tilde || C_cal])) # [B, 3, 32]\n"
        "                   F = (1 - g) * H_tilde + g * Z_tilde               # [B, 3, 32]\n"
        " 7. [Pred Head]    y_norm = MLP_head(F)                              # [B, 3, 1]\n"
        " 8. [Training]     Loss = MSE(y_norm, y_true_norm) -> Adam(lr=5e-4, wd=1e-5) + EarlyStop\n"
        " 9. [Inference]    y_hat = y_norm * std_train + mean_train           # satuan ug/m3"
    )
    ax.text(
        0.075,
        0.862,
        algo_lines,
        color="#F1F5F9",
        fontsize=7.6,
        family="monospace",
        va="top",
        linespacing=1.42,
    )

    # Loss, Metrics & DM-FDR Box
    y = 0.545
    y = _formula_card(
        ax,
        y,
        0.210,
        "Fungsi Loss, Metrik Evaluasi (Skala Asli) & Uji Statistik Diebold–Mariano (DM + FDR)",
        [
            r"$\mathrm{MAE} = \frac{1}{M}\sum_{m=1}^{M} |y_m - \hat{y}_m|, \qquad \mathrm{RMSE} = \sqrt{\frac{1}{M}\sum_{m=1}^{M} (y_m - \hat{y}_m)^2}, \qquad R^2 = 1 - \frac{\sum (y_m - \hat{y}_m)^2}{\sum (y_m - \bar{y})^2}$",
            r"$d_t = L(e_{1,t}) - L(e_{2,t}), \qquad \mathrm{DM} = \frac{\bar{d}}{\sqrt{\widehat{\mathrm{Var}}_{\mathrm{HAC}}(\bar{d})}} \quad (\mathrm{Newey\mathrm{-}West\;lag}\; h-1,\; \mathrm{BH\mathrm{-}FDR}\; q < 0.05)$",
        ],
        "Jika DM < 0 dan q_FDR < 0.05, maka Model 1 secara statistik signifikan lebih baik daripada Model 2.\n"
        "Setiap model dilatih pada beberapa random seed (3–5 seed) untuk melaporkan rata-rata +/- std.",
        accent=NAVY,
    )

    # Worked Numerical Example Box
    _box(ax, 0.055, 0.060, 0.89, 0.255, facecolor=TEAL_BG, edgecolor=TEAL, lw=1.1)
    ax.text(0.075, 0.300, "Contoh Hitungan Nyata (DTETI UGM: Origin 12:00 WIB -> Target 18:00 WIB, h = +6 jam)", color=TEAL, fontsize=9.6, fontweight="bold", va="top")
    ex_text = (
        "1. Input Historis (12:00 WIB): PM2.5 DTETI = 21,0 ug/m3. Dengan mu_train = 18,0 dan sigma_train = 6,0:\n"
        "   x_norm = (21,0 - 18,0) / 6,0 = +0,50.\n"
        "2. Graf Gaussian (DTETI = node 1): prior jarak ke BMKG Sleman = 0,957 (4,36 km), ke Amaranta = 0,607 (14,72 km).\n"
        "   Melalui Feature Attn -> Gaussian GAT -> GRU, dihasilkan vektor historis H_t (32 angka).\n"
        "3. Prakiraan Cuaca & Kalender (target 18:00 WIB): Open-Meteo (terbit <= 12:00 WIB) meramalkan hujan 3 mm & angin\n"
        "   meningkat pada 15:00-18:00 WIB; kalender target: hour_sin = sin(2*pi*18/24) = -1,0, hour_cos = 0,0.\n"
        "4. Gated Fusion: Karena horizon jauh (+6 jam) & ada sinyal hujan, gerbang terbuka besar (misal mean g = 0,65):\n"
        "   F = 0,35 * H_tilde + 0,65 * Z_tilde  (model memberi bobot 65% pada prakiraan cuaca!).\n"
        "5. Output & Denormalisasi: MLP Head menghasilkan y_norm = -0,30.\n"
        "   y_hat = (-0,30 * 6,0) + 18,0 = 16,2 ug/m3  (PM2.5 diprediksi TURUN dari 21,0 -> 16,2 ug/m3 akibat hujan!)."
    )
    ax.text(0.075, 0.270, ex_text, color=DARK, fontsize=8.0, va="top", linespacing=1.42)

    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    out_path = Path("outputs/Rumus_dan_Algoritma_CIST_GNN_Future_Weather_Fusion.pdf")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_pages = 5
    with PdfPages(out_path) as pdf:
        _page_1_architecture(pdf, total_pages)
        _page_2_preprocessing_graph(pdf, total_pages)
        _page_3_backbone(pdf, total_pages)
        _page_4_fusion(pdf, total_pages)
        _page_5_algorithm_example(pdf, total_pages)
    print(f"[OK] Saved 5-page A4 formula & algorithm PDF to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
