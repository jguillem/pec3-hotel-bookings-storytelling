#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PEC 3 - Visualización de Datos (M2.859 - UOC)
Analítica Visual y Preparación de Datos para Storytelling: Hotel Bookings (Portugal, 2015-2017)

Este script en Python reproduce íntegramente el análisis exploratorio propuesto en
`hotel_bookings.R` (limpieza de outliers, distribuciones de ADR, contrastes no paramétricos,
análisis geográfico, series temporales e ingeniería de características `tipo`) y lo amplía
con un análisis forense de cancelaciones, paradoja `Non Refund`, sensibilidad a duplicados,
fuga de ingresos en `Online TA`, matriz de riesgo (antelación x peticiones especiales) y
estacionalidad asimétrica entre City Hotel (Lisboa) y Resort Hotel (Algarve).

Ejecución:
    python analisis_hotel_bookings.py

Salidas:
    - figuras/*.png : Gráficos exploratorios y explicativos en alta resolución (300 DPI)
    - story_data.json : Datos agregados exactos que alimentan el storytelling web (index.html)
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# ------------------------------------------------------------------------------
# 0. CONFIGURACIÓN DE RUTAS Y ESTILO VISUAL (Schwabish / Knaflic)
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CSV_CANDIDATES = [
    BASE_DIR.parent.parent / "apuntes" / "hotel_bookings.csv",
    BASE_DIR / "hotel_bookings.csv",
    Path("apuntes/hotel_bookings.csv"),
]
CSV_PATH = next((p for p in CSV_CANDIDATES if p.exists()), None)
if CSV_PATH is None:
    raise FileNotFoundError("No se encontró hotel_bookings.csv en apuntes/ ni en la carpeta actual.")

FIG_DIR = BASE_DIR / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)
JSON_OUT = BASE_DIR / "story_data.json"

# Paleta sobria y accesible (daltónicos-safe): grises neutros + rojo coral (alerta/cancelación)
# + azul pizarra (contexto/City) + verde azulado (positivo/Direct/Resort)
C_INK = "#1E293B"
C_MUTED = "#64748B"
C_GRID = "#E2E8F0"
C_LIGHT = "#CBD5E1"
C_CORAL = "#DC2626"      # Alerta / Cancelación / Online TA riesgo
C_AMBER = "#D97706"      # Acento secundario / Non Refund artefacto
C_NAVY = "#1D4ED8"       # City Hotel / contexto principal
C_TEAL = "#0F766E"       # Resort Hotel / Direct / compromiso positivo

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.edgecolor": C_GRID,
    "axes.linewidth": 0.8,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": C_INK,
    "axes.labelsize": 10,
    "axes.labelcolor": C_INK,
    "xtick.color": C_MUTED,
    "ytick.color": C_MUTED,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "grid.color": C_GRID,
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})


def clean_axes(ax, grid_axis="y"):
    """Elimina el ruido visual siguiendo a Schwabish (2021) y Knaflic (2015)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.6)
        ax.set_axisbelow(True)


# ------------------------------------------------------------------------------
# 1. CARGA Y LIMPIEZA (REPLICANDO hotel_bookings.R)
# ------------------------------------------------------------------------------
raw = pd.read_csv(CSV_PATH)
n_raw = len(raw)
n_raw_dups = int(raw.duplicated().sum())

x = raw.copy()
x["children"] = x["children"].fillna(0)
x = x[(x["adults"] < 5) & (x["children"] < 5) & (x["babies"] < 5)]
x = x[(x["adr"] > 0) & (x["adr"] < 1000)]
x["durada"] = x["stays_in_week_nights"] + x["stays_in_weekend_nights"]
x = x[(x["durada"] > 0) & ((x["adults"] + x["children"] + x["babies"]) > 0)]

# Corrección de códigos ISO3 de países (igual que hotel_bookings.R)
x["country"] = x["country"].replace({"CN": "CHN", "TMP": "TLS", "NULL": np.nan})
x["is_local"] = np.where(x["country"] == "PRT", "Portugal (PRT)",
                np.where(x["country"].isna(), "Sin país", "Internacional"))
x["est_rev"] = x["adr"] * x["durada"]
x["dia"] = pd.to_datetime(
    x["arrival_date_year"].astype(str) + "-" +
    x["arrival_date_month"].astype(str) + "-" +
    x["arrival_date_day_of_month"].astype(str)
)

# Ingeniería de características `tipo` (replicando hotel_bookings.R)
wd_sun1 = ((x["dia"].dt.dayofweek + 1) % 7) + 1  # Domingo=1 .. Sábado=7
tipo = np.full(len(x), "unknown", dtype=object)
tipo[(wd_sun1.isin([1, 2, 3, 4, 5])) & ((wd_sun1 - 1 + x["durada"]) <= 5)] = "work"
tipo[(wd_sun1.isin([5, 6, 7])) & ((wd_sun1 - 1 + x["durada"] - 4) <= 4)] = "weekend"
tipo[(wd_sun1.isin([1, 7])) & (x["durada"] == 7)] = "1 week package"
tipo[x["durada"] > 7] = "vacation"
x["tipo"] = tipo

n_clean = len(x)
n_removed = n_raw - n_clean
n_clean_dups = int(x.duplicated().sum())

print(f"[LIMPIEZA] Original: {n_raw:,} filas | Limpio: {n_clean:,} filas (eliminadas: {n_removed:,})")
print(f"[DUPLICADOS] En dataset limpio: {n_clean_dups:,} filas exactas ({n_clean_dups/n_clean*100:.1f}%)")

# ------------------------------------------------------------------------------
# 2. CONTRASTES ESTADÍSTICOS CLAVE
# ------------------------------------------------------------------------------
city_adr = x.loc[x["hotel"] == "City Hotel", "adr"]
resort_adr = x.loc[x["hotel"] == "Resort Hotel", "adr"]
u_adr, p_adr = stats.mannwhitneyu(city_adr, resort_adr, alternative="two-sided")
r_rb_adr = 1 - (2 * u_adr) / (len(city_adr) * len(resort_adr))

# Ajuste de distribuciones para ADR (replicando descdist/fitdist de hotel_bookings.R)
adr_vals = x["adr"].values
shape_g, loc_g, scale_g = stats.gamma.fit(adr_vals, floc=0)
shape_l, loc_l, scale_l = stats.lognorm.fit(adr_vals, floc=0)
shape_w, loc_w, scale_w = stats.weibull_min.fit(adr_vals, floc=0)

# Subconjuntos clave
nd = x[x["deposit_type"] == "No Deposit"].copy()
nr = x[x["deposit_type"] == "Non Refund"].copy()
x_dedup = x.drop_duplicates().copy()
nd_dedup = x_dedup[x_dedup["deposit_type"] == "No Deposit"].copy()

# Chi-cuadrado Online TA vs Direct (No Deposit)
sub_od = nd[nd["market_segment"].isin(["Online TA", "Direct"])]
ct_od = pd.crosstab(sub_od["market_segment"], sub_od["is_canceled"])
chi2_od, p_od, _, _ = stats.chi2_contingency(ct_od)

print(f"[ADR] City med={city_adr.median():.2f}€ vs Resort med={resort_adr.median():.2f}€ | U={u_adr:.0f}, p={p_adr:.2e}, r_rb={r_rb_adr:.3f}")
print(f"[ONLINE TA vs DIRECT] Chi2={chi2_od:.1f}, p={p_od:.2e}")

# ------------------------------------------------------------------------------
# 3. FIGURA 1: EL ESPEJISMO PORTUGUÉS VS EL ARTEFACTO NON REFUND
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Panel A: Evolución de la tasa de cancelación PRT vs Internacional
stages = [
    "1. Todos los datos\n(n = 117.395)",
    "2. Sin 'Non Refund'\n(n = 102.647)",
    "3. Sin 'Non Refund'\nni duplicados (n = 84.438)"
]
prt_rates = [
    x.loc[x["country"] == "PRT", "is_canceled"].mean() * 100,
    nd.loc[nd["country"] == "PRT", "is_canceled"].mean() * 100,
    nd_dedup.loc[nd_dedup["country"] == "PRT", "is_canceled"].mean() * 100,
]
int_rates = [
    x.loc[(x["country"] != "PRT") & (x["country"].notna()), "is_canceled"].mean() * 100,
    nd.loc[(nd["country"] != "PRT") & (nd["country"].notna()), "is_canceled"].mean() * 100,
    nd_dedup.loc[(nd_dedup["country"] != "PRT") & (nd_dedup["country"].notna()), "is_canceled"].mean() * 100,
]

idx = np.arange(len(stages))
w = 0.34
b1 = axes[0].bar(idx - w/2, prt_rates, width=w, color=C_CORAL, label="Portugal (PRT)")
b2 = axes[0].bar(idx + w/2, int_rates, width=w, color=C_MUTED, label="Internacional")

for bar in b1:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontweight="bold", color=C_CORAL, fontsize=9.5)
for bar in b2:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontweight="bold", color=C_INK, fontsize=9.5)

axes[0].set_xticks(idx)
axes[0].set_xticklabels(stages, fontsize=9)
axes[0].set_ylim(0, 72)
axes[0].yaxis.set_major_formatter(mtick.PercentFormatter())
axes[0].set_ylabel("Tasa de cancelación (%)")
axes[0].set_title("La brecha de Portugal se reduce 23,5 pp al aislar 'Non Refund'", loc="left", fontsize=11)
axes[0].legend(frameon=False, loc="upper right")
clean_axes(axes[0])

# Panel B: Anatomía del artefacto Non Refund
dep_order = ["Non Refund", "No Deposit", "Refundable"]
dep_rates = [x.loc[x["deposit_type"] == d, "is_canceled"].mean() * 100 for d in dep_order]
dep_counts = [int((x["deposit_type"] == d).sum()) for d in dep_order]
colors_b = [C_AMBER, C_NAVY, C_LIGHT]

bars = axes[1].barh(dep_order[::-1], dep_rates[::-1], color=colors_b[::-1], height=0.52)
for bar, cnt in zip(bars, dep_counts[::-1]):
    axes[1].text(bar.get_width() + 1.5, bar.get_y() + bar.get_height()/2,
                 f"{bar.get_width():.1f}%  (n={cnt:,})", va="center", ha="left",
                 fontweight="bold", color=C_INK, fontsize=9.5)

axes[1].set_xlim(0, 128)
axes[1].xaxis.set_major_formatter(mtick.PercentFormatter())
axes[1].set_xlabel("Tasa de cancelación (%)")
axes[1].set_title("Paradoja: 99,4% de 'Non Refund' se cancela", loc="left", fontsize=11)
axes[1].annotate("97,2% son PRT\n92,9% filas duplicadas\n(bloques Groups / Offline TA)",
                 xy=(99.4, 2), xytext=(62, 0.15),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.3),
                 fontsize=8.3, color=C_INK,
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF3C7", edgecolor=C_AMBER, lw=0.8))
clean_axes(axes[1], grid_axis="x")

fig.suptitle("Acto 1–2: Desmontando el espejismo geográfico en las cancelaciones", fontsize=13.5, fontweight="bold", color=C_INK, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FIG_DIR / "fig1_espejismo_non_refund.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------------------
# 4. FIGURA 2: FUGA REAL DE INGRESOS POR CANAL (NO DEPOSIT)
# ------------------------------------------------------------------------------
seg_order = ["Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate"]
seg_df = nd[nd["market_segment"].isin(seg_order)].groupby("market_segment").agg(
    n=("is_canceled", "size"),
    cancel_rate=("is_canceled", "mean"),
    adr_mean=("adr", "mean"),
    rev_lost=("est_rev", lambda s: s[nd.loc[s.index, "is_canceled"] == 1].sum()),
    rev_total=("est_rev", "sum"),
).reindex(seg_order)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.1, 1.0]})

# Panel A: Millones de euros perdidos por canal
rev_m = seg_df["rev_lost"] / 1e6
bar_colors = [C_CORAL if s == "Online TA" else (C_TEAL if s == "Direct" else C_LIGHT) for s in seg_order]
y_pos = np.arange(len(seg_order))[::-1]
bars = axes[0].barh(y_pos, rev_m.values, color=bar_colors, height=0.58)
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(seg_order, fontsize=9.5, fontweight="bold")
for bar, s in zip(bars, seg_order):
    val = bar.get_width()
    share = val / (nd.loc[nd["is_canceled"] == 1, "est_rev"].sum() / 1e6) * 100
    lbl = f"{val:.2f} M€ ({share:.1f}%)"
    axes[0].text(val + 0.18, bar.get_y() + bar.get_height()/2, lbl,
                 va="center", fontsize=9, fontweight="bold" if s == "Online TA" else "normal",
                 color=C_CORAL if s == "Online TA" else C_INK)
axes[0].set_xlim(0, 13.5)
axes[0].set_xlabel("Ingresos brutos cancelados (Millones €)")
axes[0].set_title("Online TA concentra el 77,9% de la fuga sin depósito", loc="left", fontsize=11)
clean_axes(axes[0], grid_axis="x")

# Panel B: ADR medio vs Tasa de cancelación (burbujas por volumen)
for s, row in seg_df.iterrows():
    col = C_CORAL if s == "Online TA" else (C_TEAL if s == "Direct" else C_MUTED)
    size = max(row["n"] / 55, 80)
    axes[1].scatter(row["adr_mean"], row["cancel_rate"] * 100, s=size, color=col, alpha=0.82, edgecolors="white", linewidth=1.5)
    dx, dy = (0, 3.2) if s != "Offline TA/TO" else (0, -4.5)
    if s == "Online TA":
        dx, dy = -12, 3.8
    elif s == "Direct":
        dx, dy = -8, -4.8
    axes[1].text(row["adr_mean"] + dx, row["cancel_rate"] * 100 + dy,
                 f"{s}\n({row['adr_mean']:.0f}€, {row['cancel_rate']*100:.1f}%)",
                 fontsize=8.5, ha="center", fontweight="bold" if s in ["Online TA", "Direct"] else "normal",
                 color=col)

axes[1].annotate("", xy=(118.0, 36.2), xytext=(117.7, 16.5),
                 arrowprops=dict(arrowstyle="<->", color=C_INK, lw=1.4, ls="--"))
axes[1].text(121.5, 26.2, "Mismo ADR (~118€)\n2,4× más cancelación", fontsize=8.5, fontweight="bold", color=C_INK)
axes[1].set_xlim(55, 145)
axes[1].set_ylim(5, 48)
axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
axes[1].set_xlabel("Tarifa diaria media — ADR (€)")
axes[1].set_ylabel("Tasa de cancelación (%)")
axes[1].set_title("Misma tarifa, riesgo radicalmente distinto", loc="left", fontsize=11)
clean_axes(axes[1], grid_axis="both")

fig.suptitle("Acto 3: Los 13,10 M€ de ingresos en riesgo sin depósito se concentran en Online TA", fontsize=13.5, fontweight="bold", color=C_INK, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FIG_DIR / "fig2_fuga_online_ta.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------------------
# 5. FIGURA 3: MATRIZ DE RIESGO EN ONLINE TA (ANTELACIÓN x PETICIONES ESPECIALES)
# ------------------------------------------------------------------------------
ota = nd[nd["market_segment"] == "Online TA"].copy()
lead_bins = [-1, 7, 30, 90, 180, 1000]
lead_labels = ["0–7 días", "8–30 días", "31–90 días", "91–180 días", ">180 días"]
ota["lead_bin"] = pd.cut(ota["lead_time"], bins=lead_bins, labels=lead_labels)
ota["req_bin"] = np.where(ota["total_of_special_requests"] >= 2, "2+ peticiones",
                 np.where(ota["total_of_special_requests"] == 1, "1 petición", "0 peticiones"))
req_cols = ["0 peticiones", "1 petición", "2+ peticiones"]

piv_rate = ota.pivot_table(index="lead_bin", columns="req_bin", values="is_canceled", aggfunc="mean", observed=False)[req_cols] * 100
piv_n = ota.pivot_table(index="lead_bin", columns="req_bin", values="is_canceled", aggfunc="size", observed=False)[req_cols]
piv_rev = ota[ota["is_canceled"] == 1].pivot_table(index="lead_bin", columns="req_bin", values="est_rev", aggfunc="sum", observed=False)[req_cols] / 1e6

fig, ax = plt.subplots(figsize=(8.8, 4.8))
im = ax.imshow(piv_rate.values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=80)

ax.set_xticks(np.arange(len(req_cols)))
ax.set_xticklabels(req_cols, fontsize=10, fontweight="bold", color=C_INK)
ax.set_yticks(np.arange(len(lead_labels)))
ax.set_yticklabels(lead_labels, fontsize=10, fontweight="bold", color=C_INK)
ax.set_xlabel("Compromiso del huésped (número de peticiones especiales al reservar)", labelpad=10)
ax.set_ylabel("Antelación de la reserva (lead time)")

for i in range(len(lead_labels)):
    for j in range(len(req_cols)):
        val = piv_rate.values[i, j]
        n_cell = int(piv_n.values[i, j])
        rev_cell = piv_rev.values[i, j]
        txt_col = "white" if val > 52 else C_INK
        ax.text(j, i, f"{val:.1f}%\n(n={n_cell:,} | {rev_cell:.2f} M€)",
                ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")

cbar = fig.colorbar(im, ax=ax, pad=0.02, format="%.0f%%")
cbar.set_label("Tasa de cancelación (%)", color=C_INK)
ax.set_title("Acto 4A: En Online TA, antelación sin peticiones dispara el riesgo hasta el 74,9%", loc="left", fontsize=12, pad=12)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig3_heatmap_riesgo_ota.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------------------
# 6. FIGURA 4: ESTACIONALIDAD ASIMÉTRICA LISBOA VS ALGARVE (NO DEPOSIT)
# ------------------------------------------------------------------------------
months_en = ["January", "February", "March", "April", "May", "June",
             "July", "August", "September", "October", "November", "December"]
months_es = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
nd["month_cat"] = pd.Categorical(nd["arrival_date_month"], categories=months_en, ordered=True)

monthly = nd.groupby(["hotel", "month_cat"], observed=False).agg(
    n=("is_canceled", "size"),
    cancel_rate=("is_canceled", "mean"),
    adr_mean=("adr", "mean"),
    rev_lost=("est_rev", lambda s: s[nd.loc[s.index, "is_canceled"] == 1].sum()),
).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharex=True)
city_m = monthly[monthly["hotel"] == "City Hotel"]
res_m = monthly[monthly["hotel"] == "Resort Hotel"]
m_idx = np.arange(12)

# Panel A: Ingresos cancelados por mes
axes[0].plot(m_idx, city_m["rev_lost"] / 1e6, marker="o", lw=2.4, color=C_NAVY, label="City Hotel (Lisboa)")
axes[0].plot(m_idx, res_m["rev_lost"] / 1e6, marker="s", lw=2.4, color=C_TEAL, label="Resort Hotel (Algarve)")
axes[0].axvspan(5.6, 7.4, color="#FEF3C7", alpha=0.65, zorder=0)
axes[0].text(6.5, 1.78, "Jul–Ago Algarve:\n3,02 M€ (56% del año)", ha="center", fontsize=8.5, fontweight="bold", color=C_TEAL)
axes[0].set_xticks(m_idx)
axes[0].set_xticklabels(months_es)
axes[0].set_ylim(0, 2.05)
axes[0].set_ylabel("Ingresos cancelados (Millones €)")
axes[0].set_title("Fuga mensual de ingresos (No Deposit)", loc="left", fontsize=11)
axes[0].legend(frameon=False, loc="upper left")
clean_axes(axes[0])

# Panel B: ADR medio mensual
axes[1].plot(m_idx, city_m["adr_mean"], marker="o", lw=2.4, color=C_NAVY, label="City Hotel (Lisboa)")
axes[1].plot(m_idx, res_m["adr_mean"], marker="s", lw=2.4, color=C_TEAL, label="Resort Hotel (Algarve)")
axes[1].axvspan(5.6, 7.4, color="#FEF3C7", alpha=0.65, zorder=0)
axes[1].text(7.0, 193, "Pico 189€/noche", ha="center", fontsize=8.5, fontweight="bold", color=C_TEAL)
axes[1].set_xticks(m_idx)
axes[1].set_xticklabels(months_es)
axes[1].set_ylim(30, 215)
axes[1].set_ylabel("Tarifa diaria media — ADR (€)")
axes[1].set_title("Estacionalidad extrema del precio en el Algarve", loc="left", fontsize=11)
clean_axes(axes[1])

fig.suptitle("Acto 4B: Lisboa sufre una fuga constante; el Algarve se juega el año en julio y agosto", fontsize=13.5, fontweight="bold", color=C_INK, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FIG_DIR / "fig4_estacionalidad_asimetrica.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------------------
# 7. FIGURA 5: EXPLORACIÓN BASE REPLICANDO hotel_bookings.R (ADR + TIPO DE ESTANCIA)
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

# Panel A: Histograma de ADR con densidades Gamma y Lognormal (replicando fitdistrplus)
xs = np.linspace(1, 350, 400)
axes[0].hist(x["adr"], bins=55, range=(0, 350), density=True, color="#CBD5E1", edgecolor="white", alpha=0.9, label="Observado")
axes[0].plot(xs, stats.gamma.pdf(xs, shape_g, loc=loc_g, scale=scale_g), color=C_NAVY, lw=2, label="Gamma")
axes[0].plot(xs, stats.lognorm.pdf(xs, shape_l, loc=loc_l, scale=scale_l), color=C_CORAL, lw=2, ls="--", label="Lognormal")
axes[0].set_xlabel("Tarifa diaria media — ADR (€)")
axes[0].set_ylabel("Densidad")
axes[0].set_title("Distribución de ADR y ajuste paramétrico (hotel_bookings.R)", loc="left", fontsize=10.5)
axes[0].legend(frameon=False)
clean_axes(axes[0])

# Panel B: Tipo de estancia (feature engineering de hotel_bookings.R)
tipo_df = x.groupby("tipo").agg(n=("is_canceled", "size"), cancel_rate=("is_canceled", "mean")).sort_values("n", ascending=True)
bars = axes[1].barh(tipo_df.index, tipo_df["n"], color=[C_CORAL if t == "weekend" else C_NAVY for t in tipo_df.index], alpha=0.85, height=0.55)
for bar, (_, r) in zip(bars, tipo_df.iterrows()):
    axes[1].text(bar.get_width() + 700, bar.get_y() + bar.get_height()/2,
                 f"{int(r['n']):,}  (cancel: {r['cancel_rate']*100:.1f}%)", va="center", fontsize=8.8, color=C_INK)
axes[1].set_xlim(0, 56000)
axes[1].set_xlabel("Número de reservas")
axes[1].set_title("Clasificación por tipo de estancia (feature engineering)", loc="left", fontsize=10.5)
clean_axes(axes[1], grid_axis="x")

fig.suptitle("Analítica visual exploratoria: réplica de hotel_bookings.R en Python", fontsize=13, fontweight="bold", color=C_INK, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FIG_DIR / "fig0_exploracion_base_r.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------------------
# 8. EXPORTACIÓN DE JSON EXACTO PARA EL STORYTELLING WEB INTERACTIVO
# ------------------------------------------------------------------------------
# Top 10 países (volumen y cancelación, all vs No Deposit)
top10_codes = x["country"].value_counts().head(10).index.tolist()
country_names = {
    "PRT": "Portugal", "GBR": "Reino Unido", "FRA": "Francia", "ESP": "España",
    "DEU": "Alemania", "ITA": "Italia", "IRL": "Irlanda", "BEL": "Bélgica",
    "BRA": "Brasil", "NLD": "Países Bajos"
}
top_countries = []
for code in top10_codes:
    sub_all = x[x["country"] == code]
    sub_nd = nd[nd["country"] == code]
    top_countries.append({
        "code": code,
        "name": country_names.get(code, code),
        "n_all": int(len(sub_all)),
        "cancel_all": round(float(sub_all["is_canceled"].mean() * 100), 1),
        "n_nd": int(len(sub_nd)),
        "cancel_nd": round(float(sub_nd["is_canceled"].mean() * 100), 1),
        "non_refund_pct": round(float((sub_all["deposit_type"] == "Non Refund").mean() * 100), 1),
    })

# Datos por hotel y segmento para filtros interactivos
hotel_segments = {}
for h_key, h_df in [("Todos", nd), ("City Hotel", nd[nd["hotel"] == "City Hotel"]), ("Resort Hotel", nd[nd["hotel"] == "Resort Hotel"])]:
    rows = []
    for s in seg_order:
        sdf = h_df[h_df["market_segment"] == s]
        rows.append({
            "segment": s,
            "n": int(len(sdf)),
            "cancel_rate": round(float(sdf["is_canceled"].mean() * 100), 1),
            "adr": round(float(sdf["adr"].mean()), 2),
            "rev_lost": round(float(sdf.loc[sdf["is_canceled"] == 1, "est_rev"].sum()), 0),
            "rev_total": round(float(sdf["est_rev"].sum()), 0),
        })
    hotel_segments[h_key] = rows

# Datos del heatmap Online TA filtrable por hotel
ota_heatmaps = {}
for h_key, h_df in [("Todos", ota), ("City Hotel", ota[ota["hotel"] == "City Hotel"]), ("Resort Hotel", ota[ota["hotel"] == "Resort Hotel"])]:
    pr = h_df.pivot_table(index="lead_bin", columns="req_bin", values="is_canceled", aggfunc="mean", observed=False)[req_cols] * 100
    pn = h_df.pivot_table(index="lead_bin", columns="req_bin", values="is_canceled", aggfunc="size", observed=False)[req_cols]
    pl = h_df[h_df["is_canceled"] == 1].pivot_table(index="lead_bin", columns="req_bin", values="est_rev", aggfunc="sum", observed=False)[req_cols]
    ota_heatmaps[h_key] = {
        "lead_labels": lead_labels,
        "req_labels": req_cols,
        "rates": [[round(float(v), 1) for v in row] for row in pr.values],
        "counts": [[int(v) for v in row] for row in pn.values],
        "rev_lost": [[round(float(v), 0) for v in row] for row in pl.values],
    }

# Datos para el simulador interactivo de Revenue Protection (Online TA sin peticiones por umbral de lead_time)
sim_thresholds = [30, 60, 90, 120, 180]
sim_data = {}
for h_key, h_df in [("Todos", ota), ("City Hotel", ota[ota["hotel"] == "City Hotel"]), ("Resort Hotel", ota[ota["hotel"] == "Resort Hotel"])]:
    sim_data[h_key] = {}
    for th in sim_thresholds:
        target = h_df[(h_df["lead_time"] >= th) & (h_df["total_of_special_requests"] == 0)]
        canc = target[target["is_canceled"] == 1]
        sim_data[h_key][str(th)] = {
            "bookings_target": int(len(target)),
            "bookings_canceled": int(len(canc)),
            "cancel_rate": round(float(target["is_canceled"].mean() * 100), 1) if len(target) else 0.0,
            "nights_lost": int(canc["durada"].sum()),
            "rev_lost": round(float(canc["est_rev"].sum()), 0),
        }

payload = {
    "kpis": {
        "n_raw": n_raw,
        "n_clean": n_clean,
        "n_removed": n_removed,
        "n_clean_dups": n_clean_dups,
        "overall_cancel_rate": round(float(x["is_canceled"].mean() * 100), 1),
        "total_rev_potential_m": round(float(x["est_rev"].sum() / 1e6), 2),
        "total_rev_canceled_m": round(float(x.loc[x["is_canceled"] == 1, "est_rev"].sum() / 1e6), 2),
        "nr_count": int(len(nr)),
        "nr_cancel_rate": round(float(nr["is_canceled"].mean() * 100), 1),
        "nr_prt_pct": round(float((nr["country"] == "PRT").mean() * 100), 1),
        "nr_dup_pct": round(float(nr.duplicated().mean() * 100), 1),
        "nd_count": int(len(nd)),
        "nd_rev_lost_m": round(float(nd.loc[nd["is_canceled"] == 1, "est_rev"].sum() / 1e6), 2),
        "ota_nd_rev_lost_m": round(float(ota.loc[ota["is_canceled"] == 1, "est_rev"].sum() / 1e6), 2),
        "ota_nd_share_pct": round(float(ota.loc[ota["is_canceled"] == 1, "est_rev"].sum() / nd.loc[nd["is_canceled"] == 1, "est_rev"].sum() * 100), 1),
        "ota_cancel_rate": round(float(ota["is_canceled"].mean() * 100), 1),
        "direct_cancel_rate": round(float(nd.loc[nd["market_segment"] == "Direct", "is_canceled"].mean() * 100), 1),
        "ota_adr": round(float(ota["adr"].mean()), 2),
        "direct_adr": round(float(nd.loc[nd["market_segment"] == "Direct", "adr"].mean()), 2),
    },
    "mirage_stages": {
        "labels": ["Dataset limpio completo", "Sin 'Non Refund'", "Sin 'Non Refund' ni duplicados"],
        "prt": [round(v, 1) for v in prt_rates],
        "intl": [round(v, 1) for v in int_rates],
    },
    "top_countries": top_countries,
    "hotel_segments": hotel_segments,
    "ota_heatmaps": ota_heatmaps,
    "monthly": {
        "months": months_es,
        "city_rev_lost": [round(float(v / 1e6), 3) for v in city_m["rev_lost"]],
        "resort_rev_lost": [round(float(v / 1e6), 3) for v in res_m["rev_lost"]],
        "city_adr": [round(float(v), 1) for v in city_m["adr_mean"]],
        "resort_adr": [round(float(v), 1) for v in res_m["adr_mean"]],
        "city_cancel": [round(float(v * 100), 1) for v in city_m["cancel_rate"]],
        "resort_cancel": [round(float(v * 100), 1) for v in res_m["cancel_rate"]],
    },
    "simulator": sim_data,
}

with open(JSON_OUT, "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)

print(f"[OK] Figuras guardadas en: {FIG_DIR}")
print(f"[OK] Datos JSON guardados en: {JSON_OUT}")
