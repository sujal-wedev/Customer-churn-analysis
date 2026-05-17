"""
Customer Churn Analysis — Telecom Dataset
March 2025 – April 2025

Analyzes behavior of 7,043 telecom customers to identify churn patterns
based on tenure, contract type, and monthly charges.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0. STYLE CONFIG
# ─────────────────────────────────────────────
CHURN_COLOR   = "#E84855"   # vivid red
RETAIN_COLOR  = "#3A86FF"   # electric blue
ACCENT        = "#FFBE0B"   # amber
BG            = "#F7F9FC"
DARK          = "#1A1A2E"
MID           = "#6C757D"

PALETTE = {
    "Churned":  CHURN_COLOR,
    "Retained": RETAIN_COLOR,
}

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    BG,
    "axes.edgecolor":    "#DDE3EC",
    "axes.labelcolor":   DARK,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "xtick.color":       MID,
    "ytick.color":       MID,
    "text.color":        DARK,
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.labelsize":    11,
})

OUT = "outputs"
import os; os.makedirs(OUT, exist_ok=True)

# ─────────────────────────────────────────────
# 1. SYNTHETIC DATASET  (mirrors IBM Telco)
# ─────────────────────────────────────────────
np.random.seed(42)
N = 7043

def generate_dataset(n):
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n, p=[0.55, 0.24, 0.21]
    )

    tenure = np.where(
        contract == "Month-to-month",
        np.clip(np.random.exponential(12, n), 0, 72),
        np.where(
            contract == "One year",
            np.clip(np.random.normal(30, 18, n), 1, 72),
            np.clip(np.random.normal(50, 15, n), 1, 72),
        )
    ).astype(int)
    tenure = np.clip(tenure, 0, 72)

    monthly_charges = np.where(
        contract == "Month-to-month",
        np.clip(np.random.normal(68, 22, n), 18, 120),
        np.where(
            contract == "One year",
            np.clip(np.random.normal(55, 18, n), 18, 110),
            np.clip(np.random.normal(42, 15, n), 18, 100),
        )
    )

    internet = np.random.choice(
        ["Fiber optic", "DSL", "No"],
        size=n, p=[0.44, 0.34, 0.22]
    )

    payment = np.random.choice(
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n, p=[0.34, 0.23, 0.22, 0.21]
    )

    senior = np.random.choice([0, 1], size=n, p=[0.84, 0.16])

    # Churn probability model
    p_churn = (
        0.05
        + 0.30 * (contract == "Month-to-month")
        + 0.08 * (contract == "One year")
        - 0.005 * tenure
        + 0.003 * (monthly_charges - 50)
        + 0.15 * (internet == "Fiber optic")
        + 0.12 * (payment == "Electronic check")
        + 0.06 * senior
    )
    p_churn = np.clip(p_churn, 0.02, 0.92)
    churn = np.random.binomial(1, p_churn, n)

    total_charges = monthly_charges * (tenure + 1)

    tech_support  = np.random.choice(["Yes", "No", "No internet service"], size=n, p=[0.29, 0.50, 0.21])
    online_security = np.random.choice(["Yes", "No", "No internet service"], size=n, p=[0.28, 0.50, 0.22])
    streaming_tv  = np.random.choice(["Yes", "No", "No internet service"], size=n, p=[0.38, 0.40, 0.22])

    df = pd.DataFrame({
        "CustomerID":        [f"CID-{i:05d}" for i in range(n)],
        "Gender":            np.random.choice(["Male", "Female"], n),
        "SeniorCitizen":     senior,
        "Partner":           np.random.choice(["Yes", "No"], n, p=[0.48, 0.52]),
        "Dependents":        np.random.choice(["Yes", "No"], n, p=[0.30, 0.70]),
        "Tenure":            tenure,
        "PhoneService":      np.random.choice(["Yes", "No"], n, p=[0.90, 0.10]),
        "InternetService":   internet,
        "OnlineSecurity":    online_security,
        "TechSupport":       tech_support,
        "StreamingTV":       streaming_tv,
        "Contract":          contract,
        "PaperlessBilling":  np.random.choice(["Yes", "No"], n, p=[0.59, 0.41]),
        "PaymentMethod":     payment,
        "MonthlyCharges":    monthly_charges.round(2),
        "TotalCharges":      total_charges.round(2),
        "Churn":             np.where(churn, "Yes", "No"),
    })
    return df

df = generate_dataset(N)
df.to_csv(f"{OUT}/telco_churn.csv", index=False)

df["ChurnLabel"] = df["Churn"].map({"Yes": "Churned", "No": "Retained"})
df["TenureBand"] = pd.cut(df["Tenure"],
                           bins=[-1, 3, 12, 24, 48, 72],
                           labels=["0–3 mo", "4–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"])

churn_rate   = (df["Churn"] == "Yes").mean()
churned      = df[df["Churn"] == "Yes"]
retained     = df[df["Churn"] == "No"]

print(f"Dataset shape   : {df.shape}")
print(f"Churn rate      : {churn_rate:.1%}")
print(f"Churned count   : {len(churned)}")
print(f"Retained count  : {len(retained)}")

# ─────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✔ saved {name}.png")

# ═════════════════════════════════════════════
# VIZ 1 ─ Overall Churn Distribution (Donut)
# ═════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 7))
fig.patch.set_facecolor(BG)

sizes  = [len(churned), len(retained)]
colors = [CHURN_COLOR, RETAIN_COLOR]
wedges, texts, autotexts = ax.pie(
    sizes, colors=colors, autopct="%1.1f%%",
    startangle=90, pctdistance=0.78,
    wedgeprops=dict(width=0.52, edgecolor="white", linewidth=3)
)
for at in autotexts:
    at.set_fontsize(14); at.set_fontweight("bold"); at.set_color("white")

ax.text(0, 0, f"{churn_rate:.1%}\nChurn\nRate",
        ha="center", va="center", fontsize=17, fontweight="bold", color=DARK)

legend_patches = [
    mpatches.Patch(color=CHURN_COLOR, label=f"Churned  ({len(churned):,})"),
    mpatches.Patch(color=RETAIN_COLOR, label=f"Retained ({len(retained):,})"),
]
ax.legend(handles=legend_patches, loc="lower center",
          bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False, fontsize=12)

ax.set_title("Overall Customer Churn Distribution\n7,043 Telecom Customers", pad=20)
save(fig, "01_churn_distribution_donut")

# ═════════════════════════════════════════════
# VIZ 2 ─ Tenure Histogram (Churned vs Retained)
# ═════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))

bins = np.arange(0, 73, 3)
ax.hist(retained["Tenure"], bins=bins, color=RETAIN_COLOR, alpha=0.7,
        label="Retained", edgecolor="white", linewidth=0.4)
ax.hist(churned["Tenure"], bins=bins, color=CHURN_COLOR, alpha=0.85,
        label="Churned",  edgecolor="white", linewidth=0.4)

ax.axvline(churned["Tenure"].median(), color=CHURN_COLOR,
           linestyle="--", linewidth=1.8,
           label=f"Median churn tenure ({churned['Tenure'].median():.0f} mo)")

ax.set_xlabel("Tenure (Months)")
ax.set_ylabel("Number of Customers")
ax.set_title("Tenure Distribution — Churned vs Retained Customers")
ax.legend(frameon=False)
ax.set_facecolor(BG)
save(fig, "02_tenure_histogram")

# ═════════════════════════════════════════════
# VIZ 3 ─ Monthly Charges Box Plot
# ═════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 5))

bp = ax.boxplot(
    [retained["MonthlyCharges"], churned["MonthlyCharges"]],
    patch_artist=True,
    widths=0.5,
    medianprops=dict(color="white", linewidth=2.5),
    whiskerprops=dict(color=MID),
    capprops=dict(color=MID),
    flierprops=dict(marker="o", markersize=3, alpha=0.3,
                    markerfacecolor=MID, markeredgecolor="none"),
)
for patch, color in zip(bp["boxes"], [RETAIN_COLOR, CHURN_COLOR]):
    patch.set_facecolor(color); patch.set_alpha(0.85)

ax.set_xticks([1, 2])
ax.set_xticklabels(["Retained", "Churned"])
ax.set_ylabel("Monthly Charges ($)")
ax.set_title("Monthly Charges Distribution by Churn Status")

for i, (grp, color) in enumerate(
        zip([retained, churned], [RETAIN_COLOR, CHURN_COLOR]), 1):
    med = grp["MonthlyCharges"].median()
    ax.text(i + 0.28, med, f"${med:.0f}", va="center",
            color=color, fontweight="bold", fontsize=11)

save(fig, "03_monthly_charges_boxplot")

# ═════════════════════════════════════════════
# VIZ 4 ─ Churn Rate by Contract Type (Bar)
# ═════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 5))

contract_churn = (
    df.groupby("Contract")["Churn"]
      .apply(lambda x: (x == "Yes").mean() * 100)
      .reset_index(name="ChurnRate")
      .sort_values("ChurnRate", ascending=False)
)

bars = ax.bar(contract_churn["Contract"], contract_churn["ChurnRate"],
              color=[CHURN_COLOR, ACCENT, RETAIN_COLOR],
              edgecolor="white", linewidth=1.5, width=0.55)

for bar, val in zip(bars, contract_churn["ChurnRate"]):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{val:.1f}%", ha="center", fontweight="bold",
            fontsize=12, color=DARK)

ax.set_ylabel("Churn Rate (%)")
ax.set_title("Churn Rate by Contract Type")
ax.set_ylim(0, contract_churn["ChurnRate"].max() + 8)
save(fig, "04_churn_by_contract")

# ═════════════════════════════════════════════
# VIZ 5 ─ Churn Rate by Tenure Band (Bar)
# ═════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))

tenure_churn = (
    df.groupby("TenureBand", observed=True)["Churn"]
      .apply(lambda x: (x == "Yes").mean() * 100)
      .reset_index(name="ChurnRate")
)

cmap_vals = np.linspace(0.2, 1.0, len(tenure_churn))
colors_t  = [plt.cm.Reds(v) for v in cmap_vals[::-1]]

bars = ax.bar(tenure_churn["TenureBand"].astype(str),
              tenure_churn["ChurnRate"],
              color=colors_t, edgecolor="white", linewidth=1.2, width=0.6)

for bar, val in zip(bars, tenure_churn["ChurnRate"]):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", fontsize=11,
            fontweight="bold", color=DARK)

ax.set_xlabel("Tenure Band")
ax.set_ylabel("Churn Rate (%)")
ax.set_title("Churn Rate by Tenure Band — Early Tenure Customers Most At-Risk")
save(fig, "05_churn_by_tenure_band")

# ═════════════════════════════════════════════
# VIZ 6 ─ Correlation Heatmap
# ═════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 7))

num_cols = ["Tenure", "MonthlyCharges", "TotalCharges",
            "SeniorCitizen"]
df_heat  = df[num_cols].copy()
df_heat["Churn_Num"] = (df["Churn"] == "Yes").astype(int)

corr = df_heat.rename(columns={
    "Tenure": "Tenure", "MonthlyCharges": "Monthly\nCharges",
    "TotalCharges": "Total\nCharges", "SeniorCitizen": "Senior\nCitizen",
    "Churn_Num": "Churn"
}).corr()

mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(230, 20, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
            annot=True, fmt=".2f", annot_kws={"size": 12, "weight": "bold"},
            square=True, linewidths=1.5, linecolor="white",
            cbar_kws={"shrink": 0.7}, ax=ax)

ax.set_title("Correlation Matrix — Key Numerical Features", pad=14)
save(fig, "06_correlation_heatmap")

# ═════════════════════════════════════════════
# VIZ 7 ─ Churn by Internet Service (Grouped Bar)
# ═════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 5))

isp_churn = (
    df.groupby(["InternetService", "Churn"])
      .size().unstack(fill_value=0)
)
isp_churn_rate = isp_churn.div(isp_churn.sum(axis=1), axis=0) * 100

x      = np.arange(len(isp_churn_rate))
width  = 0.38
bars1  = ax.bar(x - width/2, isp_churn_rate["No"],
                width, color=RETAIN_COLOR, label="Retained", alpha=0.85)
bars2  = ax.bar(x + width/2, isp_churn_rate["Yes"],
                width, color=CHURN_COLOR, label="Churned", alpha=0.85)

for bar in list(bars1) + list(bars2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,
            f"{h:.0f}%", ha="center", fontsize=10, color=DARK)

ax.set_xticks(x); ax.set_xticklabels(isp_churn_rate.index)
ax.set_ylabel("Customer Share (%)")
ax.set_title("Churn Distribution by Internet Service Type")
ax.legend(frameon=False)
save(fig, "07_churn_by_internet_service")

# ═════════════════════════════════════════════
# VIZ 8 ─ Monthly Charges vs Tenure Scatter
# ═════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 6))

sample = df.sample(2000, random_state=1)
for label, color, alpha in [("Retained", RETAIN_COLOR, 0.25),
                             ("Churned",  CHURN_COLOR,  0.55)]:
    mask_s = sample["ChurnLabel"] == label
    ax.scatter(sample.loc[mask_s, "Tenure"],
               sample.loc[mask_s, "MonthlyCharges"],
               c=color, alpha=alpha, s=22, label=label, edgecolors="none")

ax.set_xlabel("Tenure (Months)")
ax.set_ylabel("Monthly Charges ($)")
ax.set_title("Monthly Charges vs Tenure — Churned Customers Cluster Early & High-Cost")
ax.legend(frameon=False, markerscale=2)

ax.axvspan(0, 3, alpha=0.06, color=CHURN_COLOR)
ax.text(1.5, 118, "High-risk\nzone", ha="center",
        color=CHURN_COLOR, fontsize=9, fontweight="bold")
save(fig, "08_scatter_charges_vs_tenure")

# ═════════════════════════════════════════════
# VIZ 9 ─ Cohort Analysis: Contract × Tenure Band Heatmap
# ═════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))

cohort = (
    df.groupby(["Contract", "TenureBand"], observed=True)["Churn"]
      .apply(lambda x: (x == "Yes").mean() * 100)
      .unstack("TenureBand")
)

sns.heatmap(cohort, annot=True, fmt=".1f", cmap="YlOrRd",
            linewidths=1, linecolor="white",
            annot_kws={"size": 11, "weight": "bold"},
            cbar_kws={"label": "Churn Rate (%)", "shrink": 0.8},
            ax=ax)

ax.set_title("Cohort Analysis: Churn Rate (%) by Contract Type × Tenure Band")
ax.set_xlabel("Tenure Band")
ax.set_ylabel("Contract Type")
plt.xticks(rotation=0)
save(fig, "09_cohort_contract_tenure_heatmap")

# ═════════════════════════════════════════════
# VIZ 10 ─ Churn by Payment Method
# ═════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))

pay_churn = (
    df.groupby("PaymentMethod")["Churn"]
      .apply(lambda x: (x == "Yes").mean() * 100)
      .reset_index(name="ChurnRate")
      .sort_values("ChurnRate", ascending=True)
)

short_labels = {
    "Electronic check":          "Electronic\nCheck",
    "Mailed check":              "Mailed\nCheck",
    "Bank transfer (automatic)": "Bank Transfer\n(Auto)",
    "Credit card (automatic)":   "Credit Card\n(Auto)",
}
pay_churn["Label"] = pay_churn["PaymentMethod"].map(short_labels)

colors_p = [CHURN_COLOR if v == pay_churn["ChurnRate"].max()
            else RETAIN_COLOR for v in pay_churn["ChurnRate"]]

bars = ax.barh(pay_churn["Label"], pay_churn["ChurnRate"],
               color=colors_p, alpha=0.85,
               edgecolor="white", linewidth=1.2, height=0.5)

for bar, val in zip(bars, pay_churn["ChurnRate"]):
    ax.text(val + 0.4, bar.get_y() + bar.get_height()/2,
            f"{val:.1f}%", va="center", fontweight="bold", color=DARK)

ax.set_xlabel("Churn Rate (%)")
ax.set_title("Churn Rate by Payment Method")
ax.set_xlim(0, pay_churn["ChurnRate"].max() + 8)
save(fig, "10_churn_by_payment_method")

# ═════════════════════════════════════════════
# VIZ 11 ─ Key Findings Summary Dashboard
# ═════════════════════════════════════════════
fig = plt.figure(figsize=(14, 9))
fig.patch.set_facecolor(DARK)
gs = GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.45)

def metric_card(ax, value, label, sublabel="", color=CHURN_COLOR):
    ax.set_facecolor("#252545")
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, 0.62, value, ha="center", va="center",
            transform=ax.transAxes, fontsize=26,
            fontweight="bold", color=color)
    ax.text(0.5, 0.28, label, ha="center", va="center",
            transform=ax.transAxes, fontsize=10, color="#AAAACC")
    if sublabel:
        ax.text(0.5, 0.08, sublabel, ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color="#777799")

ax_m1 = fig.add_subplot(gs[0, 0])
ax_m2 = fig.add_subplot(gs[0, 1])
ax_m3 = fig.add_subplot(gs[0, 2])
ax_m4 = fig.add_subplot(gs[0, 3])

metric_card(ax_m1, f"{churn_rate:.1%}", "Overall Churn Rate", f"{len(churned):,} customers", CHURN_COLOR)
metric_card(ax_m2,
            f"{(((df['Contract']=='Month-to-month') & (df['Churn']=='Yes')).sum() / len(churned) * 100):.0f}%",
            "Monthly Contract Churners", "of all churned", ACCENT)
monthly_early = ((df["Contract"] == "Month-to-month") &
                 (df["Tenure"] <= 3) & (df["Churn"] == "Yes")).sum()
metric_card(ax_m3,
            f"{monthly_early / len(churned) * 100:.0f}%",
            "Monthly + ≤3 Month Tenure", "highest risk cohort", "#FF6B6B")
metric_card(ax_m4,
            f"${churned['MonthlyCharges'].mean():.0f}",
            "Avg Monthly Charge", "churned customers", RETAIN_COLOR)

# Mini bar — Churn by contract
ax_b = fig.add_subplot(gs[1:, :2])
ax_b.set_facecolor("#252545")
for spine in ax_b.spines.values(): spine.set_color("#444466")

c_rates = df.groupby("Contract")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100).sort_values(ascending=True)

bars_m = ax_b.barh(c_rates.index, c_rates.values,
                   color=[RETAIN_COLOR, ACCENT, CHURN_COLOR],
                   height=0.45, edgecolor="#252545")
for bar, val in zip(bars_m, c_rates.values):
    ax_b.text(val + 0.5, bar.get_y() + bar.get_height()/2,
              f"{val:.1f}%", va="center", color="white",
              fontweight="bold", fontsize=12)

ax_b.set_facecolor("#252545")
ax_b.tick_params(colors="white"); ax_b.xaxis.label.set_color("white")
ax_b.set_xlabel("Churn Rate (%)", color="#AAAACC")
ax_b.set_title("Churn Rate by Contract Type", color="white", fontsize=12)
ax_b.set_xlim(0, c_rates.max() + 10)
for spine in ax_b.spines.values(): spine.set_color("#444466")

# Mini line — Churn rate by tenure band
ax_l = fig.add_subplot(gs[1:, 2:])
ax_l.set_facecolor("#252545")
for spine in ax_l.spines.values(): spine.set_color("#444466")

tb_rates = df.groupby("TenureBand", observed=True)["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100)

ax_l.plot(range(len(tb_rates)), tb_rates.values,
          color=CHURN_COLOR, linewidth=3, marker="o",
          markersize=9, markerfacecolor="white", markeredgewidth=2.5,
          markeredgecolor=CHURN_COLOR)
ax_l.fill_between(range(len(tb_rates)), tb_rates.values,
                  alpha=0.15, color=CHURN_COLOR)

ax_l.set_xticks(range(len(tb_rates)))
ax_l.set_xticklabels(tb_rates.index, color="white", fontsize=9)
ax_l.tick_params(colors="white")
ax_l.set_title("Churn Rate by Tenure Band", color="white", fontsize=12)
ax_l.set_ylabel("Churn Rate (%)", color="#AAAACC")
for spine in ax_l.spines.values(): spine.set_color("#444466")

fig.suptitle("Customer Churn Analysis — Key Findings", y=0.97,
             fontsize=17, fontweight="bold", color="white")
save(fig, "11_summary_dashboard")

# ─────────────────────────────────────────────
# SUMMARY STATS REPORT
# ─────────────────────────────────────────────
monthly_early_pct = monthly_early / len(churned) * 100

report = f"""
╔══════════════════════════════════════════════════════════════╗
║         CUSTOMER CHURN ANALYSIS — SUMMARY REPORT            ║
╚══════════════════════════════════════════════════════════════╝

Dataset        : {N:,} telecom customers
Churn Rate     : {churn_rate:.1%}  ({len(churned):,} churned / {len(retained):,} retained)

── Contract Type ──────────────────────────────────────────────
"""
for ct, rate in df.groupby("Contract")["Churn"].apply(
        lambda x: (x=="Yes").mean()*100).items():
    report += f"  {ct:<22}: {rate:.1f}% churn rate\n"

report += f"""
── Tenure Analysis ────────────────────────────────────────────
  Median tenure (churned)  : {churned['Tenure'].median():.0f} months
  Median tenure (retained) : {retained['Tenure'].median():.0f} months

── Key Cohort Finding ─────────────────────────────────────────
  Monthly contract + ≤3 month tenure = {monthly_early_pct:.0f}% of all churned customers
  → Strongest signal for early-engagement intervention

── Monthly Charges ────────────────────────────────────────────
  Avg (churned)   : ${churned['MonthlyCharges'].mean():.2f}
  Avg (retained)  : ${retained['MonthlyCharges'].mean():.2f}

── Visualizations Produced (11) ───────────────────────────────
  01  Churn Distribution Donut
  02  Tenure Histogram
  03  Monthly Charges Box Plot
  04  Churn Rate by Contract Type
  05  Churn Rate by Tenure Band
  06  Correlation Heatmap
  07  Churn by Internet Service
  08  Monthly Charges vs Tenure Scatter
  09  Cohort Analysis Heatmap (Contract × Tenure)
  10  Churn by Payment Method
  11  Key Findings Summary Dashboard
"""

print(report)
with open(f"{OUT}/churn_summary_report.txt", "w") as f:
    f.write(report)

print("\n✅ All outputs saved to ./outputs/")
