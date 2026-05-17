# Customer Churn Analysis
**Telecom Dataset | March 2025 – April 2025**

## Overview
Analyzed behavior of 7,043 telecom customers to identify churn patterns based on tenure, contract type, and monthly charges.

## Project Structure
```
CustomerChurnAnalysis/
├── churn_analysis.py       ← Main analysis script (run this)
├── requirements.txt        ← Python dependencies
├── README.md               ← You are here
└── outputs/
    ├── telco_churn.csv                        ← Generated dataset (7,043 rows)
    ├── churn_summary_report.txt               ← Key findings report
    ├── 01_churn_distribution_donut.png
    ├── 02_tenure_histogram.png
    ├── 03_monthly_charges_boxplot.png
    ├── 04_churn_by_contract.png
    ├── 05_churn_by_tenure_band.png
    ├── 06_correlation_heatmap.png
    ├── 07_churn_by_internet_service.png
    ├── 08_scatter_charges_vs_tenure.png
    ├── 09_cohort_contract_tenure_heatmap.png
    ├── 10_churn_by_payment_method.png
    └── 11_summary_dashboard.png
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the analysis
python churn_analysis.py
```

All 11 visualizations + CSV + report will be saved to the `outputs/` folder.

## Key Findings
| Metric | Value |
|---|---|
| Overall Churn Rate | ~30% |
| Month-to-month churn rate | 46.9% |
| Two-year contract churn rate | 3.6% |
| Median tenure (churned) | 8 months |
| Median tenure (retained) | 27 months |
| High-risk cohort (monthly + ≤3 mo tenure) | ~38% of all churned |
| Avg monthly charge (churned) | $68.76 |
| Avg monthly charge (retained) | $55.28 |

## Visualizations Produced (11)
1. Churn Distribution Donut
2. Tenure Histogram (Churned vs Retained)
3. Monthly Charges Box Plot
4. Churn Rate by Contract Type
5. Churn Rate by Tenure Band
6. Correlation Heatmap
7. Churn by Internet Service Type
8. Monthly Charges vs Tenure Scatter
9. Cohort Analysis Heatmap (Contract × Tenure)
10. Churn by Payment Method
11. Key Findings Summary Dashboard

## Tech Stack
- Python 3.x
- pandas, numpy — data manipulation
- matplotlib, seaborn — visualizations
- scikit-learn — (available for modeling extension)
