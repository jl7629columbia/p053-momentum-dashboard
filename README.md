# p053 · Portfolio Hedging and Timing for Momentum Strategies

Public website for the Columbia IEOR E4511 project p053 (sponsor: Occudo), December 2026.
Two pages:

- **Final presentation**: sections A–F of the final presentation, with numbers from the final report.
- **Occudo technical review**: seven workstreams (data, scaling rules, skew-t, costs, crash signals, selection, decay and execution).

Main result: managed WML (Daniel–Moskowitz scaling, rebalanced monthly) has net Sharpe 1.09 vs 0.64 for static WML over 1935–2023 at 10 bp costs
(difference +0.45, 95% block-bootstrap CI 0.22 to 0.69). The edge holds at modern trading costs; over the full history it depends on how high costs were before 1975.

## Data on this site

`app/data/` holds **summary results only**: monthly net returns of the 15 rules, month-end exposures, result tables, and summary statistics
(means and covariances) of the daily cost components, which let the cost sliders reprice Sharpe ratios exactly.
No daily return series, stock-level data or raw licensed inputs (CRSP, RavenPack, Bloomberg) are included.
`tools/build_public_data.py` shows how the bundle was derived from the team's private outputs; it needs those outputs to run.

## Run locally

```bash
pip install -r requirements.txt
python -m streamlit run app/main.py
```

Team: Jingyi Liao, Haixin Shen, Kathryn Lee, Michael Wang, Zhicheng Hu, Xuanyu Wang, Ruocheng Gu.
Starting paper: Daniel, K. and Moskowitz, T. J. (2016), "Momentum Crashes," *Journal of Financial Economics* 122(2), 221–247.
