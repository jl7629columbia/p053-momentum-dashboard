# p053 · Portfolio Hedging and Timing for Momentum Strategies

**Release: final, December 17, 2026.** Matches the 39-page final report in [p053-momentum-code](https://github.com/jl7629columbia/p053-momentum-code/blob/main/reports/p053_final_report.pdf).

Public website for the Columbia IEOR E4511 project p053 (sponsor: Occudo), December 2026.
Two pages:

- **Final report**: results in sections A–F, with numbers from the final report.
- **Occudo technical review**: seven workstreams (data, scaling rules, skew-t, costs, crash signals, selection, decay and execution).

Main result: managed WML (Daniel–Moskowitz scaling, rebalanced monthly) has net Sharpe 1.09 vs 0.64 for static WML over 1935–2023 at 10 bp costs
(difference +0.45, 95% block-bootstrap CI 0.22 to 0.69). In Mar 2006–Mar 2026 managed WML's net Sharpe was also higher, including under adverse costs, but the 95% interval for that lead alone includes zero (+0.37, −0.08 to 0.80). Over the full history the edge depends on pre-1975 costs: doubling only those (150 bp) turns the lead to −0.10.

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
