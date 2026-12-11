"""Build the public, summary-only data bundle for the p053 website.

Reads the private daily ledger and report outputs (licensed-data derivatives, kept local) and writes
monthly series and precomputed summaries to app/data. No daily return series leave this script.
"""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd

PRIVATE = Path(sys.argv[1])          # folder with ledger.parquet, tables.json and the small CSVs
EXTRA = Path(sys.argv[2])            # report/extra (final report analyses)
DECK = Path(sys.argv[3])             # deck_data.json used by the final presentation
OUT = Path(sys.argv[4])              # app/data of the public site
OUT.mkdir(parents=True, exist_ok=True)

SEL, DM, BASE = "Dynamic half WML + half HML Devil", "DM2016, monthly rebalancing", "WML constant 1x"
p = pd.read_parquet(PRIVATE / "ledger.parquet"); p["date"] = pd.to_datetime(p.date)

# 1. monthly net returns for all 15 rules, and month-end exposure of the two dynamic rules
net = p.pivot(index="date", columns="strategy", values="net")
monthly = (1 + net).resample("ME").prod(min_count=1) - 1
monthly.index = monthly.index.strftime("%Y-%m")
monthly.round(6).to_csv(OUT / "monthly_net_returns.csv", index_label="month")
w = p.pivot(index="date", columns="strategy", values="w")[[DM, SEL]].resample("ME").last()
w.index = w.index.strftime("%Y-%m")
w.round(4).to_csv(OUT / "monthly_exposure.csv", index_label="month")

# 2. exact cost replay from summary statistics: net = A - fee*F - lb*L - wb*W - vb*V (linear in the fees)
def components(f):
    f = f.set_index("date")
    if f["kind"].eq("value_momentum").any():
        h = f.held_each
        return pd.DataFrame({"A": f.gross - f.financing, "F": (1 + f.gross) * f.traded / 1e4,
                             "L": np.where(h >= 0, h.abs(), 0) / 252, "W": np.where(h < 0, h.abs(), 0) / 252, "V": h.abs() / 252}, index=f.index)
    h = f.w.shift(1); iswml = f["kind"].eq("wml").astype(float)
    return pd.DataFrame({"A": (1 + f.gross) * (1 - f.hedge) - 1 - f.financing, "F": (1 + f.gross) * f.traded * (1 - f.hedge) / 1e4,
                         "L": np.where(h >= 0, h.abs(), 0) / 252 * iswml, "W": np.where(h < 0, h.abs(), 0) / 252 * iswml, "V": 0.0}, index=f.index).where(h.notna())
comp = {n: components(p[p.strategy == n]) for n in [SEL, DM, BASE]}
default = np.array([1, -10, -.015, -.005, -.015])
for n, c in comp.items():   # the decomposition must reproduce the stored net returns
    err = (c.values @ default - p[p.strategy == n].set_index("date").net).abs().max()
    assert err < 1e-12, (n, err)
common = pd.concat({n: c @ default for n, c in comp.items()}, axis=1).dropna().index
PERIODS = {"1935-2023": ("1935", "2023"), "2006-2026": ("2006-03", "2026-03"), "2024-2026": ("2024", "2026-03")}
model = {"columns": list("AFLWV"), "formula": "net = A - fee_bp*F - loser_borrow*L - winner_borrow*W - value_borrow*V", "periods": {}}
for key, (a, z) in PERIODS.items():
    model["periods"][key] = {}
    for n, c in comp.items():
        x = c.loc[common].loc[a:z]
        model["periods"][key][n] = {"n": len(x), "mean": x.mean().tolist(), "cov": x.cov().values.tolist()}
(OUT / "cost_model.json").write_text(json.dumps(model))
mc = {}
for n, c in comp.items():
    c = c.loc[common]
    m = pd.DataFrame({"A": (1 + c.A).resample("ME").prod() - 1, **{k: c[k].resample("ME").sum() for k in "FLWV"}})
    m.index = m.index.strftime("%Y-%m"); mc[n] = m
pd.concat(mc, axis=1).round(8).to_csv(OUT / "cost_model_monthly.csv", index_label="month")

# 3. summary tables: drop the one daily table from tables.json
T = json.loads((PRIVATE / "tables.json").read_text(encoding="utf-8"))
T.pop("I_summary.xlsx:value_momentum_daily", None)
(OUT / "tables.json").write_text(json.dumps(T), encoding="utf-8")
for f in PRIVATE.glob("*.csv"):
    shutil.copy2(f, OUT / f.name)
shutil.copy2(PRIVATE / "selection_metadata.json", OUT / "selection_metadata.json")
vs = json.loads((PRIVATE / "validation_status.json").read_text())   # keep step names and exit codes only (no local paths)
(OUT / "validation_status.json").write_text(json.dumps({"status": vs["status"], "started_utc": vs["started_utc"],
                                                        "steps": [{"name": s["name"], "exit_code": s["exit_code"]} for s in vs["steps"]]}, indent=1))
(OUT / "report").mkdir(exist_ok=True)
for f in ["bootstrap_ci.csv", "controls_raw.csv", "controls_risk_matched.csv", "daily_leg_rebalancing.csv", "delong.csv", "mechanism_states.csv",
          "time_varying_costs.csv", "turnover_per_risk.csv", "value_cost_grid.csv", "selected_robustness.csv", "capacity_curve.csv",
          "dm_vs_static.json", "variance_gate.json", "rebound2009.json"]:
    shutil.copy2(EXTRA / f, OUT / "report" / f)
deck = json.loads(DECK.read_text())
keep = {k: deck[k] for k in ["rebound", "growth10", "dd10", "recent"]}   # weekly or coarser
(OUT / "report" / "figure_series.json").write_text(json.dumps(keep))

# 4. scalar facts the pages quote
q = p[p.strategy == SEL].set_index("date").w.dropna()
facts = {"strategy_days": int(len(p)), "combo_full_weight_share": float((q >= 1 - 1e-9).mean()),
         "combo_last_date": str(q.index[-1].date()), "combo_last_scale": float(q.iloc[-1]),
         "dm_last_weight": float(p[p.strategy == DM].set_index("date").w.dropna().iloc[-1]),
         "rebound_2009": {n: float((1 + net[n].loc["2009-03-09":"2009-09-30"]).prod() - 1) for n in [SEL, DM, BASE]}}
(OUT / "facts.json").write_text(json.dumps(facts, indent=1))
print("ok", sorted(x.name for x in OUT.iterdir()))
