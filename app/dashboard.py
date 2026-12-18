"""IEOR E4511 p053 final report page: managing momentum's crash risk, from backtest to implementation.

Numbers follow the final report (December 2026). The page reads a public, summary-only bundle:
monthly series, precomputed tables and summary statistics. No daily or stock-level data are included.
"""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REP = DATA / "report"

# Colors follow the final presentation: navy = managed WML (recommended), orange = the value variant, grey = comparisons.
NAVY = "#0B2265"; ORANGE = "#E07A1F"; GREY = "#9CA3AF"; INK = "#1F2937"; LBLUE = "#B9D8EB"; RED = "#B42318"; TINT = "#E8ECF5"
FONT = "Inter, -apple-system, 'Helvetica Neue', Arial, sans-serif"
SEL = "Dynamic half WML + half HML Devil"; DM = "DM2016, monthly rebalancing"; BASE = "WML constant 1x"
MANAGED, COMBO, PLAIN = "Managed WML", "Momentum + value", "Static WML"
LABEL = {DM: MANAGED, SEL: COMBO, BASE: PLAIN}
COLOR = {MANAGED: NAVY, COMBO: ORANGE, PLAIN: GREY}
PERIODS = {"Jan 1935 – Dec 2023": "1935-2023", "Mar 2006 – Mar 2026": "2006-2026", "Jan 2024 – Mar 2026": "2024-2026"}
TEAM = [("Jingyi Liao", "jl7629", "🐹", "#EEF3F7"), ("Haixin Shen", "hs3719", "🦊", "#F7EEEE"), ("Kathryn Lee", "yl6341", "🐰", "#EEF3F7"),
        ("Michael Wang", "zw3086", "🐼", "#F7EEEE"), ("Ruocheng Gu", "rg3797", "🐯", "#EEF3F7"), ("Xuanyu Wang", "xw3183", "🐨", "#F7EEEE"),
        ("Zhicheng Hu", "zh2759", "🐶", "#EEF3F7")]

st.set_page_config(page_title="p053 · Portfolio Hedging and Timing for Momentum Strategies", page_icon="📉", layout="wide")
st.markdown("<style>" + (HERE / "style.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)


# ---------- data (summary bundle only) ----------
@st.cache_data
def load():
    rd = lambda name: pd.read_csv(REP / name, index_col=0)
    return dict(
        tables=json.loads((DATA / "tables.json").read_text(encoding="utf-8")),
        meta=json.loads((DATA / "selection_metadata.json").read_text(encoding="utf-8")),
        facts=json.loads((DATA / "facts.json").read_text(encoding="utf-8")),
        status=json.loads((DATA / "validation_status.json").read_text(encoding="utf-8")),
        monthly=pd.read_csv(DATA / "monthly_net_returns.csv", index_col=0),
        expo=pd.read_csv(DATA / "monthly_exposure.csv", index_col=0),
        cost=json.loads((DATA / "cost_model.json").read_text(encoding="utf-8")),
        cost_m=pd.read_csv(DATA / "cost_model_monthly.csv", index_col=0, header=[0, 1]),
        fs=json.loads((REP / "figure_series.json").read_text(encoding="utf-8")),
        boot=rd("bootstrap_ci.csv"), raw=rd("controls_raw.csv"), risk=rd("controls_risk_matched.csv"), legreb=rd("daily_leg_rebalancing.csv"),
        delong=pd.read_csv(REP / "delong.csv").set_index("signal"), mech=rd("mechanism_states.csv"), tvc=rd("time_varying_costs.csv"),
        tpr=rd("turnover_per_risk.csv"), vgrid=rd("value_cost_grid.csv"), selrob=rd("selected_robustness.csv"), capc=rd("capacity_curve.csv"),
        dmvs=json.loads((REP / "dm_vs_static.json").read_text()), vgate=json.loads((REP / "variance_gate.json").read_text()),
        val2009=json.loads((REP / "rebound2009.json").read_text()),
        bper=pd.read_csv(REP / "bootstrap_by_period.csv", index_col=[0, 1]), french=pd.read_csv(REP / "french_benchmark.csv", index_col=0),
        lev=pd.read_csv(REP / "leverage_cap.csv", index_col=0), split=json.loads((REP / "edge_split.json").read_text()))


D = load()
TABLES, META, FACTS = D["tables"], D["meta"], D["facts"]


def table(book, sheet):
    d = TABLES[book + ":" + sheet]
    frame = pd.DataFrame(d["data"], index=d["index"], columns=d["columns"])
    for col in frame:
        values = frame[col].dropna()
        if any(isinstance(v, str) for v in values) and any(not isinstance(v, str) for v in values):
            frame[col] = frame[col].map(lambda v: "" if pd.isna(v) else str(v))
    return frame


def sharpe_from_model(period, name, fee_bp, lb, wb, vb):
    """Exact annualized net Sharpe from the stored daily mean vector and covariance of the cost components."""
    s = D["cost"]["periods"][period][name]
    p = np.array([1.0, -fee_bp, -lb, -wb, -vb])
    m, c = np.array(s["mean"]), np.array(s["cov"])
    return float(m @ p / np.sqrt(p @ c @ p) * np.sqrt(252)), float(m @ p * 252)


def monthly_under(name, fee_bp, lb, wb, vb):
    """Approximate monthly net return under new fees: monthly gross-of-fee return minus monthly fee sums."""
    m = D["cost_m"][name]
    return m["A"] - fee_bp * m["F"] - lb * m["L"] - wb * m["W"] - vb * m["V"]


def mdrawdown(r):
    w = (1 + r.fillna(0)).cumprod()
    return w / w.cummax().clip(lower=1) - 1


# ---------- plotting helpers ----------
def layout(fig, height=360, legend=True):
    fig.update_traces(textfont_size=11, selector=dict(type="bar"))
    fig.update_layout(height=height, font=dict(family=FONT, size=12, color=INK), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=8, r=16, t=36, b=12), showlegend=legend,
                      legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"), hovermode="x unified",
                      hoverlabel=dict(font_family=FONT, bgcolor="white", font_color=INK))
    common = dict(zeroline=False, automargin=True, tickfont=dict(color="#4B5563"), showline=True, linecolor="#9CA3AF", linewidth=1,
                  ticks="outside", tickcolor="#9CA3AF", ticklen=4)
    fig.update_xaxes(showgrid=False, **common)
    fig.update_yaxes(gridcolor="#EEF0F3", **common)
    return fig


MINUS = re.compile(r"(?<![\w.])-(?=\d)")


def minus(text):
    """Typographic minus for negative numbers in display text."""
    return MINUS.sub("−", text)


def chart(fig, key):
    for tr in fig.data:
        if getattr(tr, "text", None) is not None and not isinstance(tr.text, str):
            tr.text = [minus(t) if isinstance(t, str) else t for t in tr.text]
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False, "scrollZoom": False, "displayModeBar": False}, key=key)


def html(text):
    st.markdown(minus(text), unsafe_allow_html=True)


def section(anchor, kicker, title, lede):
    html(f'<div class="sec" id="{anchor}"><div class="wskick" style="margin:0 0 .4rem"><span class="kicker">{kicker}</span></div>'
         f'<h2>{title}</h2><p class="lede">{lede}</p></div>')


def takeaway(text):
    html(f'<div class="takeaway">{text}</div>')


def src(text):
    html(f'<div class="src">{text}</div>')


def ctitle(text, sub=""):
    html(f'<div class="ct">{text} <span>{sub}</span></div>')


def kpis(items, cols=None):
    style = f' style="grid-template-columns:repeat({cols},minmax(0,1fr))"' if cols else ""
    html(f'<div class="kpis"{style}>' + "".join(f'<div class="kpi"><div class="l">{l}</div><div class="v">{v}</div><div class="d">{d}</div></div>' for l, v, d in items) + "</div>")


def hbar(labels, values, colors, fmt="{:.2f}", height=260, xtitle="", xrange=None):
    f = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors, text=[fmt.format(v) for v in values],
                         textposition="outside", cliponaxis=False, width=.6))
    f = layout(f, height, legend=False); f.update_layout(hovermode="closest", margin=dict(l=8, r=48, t=12, b=12))
    f.update_yaxes(autorange="reversed"); f.update_xaxes(title=xtitle, showgrid=True, gridcolor="#EEF0F3", range=xrange)
    return f


# ---------- numbers used in the story ----------
h_full = table("I_summary.xlsx", "headline_1935-2023")
h_live = table("I_summary.xlsx", "headline_2006-2026")
h_recent = table("I_summary.xlsx", "headline_2024-2026")
sens = table("I_summary.xlsx", "sensitivity_2006-2026")
cap = table("I_summary.xlsx", "capacity_candidates")
sel = table("I_summary.xlsx", "selection_bootstrap")
boot, raw, risk = D["boot"], D["raw"], D["risk"]
n_rules = META["candidate_count"]
reb = FACTS["rebound_2009"]
dm_static = boot.loc["dm - base"]
cap_lo, cap_hi = float(cap.loc[DM, "capacity low ($M, 1-day trading)"]), float(cap.loc[DM, "capacity high ($M, 5-day trading)"])
steps = D["status"].get("steps", [])
steps_ok = sum(s.get("exit_code") == 0 for s in steps)
RM = {"managed": "Managed WML (monthly DM2016)", "combo": "Momentum + value (selected; M3-gated 50/50)", "static": "Static WML",
      "daily": "Daily DM2016", "half": "Alarm-scaled half WML (no value)", "mix": "Static 50/50 WML + HML Devil (q = 1)",
      "mvalue": "Managed WML + HML Devil, 50/50", "shalf": "Static half WML (no value)"}

# ================= A · EXECUTIVE SUMMARY =================
NAV = [("summary", "A Summary"), ("approach", "B Approach"), ("findings", "C Findings"), ("value", "C Value"), ("validation", "C Validation"),
       ("failures", "D What failed"), ("next", "E Next semester"), ("closing", "F Closing")]
html('<div class="mast" id="summary"></div><div class="course">Columbia University · IEOR E4511 · Project p053 · Final report</div>'
     '<div class="project"><b>Portfolio Hedging and Timing for Momentum Strategies</b></div>'
     '<div class="project" style="margin-top:.1rem">Sponsor: Occudo</div>'
     '<div class="team">' + "".join(f'<div class="member"><div class="av" style="background:{bg}">{e}</div><div><b>{n}</b><span>{u}</span></div></div>' for n, u, e, bg in TEAM) + '</div>'
     '<div class="paper"><b>Starting paper:</b> Daniel, K. and Moskowitz, T. J. (2016), “Momentum Crashes,” <i>Journal of Financial Economics</i> 122(2), 221–247.</div>'
     '<nav class="nav">' + "".join(f'<a href="#{a}">{t}</a>' for a, t in NAV) + '</nav>'
     '<div class="wskick"><span class="kicker">A · Executive summary</span></div>'
     '<div class="hero-title">Managed WML avoided the <em>2009 momentum crash</em></div>'
     '<div class="hero-deck">Net of costs, the managed rule (Daniel–Moskowitz scaling, rebalanced monthly) kept the momentum premium over 1935–2023 and gained in the '
     'March–September 2009 rebound, when static momentum lost most of its value. It is our primary recommendation. A momentum + value mix is a documented crash offset, '
     'but its trading costs are assumed, not measured.</div>')
kpis([("Net Sharpe · 1935–2023, 10 bp", f'{h_full.loc[DM, "Sharpe net"]:.2f} vs {h_full.loc[BASE, "Sharpe net"]:.2f}', "Managed vs static WML"),
      ("2009 rebound · Mar 9 – Sep 30", f'{reb[DM]:+.0%} vs {reb[BASE]:+.0%}', f"Managed vs static WML · momentum + value {reb[SEL]:+.0%}"),
      ("Managed − static, net Sharpe", f'+{dm_static.point:.2f}', f"95% block-bootstrap CI {dm_static.lo95:.2f} to {dm_static.hi95:.2f}"),
      ("Approximate capacity · managed WML", f"${cap_lo:.0f}–{cap_hi:.0f}M", "1- to 5-day execution at 10% of daily volume")])

rb = D["fs"]["rebound"]
wealth = pd.DataFrame({MANAGED: rb["managed"], COMBO: rb["combo"], PLAIN: rb["static"]}, index=pd.to_datetime(rb["dates"]))
ctitle("Value of $100 invested", "· Sep 2008 – Dec 2009, weekly, net of costs")
f = go.Figure()
f.add_vrect(x0="2009-03-09", x1="2009-09-30", fillcolor="rgba(11,34,101,.06)", line_width=0)
f.add_annotation(x="2009-03-09", y=1, yref="paper", xanchor="left", yanchor="top", align="left", showarrow=False, xshift=8, yshift=-6,
                 text="<b>Mar 9 – Sep 30, 2009</b><br>Market rebound; shorted losers rally", font=dict(size=12, color=NAVY))
for name in [PLAIN, COMBO, MANAGED]:
    f.add_trace(go.Scatter(x=wealth.index, y=wealth[name], name=f"{name}  ${wealth[name].iloc[-1]:.0f}",
                           line=dict(color=COLOR[name], width=3 if name == MANAGED else 2.2), hovertemplate="$%{y:.0f}<extra>" + name + "</extra>"))
f = layout(f, 330)
f.update_xaxes(dtick="M3", tickformat="%b %Y"); f.update_yaxes(tickprefix="$", rangemode="tozero")
chart(f, "hero")
html(f'<div class="hero-note">Shaded window: managed WML {reb[DM]:+.1%}, momentum + value {reb[SEL]:+.1%}, static WML {reb[BASE]:+.1%}. '
     'Net of 10 bp per dollar traded and borrow fees. Part of the gap reflects lower average risk. Source: CRSP, Kenneth French Data Library, AQR, team analysis.</div>')
html('<div class="tiles">'
     f'<div class="tile"><div class="t">1 · A validated, cost-aware platform</div><div class="big">{n_rules} rules on one ledger and one calendar</div>'
     f'<p>{steps_ok} of {len(steps)} automated validation checks pass; figures and tables are rebuilt from saved results by script (see the code repository).</p></div>'
     f'<div class="tile"><div class="t">2 · A primary rule: managed WML</div><div class="big">Daniel–Moskowitz scaling, rebalanced monthly; {h_full.loc[DM, "Sharpe net"]:.2f} net Sharpe</div>'
     '<p>Higher net Sharpe than static WML in 2006–2026, also under adverse costs, though that lead alone is not significant; over 1935–2023 the edge depends on how high costs were before 1975.</p></div>'
     f'<div class="tile"><div class="t">3 · Value as a crash offset</div><div class="big">Correlation {D["mech"].loc["Bear-market rebounds (market up)", "Corr(WML, HML Devil)"]:.2f} with momentum in bear-market rebounds</div>'
     '<p>Value-sleeve turnover and borrow are assumptions: AQR publishes HML Devil as factor returns, without holdings.</p></div></div>')

# ================= B · STARTING POINT AND APPROACH =================
section("approach", "B · Inherited work and approach", "We inherited nothing and built the rule in three phases",
        "Starting point: the paper, the authors’ replication package and CRSP. No code, data or models from a previous cohort.")
html('<div class="pipe">'
     '<div class="step given"><div class="n">Starting inputs</div><b>Paper + replication package</b><span>Daniel & Moskowitz (2016), the authors’ MATLAB code, Kenneth French data, CRSP through WRDS.</span>'
     '<div class="stat">1927–2023<small>author history</small></div></div>'
     '<div class="step"><div class="n">Phase 1 · first half</div><b>Replicate</b><span>Authors’ code translated to Python; momentum deciles rebuilt independently from CRSP, extended to March 2026.</span>'
     '<div class="stat">0.98<small>daily correlation with the author series</small></div></div>'
     '<div class="step"><div class="n">Phase 2 · second half</div><b>Make it tradable</b><span>Real-time scaling, one-day lag, costs, borrow, capacity; selection adjusted for multiple testing.</span>'
     f'<div class="stat">{n_rules}<small>candidates on one calendar, 1935–2023</small></div></div>'
     '<div class="step"><div class="n">Phase 3 · after review</div><b>Answer Occudo</b><span>News, macro, large-cap and crowding signals; turnover control; execution model; value–momentum.</span>'
     f'<div class="stat">{FACTS["strategy_days"]/1e3:,.0f}k<small>strategy-days in the cost ledger</small></div></div>'
     '<div class="step"><div class="n">Governance</div><b>Validation</b><span>Same data, timing, cost model and statistics for every rule.</span>'
     f'<div class="stat">{steps_ok} / {len(steps)}<small>automated checks pass</small></div></div>'
     "</div>")

left, right = st.columns([1.05, 1], gap="large")
with left:
    ctitle("How managed WML sets its position")
    html('<ul class="method">'
         '<li>WML buys past winners and shorts past losers (12–2 month returns, deciles).</li>'
         '<li>Managed WML forecasts WML’s return and variance from past data only.</li>'
         '<li>Exposure rises with expected return and falls with forecast variance.</li>'
         '<li>Re-set at each month-end and traded one day after the signal, net of modelled costs.</li></ul>')
    ex = D["expo"].loc["2000-01":]
    f = go.Figure(go.Scatter(x=pd.to_datetime(ex.index), y=ex[DM], name="Managed WML exposure", line=dict(color=NAVY, width=2), fill="tozeroy",
                             fillcolor="rgba(11,34,101,.08)", hovertemplate="%{y:.2f}×<extra></extra>"))
    f.add_hline(y=1, line_dash="dot", line_color=GREY)
    f = layout(f, 240, legend=False); f.update_yaxes(title="Exposure, × WML")
    ctitle("Managed WML month-end exposure", "· Jan 2000 – Mar 2026")
    chart(f, "exposure")
with right:
    ms = table("E_summary.xlsx", "WML by market state")
    lab = ["Bear, high vol (panic)", "Bear, calm", "Bull, high vol", "Normal"]
    ctitle("Momentum crashes cluster in panic states", "· share of months with WML below −10%, Jan 1931 – Mar 2026")
    chart(hbar([f"{l} (n={int(n)})" for l, n in zip(lab, ms["months"])], ms["crash_months_pct"].values, [NAVY, GREY, GREY, GREY], "{:.1f}%", 230,
               "Share of months, %"), "states")
    beta = table("E_summary.xlsx", "Conditional betas 1927-2023")["Bear-market beta, up months"]
    src(f"In bear-market rebounds the shorted losers carry a market beta of {beta['LOS']:.1f}, against {beta['WIN']:.1f} for winners (1927–2023): "
        "shorting the losers is a short position in a high-beta portfolio exactly when the market rebounds. Historical association, not a causal estimate.")

fr = D["french"]
st.markdown("### Our data against a public benchmark")
left, right = st.columns([1.3, 1], gap="large")
with left:
    ctitle("Monthly WML: ours vs Kenneth French's momentum deciles", "· value-weighted, prior 12–2, top minus bottom decile, before costs")
    html('<table class="cmp"><tr><th>Window</th><th>Months</th><th>Correlation</th><th>Sharpe, ours</th><th>Sharpe, French</th></tr>' +
         "".join(f'<tr{" class=hl" if k == "2024-2026" else ""}><td>{lab}</td><td>{int(fr.loc[k, "months"])}</td><td><b>{fr.loc[k, "corr"]:.2f}</b></td>'
                 f'<td>{fr.loc[k, "sharpe_ours"]:.2f}</td><td>{fr.loc[k, "sharpe_french"]:.2f}</td></tr>'
                 for k, lab in [("1935-2023", "1935–2023, author series"), ("2005-2023", "2005–2023, author series"), ("2024-2026", "2024 – Mar 2026, our construction")]) +
         "</table>")
with right:
    kpis([("Correlation with French, 1935–2023", f'{fr.loc["1935-2023", "corr"]:.2f}', "Author series; different universe and breakpoints"),
          ("Correlation, 2024 – Mar 2026", f'{fr.loc["2024-2026", "corr"]:.2f}', "Our construction; only 27 months")], cols=1)
    src("Our rebuild matches the authors' series at 0.98 (daily, 2006–2023). Against the public French deciles the long-sample correlation is high, but our "
        "2024–26 construction tracks them less closely and earns more, so the extension is not out-of-sample confirmation. Report: Tables 28–29.")

# ================= C · FINDINGS =================
section("findings", "C · Accomplishment 2 · Candidate comparison", "Costs reorder the 15 candidates",
        f"All {n_rules} candidates share the same 23,126 trading days (1935–2023), with the same modelled trading, borrow, hedge and financing costs.")
left, right = st.columns([1.25, 1], gap="large")
with left:
    NICE = {"DM2016": "Daily DM2016", DM: "Managed WML (monthly DM2016)", "skt: risk x Ib": "Skew-t: risk × bear", "BS2015": "BS2015 vol scaling",
            "skt: k+risk": "Skew-t: k + risk", "cdVol": "Downside-vol scaling", SEL: "Momentum + value", "DM2016 hedge + timing": "DM2016 on hedged WML",
            "WML 3-factor hedged": "WML, 3-factor hedged", "WML + panic overlay": "WML + panic overlay", "WML vol-matched": "Vol-matched WML",
            BASE: "Static WML", "WIN 3f-hedged, BS2015": "Winners only, hedged, BS2015", "skt: mu+risk": "Skew-t: μ + risk", "WIN 3f-hedged, static": "Winners only, hedged"}
    h = h_full.sort_values("Sharpe net")
    ctitle("Gross vs net Sharpe", "· 1935–2023, 10 bp per dollar traded plus borrow")
    xs, ys = [], []
    for s in h.index:
        xs += [h.loc[s, "Sharpe gross"], h.loc[s, "Sharpe net"], None]; ys += [NICE[s], NICE[s], None]
    f = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#D1D5DB", width=3), hoverinfo="skip", showlegend=False))
    f.add_trace(go.Scatter(x=h["Sharpe gross"], y=[NICE[s] for s in h.index], mode="markers", name="Gross", marker=dict(size=10, color="white", line=dict(color=GREY, width=2))))
    f.add_trace(go.Scatter(x=h["Sharpe net"], y=[NICE[s] for s in h.index], mode="markers", name="Net of costs",
                           marker=dict(size=[16 if s in (SEL, DM) else 11 for s in h.index], color=[ORANGE if s == SEL else NAVY if s == DM else "#4B5563" for s in h.index])))
    f = layout(f, 470); f.update_layout(hovermode="closest")
    f.update_yaxes(tickvals=[NICE[s] for s in h.index], ticktext=[f"<b>{NICE[s]}</b>" if s in (SEL, DM) else NICE[s] for s in h.index], showgrid=False)
    f.update_xaxes(showgrid=True, gridcolor="#EEF0F3", title="Annualized Sharpe ratio")
    chart(f, "dumbbell")
with right:
    mu = h_full.loc["skt: mu+risk"]
    d_cv = boot.loc["sel - dm"]
    kpis([("Skew-t μ + risk", f'{mu["Sharpe gross"]:.2f} → {mu["Sharpe net"]:.2f}', f'Gross vs net at {mu["Turnover x / yr"]:.0f}× annual turnover'),
          ("Momentum + value − managed WML", f"{d_cv.point:+.2f}", f"Net Sharpe; 95% CI {d_cv.lo95:.2f} to {d_cv.hi95:.2f}: not significant")], cols=2)
    ctitle("Why we recommend managed WML over the rule’s pick")
    tr = D["tpr"]
    html('<table class="cmp wrap"><tr><th></th><th>Managed WML</th><th>Momentum + value</th></tr>'
         f'<tr><td>Volatility, actual positions</td><td>{tr.loc[DM, "Vol %"]:.1f}%</td><td>{tr.loc[SEL, "Vol %"]:.1f}%</td></tr>'
         f'<tr><td>Turnover, actual positions</td><td>{tr.loc[DM, "Turnover"]:.1f}×</td><td><b>{tr.loc[SEL, "Turnover"]:.1f}×</b></td></tr>'
         f'<tr class="hl"><td>Turnover at 10% volatility</td><td><b>{tr.loc[DM, "Turnover per 10% vol"]:.1f}×</b></td><td>{tr.loc[SEL, "Turnover per 10% vol"]:.1f}×</td></tr>'
         f'<tr class="hl"><td>Breakeven trading cost</td><td><b>{h_full.loc[DM, "Breakeven cost bp"]:.0f} bp</b></td><td>{h_full.loc[SEL, "Breakeven cost bp"]:.0f} bp</td></tr>'
         f'<tr><td>Net Sharpe, 1935–2023</td><td><b>{h_full.loc[DM, "Sharpe net"]:.2f}</b></td><td>{h_full.loc[SEL, "Sharpe net"]:.2f}</td></tr></table>')
    html('<div class="note"><b>The formal rule picked momentum + value</b> on raw turnover (beats static WML, adjusted p = '
         f'{sel.loc[SEL, "p adjusted (21d)"]:.3f}; tied with the best Sharpe; lowest turnover). Raw turnover falls with volatility, and momentum + value runs at half the risk. '
         'At equal risk managed WML trades less and breaks even at a higher cost, so we recommend it and report the rule’s choice as recorded.</div>')

st.markdown("### At equal risk, managed WML compounds fastest")
left, right = st.columns([1.5, 1], gap="large")
g10 = D["fs"]["growth10"]
with left:
    ctitle("Growth of $1, 1935–2023, net of costs", "· each strategy scaled ex post to 10% volatility (log scale)")
    f = go.Figure()
    for key, name in [("static", PLAIN), ("combo", COMBO), ("managed", MANAGED)]:
        f.add_trace(go.Scatter(x=g10["years"], y=g10[key], name=f"{name}  ${g10[key][-1]:,.0f}", line=dict(color=COLOR[name], width=3 if name == MANAGED else 2.2),
                               hovertemplate="$%{y:,.0f}<extra>" + name + "</extra>"))
    f = layout(f, 330); f.update_yaxes(type="log", tickprefix="$", title="Growth of $1")
    chart(f, "growth10")
with right:
    ctitle("Months below −10%, at 10% volatility", "· 1935–2023")
    chart(hbar([MANAGED, COMBO, "Daily DM2016", PLAIN], [risk.loc[RM[k], "Months < -10%"] for k in ["managed", "combo", "daily", "static"]],
               [NAVY, ORANGE, GREY, GREY], "{:.0f}", 220, "Number of months"), "bad10")
    html('<table class="cmp"><tr><th>At 10% volatility</th><th>Max drawdown</th><th>Worst month</th></tr>' +
         "".join(f'<tr><td>{n}</td><td>{risk.loc[RM[k], "Max DD %"]:.0f}%</td><td>{risk.loc[RM[k], "Worst month %"]:.0f}%</td></tr>'
                 for n, k in [(MANAGED, "managed"), (COMBO, "combo"), (PLAIN, "static")]) + "</table>")
src("Scaled ex post to 10% volatility for comparison: a diagnostic, not a tradable rule; positions were not re-run through the cost ledger. "
    "Momentum + value has the smallest drawdown of the three; managed WML compounds fastest. Report: Tables 4–6, Figure 4.")

# ================= C · VALUE =================
mech = D["mech"]
section("value", "C · Accomplishment 3 · Value as a crash offset", "Value rises when momentum crashes",
        "Mean monthly returns by market state, 1935 – Mar 2026. The offset is largest in bear-market rebounds, exactly when momentum crashes.")
left, right = st.columns([1.3, 1], gap="large")
with left:
    states = [("Bull markets", "Bull markets"), ("Bear, market falls", "Bear markets, market down"), ("Bear, market rebounds", "Bear-market rebounds (market up)")]
    xl = [f"{a}<br>(n={int(mech.loc[b, 'Months'])})" for a, b in states]
    f = go.Figure([go.Bar(name="WML (momentum)", x=xl, y=[mech.loc[b, "Mean WML %"] for _, b in states], marker_color=NAVY,
                          text=[f"{mech.loc[b, 'Mean WML %']:.1f}" for _, b in states], textposition="outside", cliponaxis=False),
                   go.Bar(name="HML Devil (value)", x=xl, y=[mech.loc[b, "Mean HML Devil %"] for _, b in states], marker_color=ORANGE,
                          text=[f"{mech.loc[b, 'Mean HML Devil %']:.1f}" for _, b in states], textposition="outside", cliponaxis=False)])
    f.add_hline(y=0, line_color="#9CA3AF", line_width=1)
    f = layout(f, 320); f.update_layout(barmode="group", hovermode="closest"); f.update_yaxes(title="Mean monthly return, %")
    chart(f, "mech")
with right:
    kpis([("Correlation in bear-market rebounds", f"{mech.loc['Bear-market rebounds (market up)', 'Corr(WML, HML Devil)']:.2f}", "Monthly, momentum vs value"),
          ("Mar–Sep 2009 rebound", f"+{D['val2009']['HML Devil %']:.0f}% vs {D['val2009']['WML %']:.0f}%", "Value vs momentum")], cols=1)
    src("Mechanism (consistent with, not proven): after a bear market, cheap stocks overlap with the high-beta losers that momentum is short. "
        "HML Devil marks book-to-price with current prices, which amplifies these moves; the Fama–French HML has the same sign.")

st.markdown("### Crash gating drives most of the gain")
left, right = st.columns([1.1, 1], gap="large")
vg = D["vgate"]; eff_g, eff_v = boot.loc["sel - mix"], boot.loc["sel - half"]
with left:
    ctitle("Net Sharpe, 1935–2023", "· two-by-two control: each effect compares two bars and holds the other choice fixed")
    rows_ = ["Half WML", "WML + value"]
    f = go.Figure([go.Bar(name="No gate", x=rows_, y=[raw.loc[RM["shalf"], "Sharpe"], raw.loc[RM["mix"], "Sharpe"]], marker_color=GREY,
                          text=[f"{raw.loc[RM['shalf'], 'Sharpe']:.2f}", f"{raw.loc[RM['mix'], 'Sharpe']:.2f}"], textposition="outside", cliponaxis=False),
                   go.Bar(name="M3-gated", x=rows_, y=[raw.loc[RM["half"], "Sharpe"], raw.loc[RM["combo"], "Sharpe"]], marker_color=[NAVY, ORANGE],
                          text=[f"{raw.loc[RM['half'], 'Sharpe']:.2f}", f"{raw.loc[RM['combo'], 'Sharpe']:.2f}"], textposition="outside", cliponaxis=False)])
    f = layout(f, 300); f.update_layout(barmode="group", hovermode="closest"); f.update_yaxes(title="Net Sharpe", range=[0, 1.2])
    chart(f, "gate2x2")
with right:
    html('<table class="cmp wrap"><tr><th>Effect</th><th>Difference</th><th>95% CI</th></tr>'
         f'<tr class="hl"><td>Gating<small>WML + value, gated vs not gated</small></td><td><b>+{eff_g.point:.2f}</b></td><td>{eff_g.lo95:.2f} to {eff_g.hi95:.2f}</td></tr>'
         f'<tr><td>Value<small>Both gated, with vs without value</small></td><td>+{eff_v.point:.2f}</td><td>{eff_v.lo95:.2f} to {eff_v.hi95:.2f}</td></tr>'
         + f'<tr><td>M3 gate vs market-variance gate<small>Both on WML + value</small></td><td>+{vg["M3 - variance gate"][0]:.2f}</td><td>{vg["M3 - variance gate"][1]:.2f} to {vg["M3 - variance gate"][2]:.2f}</td></tr></table>')
    kpis([("Managed WML + value, 50/50", f"{raw.loc[RM['mvalue'], 'Sharpe']:.2f}", "Highest of any rule, but post hoc: test it forward")], cols=1)
    src("Controls added after the formal comparison; intervals are not adjusted for the wider search. The effects do not add up. Report: Tables 7, 24–25.")

st.markdown("### What value costs: the Sharpe gain disappears near 3.4% borrow")
vgd = D["vgrid"]; base_half = raw.loc[RM["half"], "Sharpe"]
g44 = vgd[vgd["value turnover / month"] == 0.44].set_index("value borrow %")["Sharpe 1935-2023"]
slope = (g44.loc[3.0] - g44.loc[1.5]) / 1.5
breakeven_borrow = 1.5 + (base_half - g44.loc[1.5]) / slope
left, right = st.columns([1.5, 1], gap="large")
with left:
    ctitle("Net Sharpe of momentum + value by value borrow fee", "· 1935–2023, for the current 50/50 mix and sample")
    f = go.Figure()
    for tv, name, dash in [(0.44, "Base value turnover, 0.44 / month", "solid"), (0.88, "Doubled turnover, 0.88 / month", "dash")]:
        g = vgd[vgd["value turnover / month"] == tv]
        f.add_trace(go.Scatter(x=g["value borrow %"], y=g["Sharpe 1935-2023"], name=name, mode="lines+markers", line=dict(color=ORANGE, width=3, dash=dash)))
    f.add_hline(y=base_half, line_color=NAVY, line_dash="dot", annotation_text=f"Gated half WML, no value ({base_half:.2f})", annotation_position="bottom left",
                annotation_font_color=NAVY)
    f.add_vline(x=breakeven_borrow, line_color=GREY, line_dash="dot")
    f = layout(f, 320); f.update_layout(hovermode="closest"); f.update_xaxes(title="Value-sleeve borrow fee, % per year", ticksuffix="%"); f.update_yaxes(title="Net Sharpe")
    chart(f, "vborrow")
with right:
    dbl = g44.loc[1.5] - vgd[(vgd["value turnover / month"] == 0.88) & (vgd["value borrow %"] == 1.5)]["Sharpe 1935-2023"].iloc[0]
    kpis([("Borrow fee where value’s gain disappears", f"≈ {breakeven_borrow:.1f}%", "Value may still reduce tail losses above that fee"),
          ("Sharpe cost of doubling value turnover", f"−{dbl:.2f}", "At 1.5% borrow")], cols=1)
    src("Value-sleeve turnover and borrow are assumed: AQR publishes HML Devil as factor returns, without holdings. Occudo’s lending data decides this. Report: Figure 6, Table 21.")

# ================= C · VALIDATION =================
section("validation", "C · Validation", f"Managed WML beats static WML by {dm_static.point:.2f} net Sharpe",
        f"95% block-bootstrap interval {dm_static.lo95:.2f} to {dm_static.hi95:.2f}, 1935–2023 at 10 bp per dollar traded. "
        "Lead with the interval, not with certainty.")
left, right = st.columns([1.5, 1], gap="large")
with left:
    order = [("dm", MANAGED, NAVY), ("dd", "Daily DM2016", GREY), ("sel", COMBO, ORANGE), ("half", "Half WML, gated", GREY), ("mix", "WML + value, no gate", GREY), ("base", PLAIN, GREY)]
    b = boot.loc[[k for k, _, _ in order]]
    f = go.Figure(go.Scatter(x=b.point, y=[n for _, n, _ in order], mode="markers", marker=dict(size=14, color=[c for _, _, c in order]),
                             error_x=dict(type="data", symmetric=False, array=b.hi95 - b.point, arrayminus=b.point - b.lo95, color="#6B7280", thickness=2, width=6),
                             text=[f"{v:.2f}" for v in b.point], hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    f = layout(f, 320, legend=False); f.update_layout(hovermode="closest"); f.update_yaxes(autorange="reversed")
    f.update_xaxes(title="Net Sharpe with 95% interval, 1935–2023", showgrid=True, gridcolor="#EEF0F3")
    ctitle("Net Sharpe with 95% block-bootstrap interval", "· circular 21-day blocks, 2,000 draws")
    chart(f, "boot")
with right:
    lag = pd.read_csv(REP / "execution_lag_current.csv").set_index(["strategy", "sample"]).loc[(DM, "1935-2023")]
    kpis([("Difference, managed − static", f"+{dm_static.point:.2f}", f"95% CI {dm_static.lo95:.2f} to {dm_static.hi95:.2f}; no draw at or below zero"),
          ("One extra day of execution delay", f'{lag["base"]:.3f} → {lag["plus one day"]:.3f}', "Managed WML net Sharpe, 1935–2023, same cost ledger")], cols=1)
    src(f"One-sided p ≈ {D['dmvs']['p_one_sided_normal']:.4f}, which survives a Bonferroni correction for 100 trials. Holds at 10 bp; under the doubled historical cost "
        "schedule the edge disappears (below). Differences inside the top group are not significant. Report: Tables 24, 44.")

st.markdown("### Does the edge hold in recent windows? Positive, but not significant on its own")
bper = D["bper"]; lev = D["lev"]; spl = D["split"]
WIN = [("1935-2023", "1935–2023 (selection)"), ("2006-2026", "Mar 2006 – Mar 2026"), ("2016-2026", "2016 – Mar 2026"), ("2024-2026", "2024 – Mar 2026")]
left, right = st.columns([1.5, 1], gap="large")
with left:
    bb = pd.DataFrame([bper.loc[(k, "Managed WML - static WML")] for k, _ in WIN], index=[lab for _, lab in WIN])
    f = go.Figure(go.Scatter(x=bb.point, y=bb.index, mode="markers+text", marker=dict(size=14, color=[NAVY, GREY, GREY, GREY]),
                             error_x=dict(type="data", symmetric=False, array=bb.hi95 - bb.point, arrayminus=bb.point - bb.lo95, color="#6B7280", thickness=2, width=6),
                             text=[f"{v:+.2f}" for v in bb.point], textposition="top center", hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    f.add_vline(x=0, line_color=RED, line_dash="dot")
    f = layout(f, 320, legend=False); f.update_layout(hovermode="closest"); f.update_yaxes(range=[3.5, -0.8])
    f.update_xaxes(title="Managed minus static WML, net Sharpe (95% interval)", showgrid=True, gridcolor="#EEF0F3")
    ctitle("Managed minus static WML by window", "· same bootstrap: circular 21-day blocks, 2,000 draws, 10 bp")
    chart(f, "windows")
with right:
    kpis([("Where the edge comes from", f'{spl["gross_edge"]:.2f} → {spl["net_edge"]:.2f}', "Lead over static WML, gross → net Sharpe: timing, not lower costs"),
          ("Exposure capped at 1×, 1935–2023", f'{lev.loc["1935-2023", "uncapped"]:.2f} → {lev.loc["1935-2023", "capped_1x"]:.2f}',
           f'2006–2026: {lev.loc["2006-2026", "uncapped"]:.2f} → {lev.loc["2006-2026", "capped_1x"]:.2f}; no day above 1× since 2016')], cols=1)
takeaway(f"Within March 2006 – March 2026 alone, managed WML leads static WML by {bper.loc[('2006-2026', 'Managed WML - static WML'), 'point']:.2f} "
         f"(95% interval {bper.loc[('2006-2026', 'Managed WML - static WML'), 'lo95']:.2f} to {bper.loc[('2006-2026', 'Managed WML - static WML'), 'hi95']:.2f}): "
         "the same direction, but twenty years cannot separate a lead of this size from zero. The long sample carries the evidence; a dated forward record is the test that remains. "
         "Report: Tables 27, 45.")

st.markdown("### At modern costs managed WML stays ahead, but the recent lead alone is not significant")
tvc = D["tvc"]; lr = D["legreb"].loc[DM]
csp = pd.read_csv(REP / "cost_schedule_split.csv", index_col=0)
left, right = st.columns(2, gap="large")
with left:
    ctitle("Net Sharpe 1935–2023 by cost schedule", "· bp per dollar before 1975 / 1975–99 / from 2000")
    sch = [("Base 10 bp", "Flat 10 bp"), ("Historical schedule", "75 / 30 / 10"), ("High schedule (x2 pre-2000)", "150 / 60 / 20")]
    f = go.Figure([go.Bar(name=LABEL[n], x=[s[1] for s in sch], y=[tvc.loc[n, s[0]] for s in sch], marker_color=COLOR[LABEL[n]],
                          text=[f"{tvc.loc[n, s[0]]:.2f}" for s in sch], textposition="outside", cliponaxis=False) for n in [DM, SEL, BASE]])
    f.add_hline(y=0, line_color="#9CA3AF", line_width=1)
    f = layout(f, 320); f.update_layout(barmode="group", hovermode="closest"); f.update_yaxes(title="Net Sharpe")
    chart(f, "tvc")
with right:
    ctitle("Net Sharpe Mar 2006 – Mar 2026 by scenario")
    sc = [("base", "Base"), ("20 bp", "20 bp"), ("borrow x2", "Borrow ×2"), ("all adverse", "All adverse")]
    f = go.Figure([go.Bar(name=LABEL[n], x=[s[1] for s in sc], y=[sens.loc[n, s[0]] for s in sc], marker_color=COLOR[LABEL[n]],
                          text=[f"{sens.loc[n, s[0]]:.2f}" for s in sc], textposition="outside", cliponaxis=False) for n in [DM, SEL, BASE]])
    f = layout(f, 320); f.update_layout(barmode="group", hovermode="closest"); f.update_yaxes(title="Net Sharpe")
    chart(f, "scen")
takeaway(f"Managed WML’s net Sharpe was higher in 2006–2026, including under the adverse cost scenario ({sens.loc[DM, 'all adverse']:.2f} vs {sens.loc[SEL, 'all adverse']:.2f} for momentum + value "
         f"and {sens.loc[BASE, 'all adverse']:.2f} for static WML). At base costs, the 95% interval for its lead over static WML includes zero (Table 27). "
         f"Over 1935–2023 the edge depends on pre-1975 costs: under the doubled schedule managed WML loses money ({tvc.loc[DM, 'High schedule (x2 pre-2000)']:.2f}) "
         f"and ranks below static WML. Doubling only the pre-1975 cost (150/30/10 bp) is enough: the lead over static WML moves from "
         f"{csp.loc['Managed WML - static WML', '75/30/10 bp']:+.2f} to {csp.loc['Managed WML - static WML', '150/30/10 bp']:+.2f}. Main results exclude the daily rebalancing of the two legs; charging it lowers managed WML at 75/30/10 bp to "
         f"{lr['SR 75/30/10 bp +hi']:.2f}–{lr['SR 75/30/10 bp +lo']:.2f} (Table 46).")

st.markdown("#### Try it: reprice the stored positions under your own fees")
a, b_, c, d = st.columns(4)
fee = a.slider("Trading cost · bp per dollar traded", 0, 50, 10, 1)
lb = b_.slider("WML short-leg borrow · % per year", 0.0, 10.0, 1.5, .5)
vb = c.slider("Value short-leg borrow · % per year", 0.0, 10.0, 1.5, .1)
period = d.selectbox("Period", list(PERIODS), index=0)
pk = PERIODS[period]
res = {LABEL[n]: sharpe_from_model(pk, n, fee, lb / 100, .005, vb / 100) for n in [DM, SEL, BASE]}
g, m = st.columns([2.2, 1], gap="large")
with g:
    a0, z0 = {"1935-2023": ("1935-01", "2023-12"), "2006-2026": ("2006-03", "2026-03"), "2024-2026": ("2024-01", "2026-03")}[pk]
    # Actual monthly net returns at the report's fees, plus the monthly change in fees when the sliders move
    q = pd.DataFrame({LABEL[n]: D["monthly"][n] + monthly_under(n, fee, lb / 100, .005, vb / 100) - monthly_under(n, 10, .015, .005, .015)
                      for n in [DM, SEL, BASE]}).loc[a0:z0]
    w = (1 + q).cumprod()
    f = go.Figure([go.Scatter(x=pd.to_datetime(w.index), y=w[n], name=n, line=dict(color=COLOR[n], width=3 if n == MANAGED else 2.2)) for n in [MANAGED, COMBO, PLAIN]])
    f = layout(f, 300); f.update_yaxes(type="log" if pk == "1935-2023" else "linear", title="Growth of $1" + (" (log scale)" if pk == "1935-2023" else ""))
    chart(f, "sim")
with m:
    for n in [MANAGED, COMBO, PLAIN]:
        st.metric(f"{n} · net Sharpe", f"{res[n][0]:.2f}", f"{res[n][0] - sharpe_from_model(pk, {v: k for k, v in LABEL.items()}[n], 10, .015, .005, .015)[0]:+.2f} vs base",
                  delta_color="normal")
src("Positions held fixed; only fee assumptions change (winner-leg borrow 0.5% p.a. when exposure is negative). Net Sharpe is exact, computed from stored summary statistics of the "
    "daily cost components. The growth curve is the actual monthly net return at the report’s fees (the downloadable CSV); when you change a fee, "
    "the change in monthly fee charges is added to it, an approximation. Default settings reproduce the report.")

st.markdown("### Stability, capacity and what Occudo can use today")
left, right = st.columns(2, gap="large")
with left:
    jg = pd.read_csv(DATA / "J_gain_change.csv"); jg = jg[jg["Later period"] == "2016-2026"].set_index("Strategy")
    jj = jg.loc[["DM2016", "BS2015", "cdVol"]]
    xl = [f"{nm}<br>(p = {jj.loc[k, 'p-value']:.2f})" for k, nm in [("DM2016", "Daily DM2016"), ("BS2015", "BS2015"), ("cdVol", "Downside vol")]]
    f = go.Figure([go.Bar(name="1935–2015", x=xl, y=jj["Gain before"], marker_color=GREY, text=jj["Gain before"].round(2), textposition="outside", cliponaxis=False),
                   go.Bar(name="2016 – Mar 2026", x=xl, y=jj["Gain after"], marker_color=NAVY, text=jj["Gain after"].round(2), textposition="outside", cliponaxis=False)])
    f = layout(f, 300); f.update_layout(barmode="group", hovermode="closest"); f.update_yaxes(title="Sharpe minus vol-scaled WML")
    ctitle("The timing gain weakened after 2016", "· before costs; decline not statistically significant")
    chart(f, "decay")
    src("Only five rebound months since 2016; the break date is sensitive to 2009. Report: Figure 12.")
with right:
    rc = D["fs"]["recent"]
    rw = pd.DataFrame({MANAGED: rc["managed"], COMBO: rc["combo"], PLAIN: rc["static"]}, index=pd.to_datetime(rc["dates"]))
    f = go.Figure([go.Scatter(x=rw.index, y=rw[n], name=n, line=dict(color=COLOR[n], width=3 if n == MANAGED else 2.2)) for n in [MANAGED, COMBO, PLAIN]])
    f = layout(f, 300); f.update_yaxes(title="Growth of $1")
    ctitle("Growth of $1, net of costs", "· Jan 2024 – Mar 2026, weekly")
    chart(f, "recent")
    src(f"Net Sharpe: managed WML {h_recent.loc[DM, 'Sharpe net']:.2f}, momentum + value {h_recent.loc[SEL, 'Sharpe net']:.2f}, static WML {h_recent.loc[BASE, 'Sharpe net']:.2f}. "
        "A low-volatility rally; managed WML stayed positive. Observed during development, not a holdout, and includes the 2024 data-construction switch. Report: Figure 13.")

left, right = st.columns([1.4, 1], gap="large")
cc = D["capc"]
with left:
    ctitle(f"Approximate capacity: ${cap_lo:.0f}–{cap_hi:.0f} million", "· approximate net Sharpe of managed WML after modelled impact, 2006–2026")
    f = go.Figure([go.Bar(name=f"{dd}-day execution", x=[f"${int(a)}M" for a in cc[cc.days == dd].index],
                          y=cc[cc.days == dd]["approx net Sharpe"], marker_color=col, text=[f"{v:.2f}" for v in cc[cc.days == dd]["approx net Sharpe"]],
                          textposition="outside", cliponaxis=False) for dd, col in [(1, GREY), (5, NAVY)]])
    f.add_hline(y=h_live.loc[DM, "Sharpe net"], line_dash="dot", line_color=NAVY, annotation_text=f"Before impact {h_live.loc[DM, 'Sharpe net']:.2f}", annotation_position="top right")
    f = layout(f, 300); f.update_layout(barmode="group", hovermode="closest"); f.update_yaxes(title="Approximate net Sharpe", range=[0, .75])
    chart(f, "capcurve")
    src("Approximation: positions held fixed, assumed impact coefficient (η = 0.5), no delay cost; not a promise of achievable returns. Capacity is a tail criterion: "
        "the 95th-percentile month fully executed at 10% of daily volume. Occudo’s fills would calibrate the impact model. Report: Tables 42–43, Figure 11.")
with right:
    ctitle("What Occudo can use today", "· for research and forward simulation; nothing here has live fills")
    html('<table class="cmp wrap"><tr><th>Status</th><th>Component</th></tr>'
         '<tr><td><b>Validated for research</b></td><td>Research platform: CRSP rebuild, cost ledger, automated validation, documented reproduction</td></tr>'
         '<tr><td><b>Validated for research</b></td><td>Managed WML back-test: cost stress, capacity, delay test; costs are scenarios</td></tr>'
         '<tr><td><b>Validated for research</b></td><td>Dashboards: presentation and technical review; no raw data needed</td></tr>'
         '<tr><td>Prototype: test first</td><td>Value-diversified rules (momentum + value; managed WML + value): value costs assumed, capacity unknown</td></tr>'
         '<tr><td>Prototype: test first</td><td>Execution-cost model: impact coefficient not calibrated; delay cost not modelled</td></tr>'
         '<tr><td>Experimental</td><td>Crash-signal additions (news, macro, large-cap, crowding): no gain over market variance</td></tr>'
         '<tr><td>Experimental</td><td>Skew-t timing and turnover penalty: documented negative results</td></tr></table>')

# ================= D · FAILURES =================
section("failures", "D · Unsuccessful approaches and lessons", "Extra signals did not out-rank market variance",
        "Crash-month prediction in our tests; fast skew-t signals lost most of their edge to costs. Closed only for the designs, samples and costs tested.")
dl = D["delong"]
left, right = st.columns([1.5, 1], gap="large")
with left:
    sig = [("mkt_neg_share", "Negative-news share"), ("vix", "VIX level"), ("credit", "Credit spread"), ("lc_loser_share", "Mega-cap share of losers"), ("rate_chg", "Rising 10-year yield")]
    f = go.Figure([go.Bar(name="Added signal", y=[n for _, n in sig], x=[dl.loc[k, "AUC signal"] for k, _ in sig], orientation="h", marker_color=NAVY,
                          text=[f"{dl.loc[k, 'AUC signal']:.2f}" for k, _ in sig], textposition="outside", cliponaxis=False),
                   go.Bar(name="Market variance, same months", y=[n for _, n in sig], x=[dl.loc[k, "AUC market variance"] for k, _ in sig], orientation="h",
                          marker_color=GREY, text=[f"{dl.loc[k, 'AUC market variance']:.2f}" for k, _ in sig], textposition="outside", cliponaxis=False)])
    f.add_vline(x=.5, line_dash="dot", line_color=GREY)
    f = layout(f, 340); f.update_layout(barmode="group", hovermode="closest"); f.update_yaxes(autorange="reversed"); f.update_xaxes(range=[.3, .85], title="Crash-month AUC (0.5 = random)")
    ctitle("Crash-month AUC on the same months")
    chart(f, "auc")
    src(f"DeLong paired tests on the same months: no signal beats market variance; VIX matches it (p = {dl.loc['vix', 'DeLong p']:.2f}). Nominal tests, months treated as independent. "
        "Crash months: authors’ monthly series, our construction from 2024. This is about ranking crash months; M3 gating still traded slightly better than a variance-only gate. Report: Table 39.")
with right:
    mu = h_full.loc["skt: mu+risk"]
    f = go.Figure(go.Bar(x=["Gross", "Net of costs"], y=[mu["Sharpe gross"], mu["Sharpe net"]], marker_color=[GREY, NAVY],
                         text=[f"{mu['Sharpe gross']:.2f}", f"{mu['Sharpe net']:.2f}"], textposition="outside", cliponaxis=False, width=.5))
    f = layout(f, 300, legend=False); f.update_layout(hovermode="closest"); f.update_yaxes(title="Sharpe, 1935–2023", range=[0, 2])
    ctitle("Skew-t μ + risk", f"· {mu['Turnover x / yr']:.0f}× annual turnover erased two thirds of the gross Sharpe")
    chart(f, "skt")

st.markdown("### Three failures worth remembering")
cols = st.columns(3, gap="medium")
oos = pd.read_csv(DATA / "D_oos_performance.csv", index_col=0)
tc = pd.read_csv(DATA / "turnover_control.csv")
tce = tc[(tc.strategy == "DM2016 monthly") & (tc["sample"] == "evaluation 2016-2026")]
lam_ch = tc[(tc.strategy == "DM2016 monthly") & tc["chosen on design"]].lam.iloc[0]
cards = [("Skew-t timing", "Time-varying skewness forecasts crashes better than volatility",
          f"Gross Sharpe {mu['Sharpe gross']:.2f}, net {mu['Sharpe net']:.2f} at {mu['Turnover x / yr']:.0f}× turnover; {oos.loc['risk (baseline)', 'Sharpe']:.2f} in 2024–26",
          "Judge every signal net of costs"),
         ("News sentiment", "RavenPack news adds crash information beyond prices",
          f"AUC {dl.loc['mkt_neg_share', 'AUC signal']:.2f} vs {dl.loc['mkt_neg_share', 'AUC market variance']:.2f} for market variance on the same months",
          "Monthly news aggregates repeat market variance"),
         ("Turnover penalty", "Trading less saves more in costs than it loses in tracking",
          f"2016–26 net Sharpe fell from {tce[tce.lam == 0]['Sharpe net 10bp'].iloc[0]:.2f} to {tce[tce.lam == lam_ch]['Sharpe net 10bp'].iloc[0]:.2f}",
          "Momentum decays fast: track the target")]
for col, (t, hyp, what, lesson) in zip(cols, cards):
    with col, st.container(border=True):
        html(f'<div class="fh"><h4>{t}</h4><span class="tag">Not recommended</span></div>'
             f'<p class="fx"><b>Hypothesis.</b> {hyp}</p><p class="fx"><b>What happened.</b> {what}</p><div class="lesson"><b>Lesson:</b> {lesson}</div>')

left, right = st.columns(2, gap="large")
with left:
    ctitle("Some results are closed for now; some deserve a retest")
    html('<table class="cmp wrap"><tr><th>Not recommended for now</th><th>Worth a retest</th></tr>'
         '<tr><td>High-frequency skew-t timing</td><td>Crowding with positioning or lending data</td></tr>'
         '<tr><td>Turnover penalty at our cost levels</td><td>Mega-cap share of losers: 0.53 → 0.61, 1 of 22 tries</td></tr>'
         '<tr><td>Quintile instead of decile legs</td><td>Market-variance gate: nearly as good as M3</td></tr>'
         '<tr><td>Monthly news and macro aggregates</td><td>Untested: event-level news, international samples</td></tr></table>')
    html('<div class="note"><b>If we started again:</b> register candidates and a holdout first; compare turnover at equal risk; build the cost ledger before signals; '
         'ask Occudo for data in week one; automate validation from day one. <b>Most important:</b> the value candidate was added after its results were seen. Pre-register next time.</div>')
with right:
    ctitle("Three blockers remain open", "· Occudo’s data would resolve two; the third needs a dated forward record")
    html('<table class="cmp wrap"><tr><th>Blocker</th><th>Tried</th><th>Resolves it</th></tr>'
         '<tr><td><b>No value-sleeve holdings</b></td><td>Assumed turnover and borrow; boundary analysis</td><td>Value portfolio from CRSP and Compustat, or Occudo holdings</td></tr>'
         '<tr><td><b>No securities-lending data</b></td><td>Flat, size-tiered and stressed borrow scenarios</td><td>Fees, availability and recall history from Occudo</td></tr>'
         '<tr><td><b>No untouched holdout</b></td><td>Labelled 2024–26 as observed; walk-forward splits</td><td>Dated forward paper-trading record from Jan 2027</td></tr></table>')
    src("Not blockers, fixable next semester: pre-2006 turnover proxy, share-code universe, daily leg rebalancing in the ledger. Report: Table 13.")

# ================= E · NEXT SEMESTER =================
section("next", "E · Next semester", "Three projects, in priority order", "A forward record first, then the cost of value, then two mechanism tests.")
html('<table class="cmp wrap"><tr><th></th><th>P1 · Forward record</th><th>P2 · Value cost and capacity</th><th>P3 · Two mechanism tests</th></tr>'
     '<tr><td><b>Question</b></td><td>Does the back-test hold at the costs Occudo actually pays?</td><td>Can value-diversified rules be traded, and at what size?</td><td>Do mega-cap losers or event-level news predict crashes?</td></tr>'
     '<tr><td><b>Deliverable</b></td><td>Monthly ex-ante signal log from Jan 2027, with cost reconciliation</td><td>Stock-level value portfolio with measured turnover, borrow, capacity</td><td>Pre-registered tests on full CRSP and event RavenPack, net of costs</td></tr>'
     f'<tr><td><b>Evidence</b></td><td>Timing gain lower after 2016; selection partly retrospective</td><td>Value’s gain disappears near {breakeven_borrow:.1f}% borrow</td><td>Mega-cap lead 0.53 → 0.61; Occudo’s examples</td></tr></table>')
kpis([("Success by May 2027", "≥ 4", "months of dated forward record"), ("", "1", "capacity and cost range for value rules"),
      ("", "1", "decision: M3 gate or variance gate"), ("", "2", "information tests, nulls documented")])
left, right = st.columns([1.3, 1], gap="large")
with left:
    ctitle("Handoff: the next cohort can rebuild and validate our results", "· with authorized data")
    html('<table class="cmp"><tr><th>Material</th><th>Where</th><th>Status</th></tr>'
         '<tr><td>Data and access</td><td><code>data/README.md</code></td><td>Complete</td></tr>'
         '<tr><td>Code</td><td><code>src/</code>, <code>notebooks/01–11</code></td><td>Complete</td></tr>'
         '<tr><td>Rebuild and validate</td><td><code>run_all.py</code>, <code>validate_all.py</code></td><td>Automated</td></tr>'
         '<tr><td>Later studies</td><td><code>scripts/</code>, <code>docs/research/</code></td><td>Own scripts</td></tr>'
         '<tr><td>Assumptions</td><td><code>configs/</code>, <code>docs/project_map.md</code></td><td>Complete</td></tr>'
         '<tr><td>Dashboards</td><td><code>app/main.py</code></td><td>Ready</td></tr>'
         '<tr><td>Final report</td><td><code>reports/final_report/</code></td><td>Complete</td></tr></table>')
with right:
    ctitle("First three tasks")
    html('<ol class="method"><li>Run <code>validate_all.py --skip-pipeline</code></li><li>Open the dashboards; trace each figure with <code>docs/project_map.md</code></li>'
         '<li>Start the monthly ex-ante signal log for project 1</li></ol>')
    src("Needs: WRDS (CRSP, RavenPack, ideally Compustat), the AQR HML Devil file, Python 3.12. Licensed CRSP, RavenPack and Bloomberg data cannot be shared.")

# ================= F · CLOSING =================
html('<div class="sec" id="closing"></div>')
with st.container(key="ask"):
    html('<span class="kicker">F · Continuation proposal and closing</span>'
         '<div class="ask-title">Another semester tests the result at Occudo’s costs</div>'
         '<div class="ask-deck">The platform is built. One more semester, with Occudo’s lending and cost data and a dated forward record, tests the result at the costs Occudo actually faces.</div>'
         '<div class="asks">'
         '<div class="ask"><div class="n">01</div><b>Securities-lending data</b><span>Fees, availability and recall for both short legs.</span></div>'
         '<div class="ask"><div class="n">02</div><b>Target-fund profile</b><span>Use, AUM, volatility target, cost and loss tolerances.</span></div>'
         '<div class="ask"><div class="n">03</div><b>30-minute monthly review</b><span>Signals, execution assumptions, paper ledger.</span></div></div>')

# ================= BACKUP =================
st.markdown("### Backup for questions")
with st.expander("All unsuccessful approaches"):
    html('<table class="cmp wrap"><tr><th>Approach</th><th>Hypothesis</th><th>What happened</th><th>Lesson</th></tr>'
         '<tr><td>Skew-t timing</td><td>Skewness forecasts crashes better than volatility</td><td>Gross 1.69, net 0.56; 2024–26: −1.79, repair +0.52</td><td>Judge signals net of costs</td></tr>'
         '<tr><td>Combined crash model</td><td>Five predictors beat one</td><td>AUC 0.76 vs 0.79 for market variance</td><td>Add only proven increments</td></tr>'
         '<tr><td>News sentiment</td><td>News adds crash information</td><td>0.65 vs 0.74 on the same months</td><td>Monthly news repeats variance</td></tr>'
         '<tr><td>Macro, large caps</td><td>Occudo’s ideas: rates, mega caps</td><td>VIX = variance; others worse</td><td>One lead: mega-cap losers</td></tr>'
         '<tr><td>Crowding</td><td>Crowded momentum crashes more</td><td>AUC 0.47 and 0.65 vs 0.74</td><td>Public volume is a weak proxy</td></tr>'
         '<tr><td>Turnover penalty</td><td>Saves more cost than it loses</td><td>Net Sharpe 0.82 → 0.63, 2016–26</td><td>Track the target</td></tr></table>')
with st.expander(f"All {n_rules} candidates: net Sharpe, turnover and drawdown, three periods"):
    tabs = st.tabs(["1935–2023 (selection sample)", "Mar 2006 – Mar 2026", "Jan 2024 – Mar 2026 (observed)"])
    for tab, hh in zip(tabs, [h_full, h_live, h_recent]):
        with tab:
            st.dataframe(hh.rename(index=NICE).round(3), width="stretch")
    st.dataframe(table("I_summary.xlsx", "sensitivity_2006-2026").rename(index=NICE).round(3), width="stretch")
    st.caption("Cost sensitivity, Mar 2006 – Mar 2026: base, 20 bp, pre-2006 turnover ×1.5, borrow ×2, 1% financing, tradable hedges, all adverse.")
with st.expander("Daily leg rebalancing bound (Table 46)"):
    st.dataframe(D["legreb"].rename(index=NICE).round(3), width="stretch")
    st.caption("The ledger does not charge the daily reset of the two legs; the bounds charge it at the neutrality (lo) and full (hi) rates.")
with st.expander("Equal-risk and gating controls (Tables 5–7)"):
    st.dataframe(raw.round(3), width="stretch"); st.dataframe(risk.round(3), width="stretch"); st.dataframe(D["selrob"].round(3), width="stretch")
with st.expander("Robustness of the Daniel–Moskowitz rule"):
    st.dataframe(table("I_summary.xlsx", "robustness"), width="stretch")
    st.dataframe(table("G_summary.xlsx", "Borrow wipe-out fee"), width="stretch")
with st.expander("Methodology, definitions and data"):
    st.markdown(f"""**Static WML:** long past 12–2 month winners, short past losers (deciles); constant 1× exposure. **Managed WML:** Daniel–Moskowitz (2016) dynamic weight from forecast mean and variance, rebalanced monthly; set at the close and traded one day later.
**Momentum + value:** q/2 in WML and q/2 in the AQR HML Devil value factor; q = 1 normally and the Daniel–Moskowitz weight in months flagged by the M3 crash model. No factor hedge is traded.

**Net Sharpe:** mean daily net return over its standard deviation × √252. **Costs:** 10 bp per dollar traded plus borrow (WML short leg 1.5% p.a.; value short leg 1.5% p.a., value turnover assumed 0.44 a month). **Capacity:** liquidity-based approximation for momentum rules, not an investable guarantee. **AUC:** ability to rank crash months above other months (0.5 = random).

**Selection rule (as recorded):** adjusted p < 0.05 against static WML and no deeper drawdown; among rules not significantly different from the highest Sharpe (p > 0.10), the lowest turnover. The rule selected momentum + value; we recommend managed WML because turnover compared at equal risk reverses the ranking.

**Limitations:** 1935–2023 used for selection among {n_rules} rules; the value candidate was added after its results were seen. Managed WML's lead over static WML is not statistically significant within 2006–2026 alone. Jan 2024 – Mar 2026 is an observed extension, not a holdout; our construction for it correlates 0.72 with the French momentum deciles. Data end March 31, 2026.

**Data on this site:** monthly returns, summary statistics and result tables only. CRSP, RavenPack and Bloomberg inputs are licensed and are not included.""")
    st.download_button("Download monthly net returns, 15 rules (CSV)", (DATA / "monthly_net_returns.csv").read_bytes(), "p053_monthly_net_returns.csv", "text/csv")
st.caption("IEOR E4511 · Project p053 · Portfolio Hedging and Timing for Momentum Strategies · Sponsor: Occudo · Numbers follow the final report, December 2026.")
