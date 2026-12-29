"""
Dashboard: Procurement Timing Engine.

Run on your laptop (from the project folder):
  streamlit run dashboard.py

It reuses src/final_recommendation.py (the engine that passed the 70/70 test):
forecasts are made once per data file and cached; the buying rule re-runs
instantly whenever a setting changes. When data/prices_monthly.csv changes
(a new month added), everything is retrained on the new data automatically.
"""
import base64
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
import final_recommendation as engine   # noqa: E402

REPO_URL = "https://github.com/siva-prabaharan/commodity-procurement-engine"
GITHUB_REPO = "siva-prabaharan/commodity-procurement-engine"
GITHUB_PATH = "data/prices_monthly.csv"
PRICE_FILE = engine.PRICES_FILE

# Design tokens
INK, MUTED, LINE, PAPER = "#14213A", "#66707F", "#D9DFDC", "#F4F6F5"
PALM, PALM_SOFT, STEEL, STOP = "#2E6B47", "#CFE3D6", "#5B7FA6", "#B4472D"
FONT = "Archivo, system-ui, sans-serif"

st.set_page_config(page_title="Procurement Timing Engine", page_icon="🛢️", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp li {{ font-family: {FONT}; }}
[data-testid="stIconMaterial"] {{ font-family: "Material Symbols Rounded" !important; }}
.stApp {{ background: {PAPER}; color: {INK}; }}
#MainMenu, footer, [data-testid="stStatusWidget"] {{ visibility: hidden; }}
.block-container {{ padding-top: 1.6rem; max-width: 1180px; }}
[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {LINE}; }}
h1, h2, h3 {{ font-family: {FONT}; color: {INK}; letter-spacing: -0.01em; }}

.topbar {{ display: flex; justify-content: space-between; align-items: flex-end;
          border-bottom: 2px solid {INK}; padding-bottom: .6rem; margin-bottom: 1.4rem; }}
.topbar h1 {{ font-size: 1.7rem; font-weight: 800; margin: 0; padding: 0; }}
.topbar p {{ margin: .15rem 0 0; color: {MUTED}; font-size: .95rem; }}
.live {{ display: inline-flex; align-items: center; gap: .45rem; font-size: .85rem; color: {INK};
        border: 1px solid {LINE}; background: #fff; border-radius: 999px; padding: .3rem .75rem; white-space: nowrap; }}
.live i {{ width: 8px; height: 8px; border-radius: 50%; background: {PALM}; position: relative; }}
.live i::after {{ content: ""; position: absolute; inset: -4px; border-radius: 50%; border: 2px solid {PALM};
                 opacity: 0; animation: pulse 2.4s ease-out infinite; }}
.live.whatif i {{ background: #C08A1E; }} .live.whatif i::after {{ border-color: #C08A1E; }}
@keyframes pulse {{ 0% {{ transform: scale(.6); opacity: .8; }} 100% {{ transform: scale(1.8); opacity: 0; }} }}
@media (prefers-reduced-motion: reduce) {{ .live i::after {{ animation: none; }} }}

.decision {{ background: #fff; border: 1px solid {LINE}; border-left: 6px solid {PALM}; border-radius: 6px;
            padding: 1.3rem 1.5rem 1.4rem; }}
.cell {{ padding-top: 1rem !important; padding-bottom: 1rem !important; }}
.decision.hold {{ border-left-color: {STEEL}; }}
.decision .for {{ color: {MUTED}; font-size: .95rem; margin: 0; }}
.decision .verdict {{ font-size: 2.3rem; font-weight: 800; line-height: 1.1; margin: .25rem 0 .35rem; }}
.decision .why {{ color: {INK}; font-size: 1rem; margin: 0 0 1rem; max-width: 60ch; }}
.strip {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 4px; }}
.cell {{ border-radius: 3px; padding: .5rem .4rem; text-align: center; font-size: .85rem; font-weight: 600;
        border: 1px solid {LINE}; color: {MUTED}; background: #fff; transition: background .25s, color .25s; }}
.cell small {{ display: block; font-weight: 400; font-size: .72rem; margin-top: .1rem; }}
.cell.buy {{ background: {PALM}; border-color: {PALM}; color: #fff; }}
.cell.held {{ background: {PALM_SOFT}; border-color: {PALM_SOFT}; color: {PALM}; }}
.figs {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .8rem; margin: .8rem 0 1.4rem; }}
.fig {{ background: #fff; border: 1px solid {LINE}; border-radius: 6px; padding: .8rem 1rem; }}
.fig span {{ color: {MUTED}; font-size: .85rem; }}
.fig b {{ display: block; font-size: 1.55rem; font-weight: 700; font-variant-numeric: tabular-nums; }}
.fig em {{ font-style: normal; color: {MUTED}; font-size: .8rem; }}

.checks {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; background: #fff;
          border: 1px solid {LINE}; border-radius: 6px; overflow: hidden; }}
.checks th {{ text-align: right; font-weight: 600; color: {MUTED}; font-size: .85rem; padding: .6rem .9rem;
             border-bottom: 1px solid {LINE}; }}
.checks td {{ text-align: right; padding: .55rem .9rem; border-bottom: 1px solid #EEF1EF; }}
.checks th:first-child, .checks td:first-child {{ text-align: left; }}
.yes {{ color: {PALM}; font-weight: 700; }} .no {{ color: {STOP}; font-weight: 700; }}
.note {{ color: {MUTED}; font-size: .85rem; margin-top: .4rem; }}
.pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: .8rem; }}
.pair div {{ background: #fff; border: 1px solid {LINE}; border-radius: 6px; padding: 1rem 1.1rem; }}
.pair span {{ color: {MUTED}; font-size: .85rem; }}
.pair b {{ display: block; font-size: 1.35rem; margin: .15rem 0; }}
@media (max-width: 700px) {{ .figs {{ grid-template-columns: 1fr; }} .topbar {{ flex-direction: column; align-items: flex-start; gap: .6rem; }}
  .strip {{ grid-template-columns: repeat(3, 1fr); }} .pair {{ grid-template-columns: 1fr; }} }}
</style>
""", unsafe_allow_html=True)


# ---- Data and forecasts (slow part, cached per version of the price file) -----------
@st.cache_data(show_spinner="Training the model on the latest prices...")
def get_forecasts(file_version, extra_row=None):
    """file_version changes whenever the price file changes -> retrain.
    extra_row = (date, palm, crude, soybean) for a what-if month that is not saved."""
    prices = engine.load_prices(PRICE_FILE)
    if extra_row is not None:
        prices.loc[pd.Timestamp(extra_row[0])] = list(extra_row[1:])
    return prices, engine.make_forecasts(prices)


def secret(name):
    """A value from Streamlit secrets, or None if not set (e.g. on a laptop)."""
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def save_month(date, values):
    """Add one row to the price file: on GitHub if a token is set (permanent), and locally."""
    line = f"{date:%Y-%m-%d}," + ",".join(f"{v:g}" for v in values)
    token = secret("GITHUB_TOKEN")
    if token:
        import requests
        url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{GITHUB_PATH}"
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
        r = requests.get(url, headers=headers, timeout=20)
        r.raise_for_status()
        current = base64.b64decode(r.json()["content"]).decode()
        if f"{date:%Y-%m-%d}," in current:
            raise ValueError(f"{date:%B %Y} is already saved on GitHub.")
        updated = current.rstrip("\n") + "\n" + line + "\n"
        r = requests.put(url, headers=headers, timeout=20, json={
            "message": f"Add prices for {date:%B %Y} (via dashboard)",
            "content": base64.b64encode(updated.encode()).decode(), "sha": r.json()["sha"]})
        r.raise_for_status()
    PRICE_FILE.write_text(PRICE_FILE.read_text().rstrip("\n") + "\n" + line + "\n")


real_prices = engine.load_prices(PRICE_FILE)
latest = real_prices.index[-1]
next_month = latest + pd.DateOffset(months=1)
what_if = st.session_state.get("what_if")
if what_if is not None and pd.Timestamp(what_if[0]) != next_month:   # data changed since
    what_if = st.session_state["what_if"] = None
prices, forecasts = get_forecasts(PRICE_FILE.stat().st_mtime_ns, what_if)


# ---- Sidebar ----------------------------------------------------------------------
def _from_slider():
    st.session_state.cost_box = st.session_state.cost_slider


def _from_box():
    st.session_state.cost_slider = float(min(40.0, max(0.0, st.session_state.cost_box)))


st.session_state.setdefault("cost_slider", 10.0)
st.session_state.setdefault("cost_box", 10.0)

with st.sidebar:
    st.markdown("### Settings")
    commodity = st.radio("Commodity", engine.COMMODITIES, format_func=lambda c: engine.NAMES[c], horizontal=True)
    st.slider("Carrying cost, % a year", 0.0, 40.0, step=0.5, key="cost_slider", on_change=_from_slider,
              help="Storage, insurance, spoilage and the cost of money tied up in stock.")
    st.number_input("Exact value", 0.0, 40.0, step=0.1, key="cost_box", on_change=_from_box,
                    label_visibility="collapsed")
    stock = st.number_input("Stock already held, months", 0.0, 12.0, 0.0, step=0.5)

    st.divider()
    with st.expander(f"Add {next_month:%B %Y} prices", expanded=what_if is not None):
        st.caption(f"Enter {next_month:%B}'s average prices as soon as you have them. **Try it** shows the "
                   "result without saving. **Save** adds the month for good and retrains the model "
                   "(admin password).")
        last = real_prices.iloc[-1]
        new_vals = (
            st.number_input("Palm oil, $/tonne", min_value=0.0, value=float(last.palm_oil), step=1.0),
            st.number_input("Crude oil, $/barrel", min_value=0.0, value=float(last.crude_oil), step=0.1),
            st.number_input("Soybean oil, $/tonne", min_value=0.0, value=float(last.soybean_oil), step=1.0,
                            help="Not traded here, but the model uses it as a signal: palm and soybean "
                                 "oil substitute for each other, so their price gap helps predict palm oil."))
        changes = {n: v / last[n] - 1 for n, v in zip(["palm_oil", "crude_oil", "soybean_oil"], new_vals)}
        big = {n: ch for n, ch in changes.items() if abs(ch) > 0.5}
        valid = all(v > 0 for v in new_vals)
        if not valid:
            st.error("Prices must be above zero.")
        confirmed = True
        if big:
            st.warning(", ".join(f"{n.replace('_', ' ').capitalize()} {ch * 100:+.0f}%" for n, ch in big.items())
                       + f" vs {latest:%B}. Check for a typo.")
            confirmed = st.checkbox("These prices are correct")
        password = st.text_input("Admin password, needed to save", type="password")
        b1, b2 = st.columns(2)
        if b1.button("Try it", disabled=not (valid and confirmed), width="stretch",
                     help="See the result for these prices. Nothing is saved."):
            st.session_state["what_if"] = (next_month.strftime("%Y-%m-%d"), *new_vals)
            st.rerun()
        if b2.button("Save", type="primary", disabled=not (valid and confirmed), width="stretch"):
            admin = secret("ADMIN_PASSWORD")
            if not admin:
                st.error("Saving is off on this copy: no admin password is set.")
            elif password != admin:
                st.error("Wrong password. Nothing saved.")
            else:
                try:
                    save_month(next_month, new_vals)
                    st.session_state["what_if"] = None
                    st.session_state["saved_msg"] = f"Saved {next_month:%B %Y}. The model has retrained."
                    st.rerun()
                except Exception as e:
                    st.error(f"Not saved: {e}")
    st.caption("Historical prices: World Bank Pink Sheet, monthly averages.")

cost = st.session_state.cost_slider / 100
fc = forecasts[commodity]
rec = engine.recommend(fc, cost, stock)
cur, unit = engine.UNITS[commodity]
name = engine.NAMES[commodity]
data_month = fc["date"]
buy_month = data_month + pd.DateOffset(months=1)


def month(k, fmt="%b"):
    return (buy_month + pd.DateOffset(months=k)).strftime(fmt)


# ---- Header -------------------------------------------------------------------------
pill = (f'<span class="live whatif"><i></i>What-if: {next_month:%B %Y} prices not saved</span>' if what_if
        else f'<span class="live"><i></i>Prices to {data_month:%B %Y}</span>')
st.markdown(f"""<div class="topbar"><div><h1>Procurement Timing Engine</h1>
<p>How much palm oil and crude oil to buy this month, and how much to stock ahead.</p></div>{pill}</div>""",
            unsafe_allow_html=True)

if st.session_state.get("saved_msg"):
    st.success(st.session_state.pop("saved_msg"))
if what_if is not None:
    w1, w2 = st.columns([5, 1])
    w1.info(f"Showing a what-if for {next_month:%B %Y}: palm oil {what_if[1]:,.0f}, crude oil {what_if[2]:,.1f}, "
            f"soybean oil {what_if[3]:,.0f}.")
    if w2.button("Back to real data", width="stretch"):
        st.session_state["what_if"] = None
        st.rerun()

# ---- Decision -----------------------------------------------------------------------
ahead = rec["cover"] - 1
held = min(stock, rec["cover"])
if rec["buy"] <= 0:
    verdict = "No purchase needed"
    why = f"Stock on hand already covers the {rec['cover']} month(s) worth holding."
elif ahead == 0:
    verdict = f"Buy {rec['buy']:g} month of stock"
    why = f"Buy {month(0, '%B')}'s need only. Next month's expected rise doesn't cover the storage cost."
else:
    verdict = f"Buy {rec['buy']:g} months of stock"
    why = (f"Prices are expected to rise faster than storage costs through {month(ahead, '%B %Y')}, "
           f"so stocking up now is cheaper.")
cells = ""
for k in range(6):
    state = "held" if k < held else ("buy" if k < rec["cover"] else "")
    tag = "in stock" if state == "held" else ("buy now" if state == "buy" else "later")
    cells += f'<div class="cell {state}">{month(k)}<small>{tag}</small></div>'

st.markdown(f"""<div class="decision {'hold' if ahead == 0 else ''}">
<p class="for">{name}, purchase in {buy_month:%B %Y}, carrying cost {cost * 100:g}% a year</p>
<div class="verdict">{verdict}</div><p class="why">{why}</p>
<div class="strip">{cells}</div></div>""", unsafe_allow_html=True)
change = (rec["buy_price"] / fc["price"] - 1) * 100
saving = (f"<b>${rec['expected_saving']:,.2f}</b><em>per {unit} of monthly need</em>" if ahead
          else "<b>None</b><em>no buying ahead this month</em>")
st.markdown(f"""<div class="figs">
<div class="fig"><span>Latest price, {data_month:%B}</span><b>${fc['price']:,.1f}</b><em>per {unit}</em></div>
<div class="fig"><span>Expected price, {buy_month:%B}</span><b>${rec['buy_price']:,.1f}</b>
<em>{change:+.1f}% vs {data_month:%B}</em></div>
<div class="fig"><span>Expected saving from stocking up</span>{saving}</div></div>""", unsafe_allow_html=True)

# ---- Chart --------------------------------------------------------------------------
st.markdown(f"#### Price and 6-month forecast, $ per {unit}")
hist = prices[commodity].loc[data_month - pd.DateOffset(months=36):data_month]
months = [data_month + pd.DateOffset(months=k) for k in range(7)]
band = {i: np.r_[fc["price"], fc["price"] * np.exp(engine.fill_months(*(fc["q"][h][i] for h in (1, 3, 6))))]
        for i in range(3)}
fig = go.Figure()
fig.add_trace(go.Scatter(x=months, y=band[2], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
fig.add_trace(go.Scatter(x=months, y=band[0], mode="lines", fill="tonexty", fillcolor="rgba(91,127,166,0.16)",
                         line=dict(width=0), name="Likely range", hoverinfo="skip"))
fig.add_trace(go.Scatter(x=hist.index, y=hist.values, mode="lines", name="Actual", line=dict(color=INK, width=2),
                         hovertemplate="%{y:,.1f}<extra>Actual</extra>"))
fig.add_trace(go.Scatter(x=months, y=band[1], mode="lines", name="Forecast", line=dict(color=STEEL, width=2, dash="dash"),
                         customdata=np.c_[band[0], band[2]],
                         hovertemplate="%{y:,.1f} (range %{customdata[0]:,.0f} to %{customdata[1]:,.0f})"
                                       "<extra>Forecast</extra>"))
bought = months[1:1 + rec["cover"]]
fig.add_trace(go.Scatter(x=bought, y=band[1][1:1 + rec["cover"]], mode="markers", name="Covered by this purchase",
                         marker=dict(color=PALM, size=10, line=dict(color="white", width=2)), hoverinfo="skip"))
fig.add_vline(x=data_month, line=dict(color=LINE, width=1))
fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                  font=dict(family=FONT, color=INK, size=13),
                  legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
                  yaxis=dict(gridcolor=LINE, zeroline=False, tickformat=",.0f"),
                  xaxis=dict(showgrid=False, hoverformat="%b %Y"))
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ---- Details ------------------------------------------------------------------------
t1, t2 = st.tabs(["Month by month", "Both commodities"])
with t1:
    rows = "".join(
        f"<tr><td>{month(t['month_ahead'], '%B %Y')}</td><td>${t['expected_price']:,.1f}</td>"
        f"<td>{t['expected_rise'] * 100:+.2f}%</td><td>{t['storage_cost'] * 100:.2f}%</td>"
        f"<td>{'+' if t['net_saving_per_unit'] >= 0 else '−'}${abs(t['net_saving_per_unit']):,.2f}</td>"
        f"<td class=\"{'yes' if t['buy_now'] else 'no'}\">{'Buy now' if t['buy_now'] else 'Wait'}</td></tr>"
        for t in rec["table"])
    st.markdown(f"""<table class="checks"><tr><th>Month</th><th>Expected price</th>
<th>Rise vs {buy_month:%B}</th><th>Storage cost</th><th>Net per {unit}</th><th>Decision</th></tr>{rows}</table>
<p class="note">A month is bought now only if its price rise beats the cost of storing it. Checking stops at the
first "Wait". Maximum 6 months.</p>""", unsafe_allow_html=True)
with t2:
    boxes = ""
    for c in engine.COMMODITIES:
        r = engine.recommend(forecasts[c], cost, stock)
        u = engine.UNITS[c][1]
        sub = f"${r['expected_saving']:,.2f} expected saving per {u}" if r["cover"] > 1 else "No buying ahead"
        boxes += (f"<div><span>{engine.NAMES[c]}</span><b>Hold {r['cover']} month{'s' if r['cover'] > 1 else ''}"
                  f"</b><span>{sub}</span></div>")
    st.markdown(f'<div class="pair">{boxes}</div><p class="note">Same settings for both: carrying cost '
                f'{cost * 100:g}%, stock held {stock:g} months.</p>', unsafe_allow_html=True)
st.markdown(f'<p class="note" style="margin-top:1.6rem">Tested on 2010 to 2026 prices with realistic timing. '
            f'<a href="{REPO_URL}">Full method and results on GitHub</a></p>', unsafe_allow_html=True)
