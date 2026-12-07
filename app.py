import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.optimize import linprog

st.set_page_config(page_title="Biorefinery Pathway Optimizer", page_icon="🌾", layout="wide",
                   initial_sidebar_state="auto")

                                                                       
               
                                                                       
INK, MUTED, CANVAS, LINE = "#14281D", "#5B6B60", "#F5F8F2", "#DCE5D6"
LEAF, STRAW, TEAL, LOSS = "#1F6F4A", "#D9A21B", "#0E7C86", "#B5523B"
PATH_COLOR = {
    "Pelletization": "#C98A12",
    "Combustion for power": "#CF4B2C",
    "Anaerobic digestion (CBG)": "#2F8F6B",
    "Slow pyrolysis (biochar)": "#46433E",
    "Cellulosic ethanol (2G)": "#3A6EA5",
}
SHORT = {
    "Pelletization": "Pellets",
    "Combustion for power": "Power",
    "Anaerobic digestion (CBG)": "Biogas (CBG)",
    "Slow pyrolysis (biochar)": "Biochar",
    "Cellulosic ethanol (2G)": "Ethanol",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=DM+Sans:wght@400;500;700&display=swap');
:root { --ink:#14281D; --muted:#5B6B60; --canvas:#F5F8F2; --line:#DCE5D6; --leaf:#1F6F4A; --straw:#D9A21B; --teal:#0E7C86; }
html, body, .stApp, p, label, li, input, textarea, button, [data-baseweb="select"] div, .stMarkdown, .stCaption {
  font-family: 'DM Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
h1, h2, h3, h4, [data-testid="stMetricValue"], .hero-name, .brand, .fig b, .page-title {
  font-family: 'Bricolage Grotesque', 'DM Sans', system-ui, sans-serif !important;
  letter-spacing: -0.01em;
}
.stApp { background: var(--canvas); color: var(--ink); }
.block-container { max-width: 1180px; padding-top: 1.6rem; padding-bottom: 4rem; }
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }

/* sidebar */
[data-testid="stSidebar"] { background: #EBF1E6; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
.brand { font-size: 1.05rem; font-weight: 700; color: var(--leaf); margin: 0 0 .2rem 0; }
.brand-sub { color: var(--muted); font-size: .82rem; margin: 0 0 1.1rem 0; line-height: 1.35; }
.sb-h { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: .98rem; color: var(--ink);
        margin: 1.1rem 0 .25rem 0; padding-bottom: .25rem; border-bottom: 1px solid var(--line); }
[data-testid="stSidebar"] label p { font-size: .86rem; font-weight: 500; color: var(--ink); }

/* page header */
.page-title { font-size: clamp(1.7rem, 3.2vw, 2.5rem); font-weight: 700; line-height: 1.12; margin: .2rem 0 .5rem 0; color: var(--ink); max-width: 26ch; }
.page-sub { color: var(--muted); font-size: 1.02rem; line-height: 1.5; max-width: 62ch; margin: 0 0 1.4rem 0; }

/* hero result */
.hero { display: flex; flex-wrap: wrap; gap: 1.6rem 2.4rem; align-items: center; justify-content: space-between;
        background: var(--ink); color: #F3F7EF; border-radius: 18px; padding: 1.7rem 2rem; margin-bottom: 1.6rem; }
.hero-k { color: #B9CBB9; font-size: .92rem; margin-bottom: .25rem; }
.hero-name { font-size: clamp(1.8rem, 3.4vw, 2.7rem); font-weight: 700; line-height: 1.05; }
.hero-why { color: #CFE0CF; margin-top: .55rem; font-size: .98rem; max-width: 44ch; line-height: 1.45; }
.hero-figs { display: flex; flex-wrap: wrap; gap: 1.2rem 2.2rem; }
.fig b { display: block; font-size: 1.65rem; font-weight: 700; color: #FFFFFF; line-height: 1.15; }
.fig span { color: #B9CBB9; font-size: .85rem; }
.fig.gold b { color: #F0C45A; } .fig.teal b { color: #6FD0D8; }

/* ranked list */
.rank { margin: .2rem 0 1rem 0; }
.rk-row { display: grid; grid-template-columns: 1.6rem 1fr; gap: .2rem .7rem; padding: .8rem 0; border-bottom: 1px solid var(--line); }
.rk-row:last-child { border-bottom: none; }
.rk-n { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; color: var(--muted); font-size: 1.1rem; }
.rk-row.best .rk-n { color: var(--leaf); }
.rk-name { font-weight: 700; display: flex; align-items: center; flex-wrap: wrap; gap: .3rem .5rem; }
.dot { width: .72rem; height: .72rem; border-radius: 50%; display: inline-block; flex: none; }
.rk-goal { color: var(--muted); font-size: .82rem; font-weight: 400; margin-left: .2rem; }
.rk-bar { height: 6px; background: #E2EAD9; border-radius: 4px; margin: .45rem 0 .35rem 0; overflow: hidden; }
.rk-bar i { display: block; height: 100%; border-radius: 4px; }
.rk-fig { color: var(--muted); font-size: .86rem; }
.rk-fig b { color: var(--ink); font-weight: 500; }

/* section titles inside tabs */
.sec { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.25rem; margin: 1.8rem 0 .15rem 0; color: var(--ink); }
.sec-sub { color: var(--muted); font-size: .95rem; margin: 0 0 .7rem 0; max-width: 70ch; }

/* tabs */
button[data-baseweb="tab"] { font-size: 1rem; font-weight: 500; padding: .7rem 1.1rem; }
button[data-baseweb="tab"][aria-selected="true"] { font-weight: 700; color: var(--ink); }
[data-baseweb="tab-highlight"] { background-color: var(--leaf) !important; height: 3px; }
[data-baseweb="tab-border"] { background-color: var(--line); }

/* metrics, expanders, buttons */
[data-testid="stMetric"] { background: transparent; padding: .2rem 0; }
[data-testid="stMetricLabel"] p { color: var(--muted); font-size: .88rem; }
[data-testid="stMetricValue"] { font-size: 1.9rem; font-weight: 700; color: var(--ink); }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: #FFFFFF; }
[data-testid="stExpander"] summary p { font-weight: 500; }
.stDownloadButton button { border-radius: 10px; border: 1px solid var(--leaf); color: var(--leaf); background: #FFFFFF; font-weight: 500; }
.stDownloadButton button:hover { background: var(--leaf); color: #FFFFFF; border-color: var(--leaf); }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
div[data-baseweb="radio"] label { font-weight: 500; }
.note { color: var(--muted); font-size: .88rem; line-height: 1.5; }
@media (max-width: 640px) { .hero { padding: 1.2rem; } .fig b { font-size: 1.35rem; } }
/* ---- premium polish ---- */
html { scroll-behavior: smooth; }
.hero, .rk-row, .stat, .fig b, [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
.hero { animation: rise .6s cubic-bezier(.2,.7,.2,1) both; box-shadow: 0 24px 48px -28px rgba(20,40,29,.6); }
.hero-k::before { content: ""; display: inline-block; width: 22px; height: 3px; border-radius: 2px; background: var(--straw);
                  margin-right: .6rem; vertical-align: middle; }
.card { background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px; padding: .3rem 1.3rem;
        box-shadow: 0 1px 2px rgba(20,40,29,.04), 0 14px 30px -20px rgba(20,40,29,.25); }
.rk-row { transition: background .2s ease; border-radius: 10px; padding-left: .5rem; padding-right: .5rem; animation: rise .5s ease both; }
.rk-row:nth-child(2) { animation-delay: .05s; } .rk-row:nth-child(3) { animation-delay: .1s; }
.rk-row:nth-child(4) { animation-delay: .15s; } .rk-row:nth-child(5) { animation-delay: .2s; }
.rk-row:hover { background: #F4F8F0; }
.pill { white-space: nowrap; display: inline-block; font-size: .72rem; font-weight: 500; color: var(--muted); border: 1px solid var(--line);
        border-radius: 999px; padding: .04rem .55rem; margin-left: .4rem; background: #FFFFFF; }
.pill.best { color: #FFFFFF; background: var(--leaf); border-color: var(--leaf); }
.rk-bar { height: 7px; }
[data-testid="stPlotlyChart"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px; padding: .6rem .6rem .2rem .6rem;
        box-shadow: 0 1px 2px rgba(20,40,29,.04), 0 14px 30px -20px rgba(20,40,29,.25); }
.stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; margin: .6rem 0 .8rem 0; }
.stat { background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px; padding: 1rem 1.2rem; animation: rise .5s ease both;
        box-shadow: 0 1px 2px rgba(20,40,29,.04); }
.stat b { display: block; font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.7rem; font-weight: 700; line-height: 1.15; color: var(--ink); }
.stat span { color: var(--muted); font-size: .85rem; }
.stat.gold b { color: #9A6F00; } .stat.teal b { color: #0A6A73; }
.brand-row { display: flex; align-items: center; gap: .6rem; margin-bottom: .3rem; }
.brand-row .brand { margin: 0; }
.foot { color: var(--muted); font-size: .82rem; margin-top: 2.2rem; padding-top: 1rem; border-top: 1px solid var(--line); }
/* route picker as pills */
div[role="radiogroup"] { gap: .5rem; flex-wrap: wrap; }
div[role="radiogroup"] label { background: #FFFFFF; border: 1px solid var(--line); border-radius: 999px; padding: .3rem 1rem; cursor: pointer;
                               transition: border-color .15s ease, background .15s ease; }
div[role="radiogroup"] label:hover { border-color: var(--leaf); }
[data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stRadioOption"][data-selected="true"] { background: var(--ink) !important; border-color: var(--ink) !important; }
[data-testid="stRadioOption"][data-selected="true"] p { color: #FFFFFF !important; }
/* inputs */
[data-testid="stSidebar"] [data-baseweb="input"] > div, [data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: #FFFFFF; border: 1px solid var(--line); border-radius: 10px; }
[data-testid="stSidebar"] [data-baseweb="input"]:focus-within > div, [data-testid="stSidebar"] [data-baseweb="select"]:focus-within > div {
  border-color: var(--leaf); }
[data-testid="stSidebar"] [data-testid="stExpander"] { background: #FFFFFF; }
@media (max-width: 640px) { .stats { grid-template-columns: 1fr; } }


/* ================= bolder premium layer ================= */
.stApp { background:
  radial-gradient(900px 520px at 88% -8%, #DFEBD5 0%, rgba(223,235,213,0) 62%),
  radial-gradient(760px 460px at -4% 34%, #F2EBD3 0%, rgba(242,235,211,0) 58%),
  #F5F8F2; }
.page-title { font-size: clamp(2.1rem, 4.2vw, 3.3rem); max-width: 25ch; letter-spacing: -0.025em; }
.page-sub { font-size: 1.08rem; }
.chips { display: flex; flex-wrap: wrap; gap: .5rem; margin: -.5rem 0 1.5rem 0; }
.chip { background: #FFFFFF; border: 1px solid var(--line); border-radius: 999px; padding: .28rem .85rem; font-size: .85rem; color: var(--ink);
        box-shadow: 0 1px 2px rgba(20,40,29,.04); }
.chip b { font-weight: 700; }

/* hero */
.hero { padding: 2.3rem 2.6rem; border-radius: 22px;
        background: linear-gradient(135deg, #14281D 0%, #10231A 55%, #0C1B13 100%);
        box-shadow: 0 30px 60px -30px rgba(12,27,19,.75), inset 0 1px 0 rgba(255,255,255,.06); }
.hero-name { font-size: clamp(2.3rem, 5vw, 3.7rem); letter-spacing: -0.03em; }
.hero-why { font-size: 1.02rem; }
.hero-lead { display: inline-block; margin-top: 1rem; background: rgba(217,162,27,.14); color: #F0C45A; border: 1px solid rgba(217,162,27,.4);
             border-radius: 999px; padding: .32rem .9rem; font-size: .88rem; }
.fig b { font-size: 2.05rem; }
.fig span { font-size: .88rem; }
.hero-figs { gap: 1.4rem 2.8rem; }

/* tabs as a segmented control */
[data-baseweb="tab-list"] { background: #E4ECDD; border-radius: 999px; padding: 5px; gap: 4px; width: fit-content; border: none; }
button[data-baseweb="tab"] { border-radius: 999px; padding: .5rem 1.4rem; background: transparent; color: var(--muted); }
button[data-baseweb="tab"][aria-selected="true"] { background: #FFFFFF; color: var(--ink); box-shadow: 0 1px 3px rgba(20,40,29,.18); }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }
[data-testid="stTabs"] > div > div[role="tabpanel"], div[role="tabpanel"] { padding-top: 1.4rem; }

/* section titles and cards */
.sec { font-size: 1.45rem; letter-spacing: -0.015em; }
.card, [data-testid="stPlotlyChart"], .stat { box-shadow: 0 2px 4px rgba(20,40,29,.05), 0 26px 44px -26px rgba(20,40,29,.32); }
.rk-n { font-size: 1.3rem; }
.rk-name { font-size: 1.02rem; }

/* dark sidebar */
[data-testid="stSidebar"] { background: #0F2218; border-right: none; }
[data-testid="stSidebar"] label p, [data-testid="stSidebar"] .stMarkdown p, [data-testid="stSidebar"] p { color: #D6E4D6; }
.brand { color: #FFFFFF; } .brand-sub { color: #9DB59F; }
.sb-h { color: #FFFFFF; border-bottom: 1px solid #2A4634; }
[data-testid="stSidebar"] [data-baseweb="input"] > div, [data-testid="stSidebar"] [data-baseweb="select"] > div, [data-testid="stSidebar"] [data-baseweb="base-input"] {
  background: #17301F !important; border: 1px solid #2B4A38 !important; border-radius: 10px; }
[data-testid="stSidebar"] input, [data-testid="stSidebar"] [data-baseweb="select"] div { color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF; }
[data-testid="stSidebar"] [data-baseweb="input"]:focus-within > div, [data-testid="stSidebar"] [data-baseweb="select"]:focus-within > div { border-color: #D9A21B !important; }
[data-testid="stSidebar"] button { color: #D6E4D6; }
[data-testid="stSidebar"] [data-testid="stExpander"] { background: #14291D; border: 1px solid #2B4A38; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary p { color: #FFFFFF; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary svg { color: #9DB59F; }
[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg, [data-testid="stSidebarCollapseButton"] svg { color: #9DB59F; }
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"], [data-testid="stSidebar"] [data-testid="stTickBarMin"], [data-testid="stSidebar"] [data-testid="stTickBarMax"] { color: #F0C45A; }
[data-testid="stSidebar"] [data-baseweb="tag"] { background: #1F6F4A; }
[data-testid="stSidebar"] [data-baseweb="tag"] span { color: #FFFFFF; }

/* ---- selectors for the newer Streamlit widgets (react-aria) ---- */
[role="tablist"] { background: #E4ECDD; border-radius: 999px; padding: 5px; gap: 4px; width: fit-content; border: none !important; box-shadow: none; }
[data-testid="stTab"] { border-radius: 999px; padding: .5rem 1.4rem; background: transparent; color: var(--muted); cursor: pointer; transition: background .2s ease; }
[data-testid="stTab"] p { color: inherit; font-weight: 500; font-size: 1rem; }
[data-testid="stTab"][data-selected="true"] { background: #FFFFFF; color: var(--ink); box-shadow: 0 1px 3px rgba(20,40,29,.18); }
[data-testid="stTab"][data-selected="true"] p { font-weight: 700; }
[data-testid="stTab"] > div[data-rac] { display: none !important; }
[data-testid="stTabs"] [data-orientation="horizontal"] { border-bottom: none !important; }
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"],
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"],
[data-testid="stSidebar"] [data-testid="stMultiSelect"] [role="group"],
[data-testid="stSidebar"] [data-testid="stMultiSelect"] > div > div {
  background: #17301F !important; border: 1px solid #2B4A38 !important; border-radius: 10px !important; }
[data-testid="stSidebar"] input { color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF; caret-color: #F0C45A; }
[data-testid="stSidebar"] [data-testid="stNumberInputStepDown"], [data-testid="stSidebar"] [data-testid="stNumberInputStepUp"] { color: #D6E4D6; background: transparent; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg, [data-testid="stSidebar"] [data-testid="stMultiSelect"] svg { color: #9DB59F; fill: #9DB59F; }
[data-testid="stSidebar"] [data-testid="stExpander"] svg { color: #9DB59F; fill: #9DB59F; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary, [data-testid="stSidebar"] [data-testid="stExpander"] details > summary { color: #FFFFFF; background: transparent; }
[data-testid="stSidebar"] [data-testid="stExpander"] details { border: none; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] div, [data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] * { color: #FFFFFF; }

/* ---- sidebar arrow, checklist, touch ---- */
[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"] span,
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] { color: #E9F2E4 !important; }
[data-testid="stSidebarCollapseButton"] button:hover span { color: #F0C45A !important; }
.chk-label { font-size: .875rem; font-weight: 400; color: #D6E4D6; margin: .7rem 0 .25rem 0; }
[data-testid="stSidebar"] [data-testid="stCheckbox"] { margin-bottom: .1rem; }
[data-testid="stSidebar"] [data-testid="stCheckbox"] label > div:first-of-type {
  border: 1.5px solid #7B9A83; background: transparent; border-radius: 6px; }
[data-testid="stSidebar"] [data-testid="stCheckbox"][data-selected="true"] label > div:first-of-type { background: #D9A21B; border-color: #D9A21B; }
[data-testid="stSidebar"] [data-testid="stCheckbox"][data-selected="true"] label > div:first-of-type svg { stroke: #14281D; fill: none; }
[data-testid="stSidebar"] [data-testid="stCheckbox"] p { color: #F1F6EE; font-size: .95rem; }
[data-testid="stPlotlyChart"], [data-testid="stPlotlyChart"] * { touch-action: pan-y !important; }
.js-plotly-plot .plotly .cursor-crosshair, .js-plotly-plot .plotly .nsewdrag { cursor: default !important; }

/* ---- let the page scroll when a finger starts on a chart ---- */
[data-testid="stElementContainer"]:has([data-testid="stPlotlyChart"]) { overflow: visible !important; }
[data-testid="stPlotlyChart"] { box-sizing: border-box; }
@media (max-width: 640px) { .hero { padding: 1.4rem; } .fig b { font-size: 1.5rem; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False, "showTips": False}


def style_fig(fig, height=360, margin=None):
    fig.update_layout(
        template="plotly_white", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, system-ui, sans-serif", size=13, color=INK),
        margin=margin or dict(l=10, r=10, t=40, b=10),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font_size=13, font_family="DM Sans, system-ui, sans-serif"),
        title_font=dict(family="Bricolage Grotesque, DM Sans, sans-serif", size=17, color=INK),
    )
    fig.update_layout(dragmode=False)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    try:
        fig.update_layout(barcornerradius=6)
    except Exception:
        pass
    fig.update_xaxes(gridcolor="#E7EDE2", zerolinecolor="#9DB09F", linecolor=LINE)
    fig.update_yaxes(gridcolor="#E7EDE2", zerolinecolor="#9DB09F", linecolor=LINE)
    return fig


def money(v):
    sign = "-" if v < 0 else ""
    a = abs(v)
    if a >= 1e7:
        return f"{sign}₹{a / 1e7:,.2f} crore"
    if a >= 1e5:
        return f"{sign}₹{a / 1e5:,.1f} lakh"
    return f"{sign}₹{a:,.0f}"


def neg(v):
    return "₹0" if abs(v) < 0.5 else f"-₹{abs(v):,.0f}"


def out_amount(unit, amount):
    if unit == "kWh":
        return f"{amount / 1000:,.0f} MWh"
    if unit == "kg":
        return f"{amount / 1000:,.0f} t"
    if unit == "L":
        return f"{amount / 1000:,.0f} kL"
    return f"{amount:,.0f} t"




                                                                       
                                                                       
                                                                                    
                                              
                                                                       
KCAL_PER_MJ = 238.85

FEEDSTOCKS = {
    "Rice straw": dict(
        hhv=14.6,                                                                      
        c_frac=0.392,
        biochar_yield=0.38,                                                       
        ret_c=0.45,                                                                                      
        etoh_l=143.0,                                                                        
        cbg_kg=105.0,                                                                                       
        power_capex_mw=7.44e7,                                                            
    ),
    "Sugarcane bagasse": dict(
        hhv=17.9,                                          
        c_frac=0.425,
        biochar_yield=0.25,                                                          
        ret_c=0.441,
        etoh_l=135.0,
        cbg_kg=None,                             
        power_capex_mw=6.38e7,                                                                 
    ),
    "Wheat straw": dict(
        hhv=18.0,
        c_frac=0.406,
        biochar_yield=0.323,
        ret_c=0.528,
        etoh_l=143.0,
        cbg_kg=None,
        power_capex_mw=6.38e7,
    ),
    "Maize stalk": dict(
        hhv=16.8,
        c_frac=0.429,
        biochar_yield=0.292,
        ret_c=0.439,
        etoh_l=None,
        cbg_kg=None,
        power_capex_mw=6.38e7,
    ),
    "Cotton stalk": dict(
        hhv=16.7,
        c_frac=0.479,
        biochar_yield=0.364,
        ret_c=0.526,
        etoh_l=None,
        cbg_kg=None,
        power_capex_mw=6.38e7,
    ),
    "Mustard stalk": dict(
        hhv=16.9,
        c_frac=0.385,
        biochar_yield=0.310,
        ret_c=0.506,
        etoh_l=None,
        cbg_kg=None,
        power_capex_mw=6.38e7,
    ),
    "Arecanut husk": dict(
        hhv=18.4,
        c_frac=0.49,
        biochar_yield=0.3412,
        ret_c=0.412,
        etoh_l=None,
        cbg_kg=None,
        power_capex_mw=6.38e7,
    ),
}

                                                                        
GRID_EF = 0.675
COAL_EF = 94.6                                                               
CH4_CO2 = 2.75 * 0.95                                                                
ETOH_AVOIDED = 0.66 * 2.31                                                                        
PELLET_BENCH = 2.27                                                                        
SHR = 4000.0                                                             
AUX = 0.10                                                          
OM_POWER_MW = 5.47e6                                                           
PLF = 0.80                                           
ETOH_PRICE = 66.61                                                                                
CBG_PRICE = 54.0                                                                         
POWER_TARIFF = 5.22                                                                                                   


DISCOUNT_RATE, PROJECT_LIFE = 0.10, 20                                          


def crf(rate, years):
    return rate * (1 + rate) ** years / ((1 + rate) ** years - 1)


def build_pathways(feed):
    f = FEEDSTOCKS[feed]
    rows = []
    hhv_kcal = f["hhv"] * KCAL_PER_MJ                       

                                                                        
    y = 0.90                                                                                       
    rows.append(dict(
        Pathway="Pelletization", Goal="Heat / power", Product="Pellets", Unit="t", Yield=y,
        Price=PELLET_BENCH * hhv_kcal,                                                         
        Capex=1e7 / (6000 / y),                                                                                   
        Opex=1200.0,                                                                                    
        Avoided=y * f["hhv"] * COAL_EF,                                                                    
        ProcEmis=y * 102,                                                                             
        Basis="Price = MoP benchmark ₹2.27 per 1000 kcal x calorific value. Capex ₹1 crore per t/h. "
              "Avoided CO2 = pellet energy x coal factor (NTPC reports 1,283 kg/t). Opex is an assumption."))

                                                                         
    gross = hhv_kcal * 1000 / SHR                                      
    net = gross * (1 - AUX)
    fuel_per_mw = 8760 * PLF * 1000 / gross                                       
    rows.append(dict(
        Pathway="Combustion for power", Goal="Heat / power", Product="Electricity", Unit="kWh", Yield=net,
        Price=POWER_TARIFF,
        Capex=f["power_capex_mw"] / fuel_per_mw,                              
        Opex=OM_POWER_MW / fuel_per_mw,                              
        Avoided=net * GRID_EF,                                         
        ProcEmis=10.0,                                          
        Basis="Net kWh = calorific value / heat rate 4000 kcal/kWh x (1 - 10 % auxiliary). "
              "Capex and O&M from CERC norms. Tariff = Punjab regulator FY2025-26. Avoided CO2 = CEA grid factor."))

                                                                           
    if f["cbg_kg"]:
        cbg_t_per_day_feed = (1000 / f["cbg_kg"]) * 330
        capex = 6.5e7 / cbg_t_per_day_feed                                                             
        rows.append(dict(
            Pathway="Anaerobic digestion (CBG)", Goal="Gaseous fuel", Product="CBG", Unit="kg", Yield=f["cbg_kg"],
            Price=CBG_PRICE, Capex=capex, Opex=0.05 * capex,                           
            Coprod=1.75 * 1000 * 3.0 * 0.5,                                                             
            Avoided=f["cbg_kg"] * CH4_CO2,
            ProcEmis=40.0,                             
            Basis="Yield from the Sangrur paddy-straw plant (about 100-110 kg CBG per t). Price = SATAT slab. "
                  "Capex ₹6.5 crore per t/day CBG. Manure (FOM) income: 1.75 t per t straw x ₹3/kg x 50 % sold (assumption)."))

                                                                             
    stored = f["c_frac"] * f["ret_c"] * 44 / 12 * 1000 * 0.80                                            
    rows.append(dict(
        Pathway="Slow pyrolysis (biochar)", Goal="Soil / carbon storage", Product="Biochar", Unit="t",
        Yield=f["biochar_yield"], Price=12000.0, Capex=0.0, Opex=2500.0,
        Avoided=stored, ProcEmis=60.0,
        Basis="Yield from literature. Price: no reliable Indian market price (assumption). Cost about ₹2,500 per t "
              "residue (Vietnam study, low confidence). Stored carbon = C fraction x retained share x 80 % permanence."))

                                                                                
    if f["etoh_l"]:
        capex = 9e9 / 210000                                                                            
        rows.append(dict(
            Pathway="Cellulosic ethanol (2G)", Goal="Liquid fuel", Product="Ethanol", Unit="L", Yield=f["etoh_l"],
            Price=ETOH_PRICE, Capex=capex, Opex=0.05 * capex,                                                    
            Avoided=f["etoh_l"] * ETOH_AVOIDED, ProcEmis=150.0,           
            Basis="Yield and capex from the IOCL Panipat 2G plant (over ₹900 crore, 2.1 lakh t straw -> 3 crore L). "
                  "Price = weighted average ex-mill ethanol price ESY 2025-26. Enzyme and chemical costs not included."))
    out = pd.DataFrame(rows)
    if "Coprod" not in out:
        out["Coprod"] = 0.0
    out["Coprod"] = out["Coprod"].fillna(0.0)
    return out





                                                                       
                   
                                                                       
with st.sidebar:
    st.markdown('<div class="brand-row"><svg width="30" height="30" viewBox="0 0 32 32" fill="none" aria-hidden="true">'
                '<rect width="32" height="32" rx="9" fill="#14281D"/>'
                '<path d="M9 22c0-7 5-12 14-12 0 8-5 13-12 13-1 0-2-.3-2-1z" fill="#D9A21B"/>'
                '<path d="M9.5 22.5c3-4 6-7 10-9.5" stroke="#14281D" stroke-width="1.6" stroke-linecap="round"/></svg>'
                '<div class="brand">Biorefinery Pathway Optimizer</div></div>'
                '<div class="brand-sub">Choose a residue and your goals. Results update as you change anything.</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sb-h">Your residue</div>', unsafe_allow_html=True)
    feed = st.selectbox("Crop residue", list(FEEDSTOCKS.keys()))
    qty = st.number_input("Quantity (tonnes dry residue per year)", min_value=1.0, value=1000.0, step=100.0)
    feed_cost = st.number_input("Delivered residue cost (₹ per tonne)", min_value=0.0, value=3000.0, step=100.0,
                                help="What you pay to get the residue to your plant. About ₹3,000/t in one biogas company example (Verbio, via Mongabay). "
                                     "IOCL pays ₹1,800/t at the depot (ThePrint).")
    st.markdown('<div class="sb-h">Your goals</div>', unsafe_allow_html=True)
    goals_all = ["Heat / power", "Gaseous fuel", "Liquid fuel", "Soil / carbon storage"]
    st.markdown('<div class="chk-label">What do you want to produce?</div>', unsafe_allow_html=True)
    goals = [g for g in goals_all if st.checkbox(g, value=True, key=f"goal_{g}")]
    w = st.slider("Priority: CO₂ first ... profit first", 0, 100, 50,
                  help="0 = only CO₂ avoided matters, 100 = only profit matters")
    st.markdown('<div class="sb-h">Advanced</div>', unsafe_allow_html=True)
    with st.expander("Expenses, transport and tax"):
        extra = st.number_input("Your other expenses (₹ per tonne of residue)", min_value=0.0, value=0.0, step=100.0,
                                help="Anything else you pay, such as labour, storage or handling. Subtracted from profit.")
        transport = st.number_input("Transport charges (₹ per tonne of residue)", min_value=0.0, value=0.0, step=100.0,
                                    help="Enter your own transport cost, if any. Subtracted from profit.")
        tax = st.number_input("Tax (% of profit, if any)", min_value=0.0, max_value=60.0, value=0.0, step=1.0,
                              help="Applied only when profit is positive. Leave at 0 if there is no tax.")

base = build_pathways(feed)

with st.sidebar:
    with st.expander("Edit prices and costs"):
        pr, cx, ox = [], [], []
        for _, r in base.iterrows():
            st.markdown(f"**{r['Pathway']}**")
            pr.append(st.number_input(f"Price (₹ per {r['Unit']})", value=float(round(r["Price"], 2)), key=f"{feed}{r['Pathway']}p"))
            cx.append(st.number_input("Capex (₹ per annual t residue)", value=float(round(r["Capex"], 0)), key=f"{feed}{r['Pathway']}c"))
            ox.append(st.number_input("Operating cost (₹ per t residue)", value=float(round(r["Opex"], 0)), key=f"{feed}{r['Pathway']}o"))
        base["Price"], base["Capex"], base["Opex"] = pr, cx, ox

                                                                       
              
                                                                       
df = base.copy()
df["Revenue (Rs/t)"] = df["Yield"] * df["Price"] + df["Coprod"]
df["Capital charge (Rs/t)"] = df["Capex"] * crf(DISCOUNT_RATE, PROJECT_LIFE)
df["Transport (Rs/t)"] = transport
df["Other expenses (Rs/t)"] = extra
pre_tax = (df["Revenue (Rs/t)"] - df["Capital charge (Rs/t)"] - df["Opex"] - feed_cost
           - df["Transport (Rs/t)"] - df["Other expenses (Rs/t)"])
df["Tax (Rs/t)"] = pre_tax.clip(lower=0) * tax / 100
df["Profit (Rs/t)"] = pre_tax - df["Tax (Rs/t)"]
df["Net CO2 avoided (kg/t)"] = df["Avoided"] - df["ProcEmis"]
df["Total profit (Rs lakh/yr)"] = df["Profit (Rs/t)"] * qty / 1e5
df["Total CO2 avoided (t/yr)"] = df["Net CO2 avoided (kg/t)"] * qty / 1000
df = df[df["Goal"].isin(goals)].reset_index(drop=True)


def norm(s):
    return pd.Series([1.0] * len(s)) if s.max() == s.min() else (s - s.min()) / (s.max() - s.min())


                                                                       
        
                                                                       
st.markdown('<h1 class="page-title">Which route turns crop residue into the most value?</h1>'
            '<p class="page-sub">Compare conversion routes on profit and CO<sub>2</sub>, using Indian plant data and prices. '
            'Change the inputs on the left and everything updates.</p>', unsafe_allow_html=True)

if df.empty:
    if not goals:
        st.warning("Pick at least one goal in the sidebar to see results.")
    else:
        st.warning(f"No route for {feed} matches the goals you ticked. Some routes are not shown for this residue "
                   "because no verified plant data exists for it yet. Tick more goals to see the routes that are available.")
    st.stop()

prio = "CO₂ first" if w < 35 else ("profit first" if w > 65 else "balanced")
st.markdown(f'<div class="chips"><span class="chip"><b>{feed}</b></span><span class="chip">{qty:,.0f} t per year</span>'
            f'<span class="chip">{len(goals)} of 4 goals</span><span class="chip">Priority: {prio}</span></div>',
            unsafe_allow_html=True)

df["Score"] = (w / 100) * norm(df["Profit (Rs/t)"]) + (1 - w / 100) * norm(df["Net CO2 avoided (kg/t)"])
df = df.sort_values("Score", ascending=False).reset_index(drop=True)
df.insert(0, "Rank", range(1, len(df) + 1))
best = df.iloc[0]

                                                                             
top_profit = df["Profit (Rs/t)"].idxmax()
top_co2 = df["Net CO2 avoided (kg/t)"].idxmax()
if len(df) == 1:
    why = "The only route that matches your goals."
elif top_profit == 0 and top_co2 == 0:
    why = "Leads on both profit and CO₂ avoided with your inputs."
elif top_profit == 0:
    why = f"Highest profit. {df.loc[top_co2, 'Pathway']} avoids more CO₂."
elif top_co2 == 0:
    why = f"Highest CO₂ benefit. {df.loc[top_profit, 'Pathway']} earns more."
else:
    why = "Best balance of profit and CO₂ at your priority."
prod_label = best["Product"] if best["Product"] == "CBG" else best["Product"].lower()
lead = ""
if len(df) > 1:
    run_up = df.iloc[1]
    dp = best["Profit (Rs/t)"] - run_up["Profit (Rs/t)"]
    dc = best["Net CO2 avoided (kg/t)"] - run_up["Net CO2 avoided (kg/t)"]
    if dp > 0 and dc > 0:
        lead = f"₹{dp:,.0f} more profit and {dc:,.0f} kg more CO₂ avoided per tonne than {run_up['Pathway']}"
    elif dp > 0:
        lead = f"₹{dp:,.0f} more profit per tonne than {run_up['Pathway']}"
    elif dc > 0:
        lead = f"{dc:,.0f} kg more CO₂ avoided per tonne than {run_up['Pathway']}"
lead_html = f'<div class="hero-lead">{lead}</div>' if lead else ""
st.markdown(f"""
<div class="hero">
  <div>
    <div class="hero-k">Best route for your goals</div>
    <div class="hero-name">{best['Pathway']}</div>
    <div class="hero-why">{why}</div>
    {lead_html}
  </div>
  <div class="hero-figs">
    <div class="fig gold"><b>{money(best['Total profit (Rs lakh/yr)'] * 1e5)}</b><span>profit per year</span></div>
    <div class="fig teal"><b>{best['Total CO2 avoided (t/yr)']:,.0f} t</b><span>CO<sub>2</sub> avoided per year</span></div>
    <div class="fig"><b>{out_amount(best['Unit'], best['Yield'] * qty)}</b><span>{prod_label} per year</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Compare routes", "Optimize the mix"])

                                                                       
                       
                                                                       
with tab1:
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.markdown('<div class="sec" style="margin-top:.2rem">Ranked for your priority</div>'
                    '<div class="sec-sub">Longer bar means a better overall fit.</div>', unsafe_allow_html=True)
        rows_html = ""
        for _, r in df.iterrows():
            col = PATH_COLOR[r["Pathway"]]
            wbar = max(4, round(r["Score"] * 100))
            rows_html += f"""
<div class="rk-row {'best' if r['Rank'] == 1 else ''}">
  <div class="rk-n">{int(r['Rank'])}</div>
  <div>
    <div class="rk-name"><span class="dot" style="background:{col}"></span>{r['Pathway']}{'<span class="pill best">Best fit</span>' if r['Rank'] == 1 else ''}<span class="pill">{r['Goal']}</span></div>
    <div class="rk-bar"><i style="width:{wbar}%;background:{col}"></i></div>
    <div class="rk-fig"><b>{money(r['Profit (Rs/t)'])}</b> profit per t &nbsp;·&nbsp; <b>{r['Net CO2 avoided (kg/t)']:,.0f} kg</b> CO<sub>2</sub> avoided per t</div>
  </div>
</div>"""
        st.markdown(f'<div class="card rank">{rows_html}</div>', unsafe_allow_html=True)
        if len(df) > 1:
            run = df.iloc[1]
            note = f"Runner-up: {run['Pathway']}."
            st.markdown(f'<div class="note">{note}</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="sec" style="margin-top:.2rem">Profit against CO<sub>2</sub>, route by route</div>'
                    '<div class="sec-sub">Gold bars show profit, teal bars show CO<sub>2</sub> avoided, both per tonne of residue.</div>',
                    unsafe_allow_html=True)
        d = df.iloc[::-1]
        names = [SHORT[p] for p in d["Pathway"]]
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.22,
                            column_titles=["CO<sub>2</sub> avoided (kg per t)", "Profit (₹ per t)"])
        fig.add_trace(go.Bar(y=names, x=d["Net CO2 avoided (kg/t)"], orientation="h", marker_color=TEAL,
                             text=[f"{v:,.0f}" for v in d["Net CO2 avoided (kg/t)"]], textposition="outside", cliponaxis=False,
                             hovertemplate="%{y}<br>%{x:,.0f} kg CO₂ per t<extra></extra>", showlegend=False), 1, 1)
        fig.add_trace(go.Bar(y=names, x=d["Profit (Rs/t)"], orientation="h",
                             marker_color=[STRAW if v >= 0 else LOSS for v in d["Profit (Rs/t)"]],
                             text=[f"{v:,.0f}" for v in d["Profit (Rs/t)"]], textposition="outside", cliponaxis=False,
                             hovertemplate="%{y}<br>₹%{x:,.0f} per t<extra></extra>", showlegend=False), 1, 2)
        co2_max = max(d["Net CO2 avoided (kg/t)"].max(), 1)
        pf_min, pf_max = min(d["Profit (Rs/t)"].min(), 0), max(d["Profit (Rs/t)"].max(), 1)
        fig.update_xaxes(range=[co2_max * 1.3, 0], row=1, col=1)
        fig.update_xaxes(range=[pf_min * 2.3 if pf_min < 0 else 0, pf_max * 1.3], row=1, col=2)
        fig.update_xaxes(showticklabels=False)
        fig.update_yaxes(side="right", row=1, col=1, tickfont=dict(size=13))                                                  
        fig.update_layout(bargap=0.38)
        style_fig(fig, height=max(300, 70 * len(d) + 90), margin=dict(l=10, r=40, t=50, b=10))
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)

    st.markdown('<div class="sec">Where the money goes</div>'
                '<div class="sec-sub">Pick a route to see how its sales turn into profit, per tonne of residue.</div>',
                unsafe_allow_html=True)
    pick = st.radio("Route", list(df["Pathway"]), horizontal=True, label_visibility="collapsed",
                    format_func=lambda p: SHORT[p])
    r = df[df["Pathway"] == pick].iloc[0]
    wf = go.Figure(go.Waterfall(
        orientation="v", measure=["relative"] * 7 + ["total"],
        x=["Product sales", "Plant capital", "Operating cost", "Residue cost", "Transport", "Your expenses", "Tax", "Profit"],
        y=[r["Revenue (Rs/t)"], -r["Capital charge (Rs/t)"], -r["Opex"], -feed_cost, -r["Transport (Rs/t)"],
           -r["Other expenses (Rs/t)"], -r["Tax (Rs/t)"], 0],
        text=[f"₹{r['Revenue (Rs/t)']:,.0f}", neg(r['Capital charge (Rs/t)']), neg(r['Opex']),
              neg(feed_cost), neg(r['Transport (Rs/t)']), neg(r['Other expenses (Rs/t)']),
              neg(r['Tax (Rs/t)']), f"₹{r['Profit (Rs/t)']:,.0f}"],
        textposition="outside", cliponaxis=False,
        increasing=dict(marker=dict(color=LEAF)), decreasing=dict(marker=dict(color=LOSS)),
        totals=dict(marker=dict(color=INK)), connector=dict(line=dict(color="#9DB09F", width=1)),
        hovertemplate="%{x}<br>₹%{y:,.0f}<extra></extra>"))
    wf.update_layout(showlegend=False, yaxis_title="₹ per tonne of residue")
    style_fig(wf, height=380, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(wf, width="stretch", config=PLOT_CONFIG)
    st.markdown(f'<div class="note"><b>How it is calculated:</b> {r["Basis"]}</div>', unsafe_allow_html=True)

    with st.expander("See the full table"):
        show = df[["Rank", "Pathway", "Goal", "Product", "Yield", "Unit", "Profit (Rs/t)", "Net CO2 avoided (kg/t)", "Score"]].copy()
        show = show.rename(columns={"Profit (Rs/t)": "Profit (₹/t)", "Net CO2 avoided (kg/t)": "CO₂ avoided (kg/t)"})
        show["Yield"] = show["Yield"].round(2)
        show["Profit (₹/t)"] = show["Profit (₹/t)"].round(0)
        show["CO₂ avoided (kg/t)"] = show["CO₂ avoided (kg/t)"].round(0)
        st.dataframe(show, width="stretch", hide_index=True,
                     column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f")})

                                                                       
                         
                                                                       
def solve_lp(d, qty, cap, primary, co2_min=None, second=None):
    """Allocate residue tonnes x_i to pathways (linear program, SciPy HiGHS).
    primary / second: 'profit' or 'co2' (second is a tie-break)."""
    prof = d["Profit (Rs/t)"].to_numpy(dtype=float)
    co2 = d["Net CO2 avoided (kg/t)"].to_numpy(dtype=float)
    n = len(d)
    coef = {"profit": prof, "co2": co2}
    bounds = [(0, cap * qty)] * n
    A, b = [np.ones(n)], [qty]                                                   
    if co2_min is not None:
        A.append(-co2)                                                      
        b.append(-co2_min)

    r = linprog(-coef[primary], A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method="highs")
    if not r.success:
        return None
    if second:
        best = -r.fun
        A2 = A + [-coef[primary]]                                                               
        b2 = b + [-(best - 1e-6 * max(1.0, abs(best)))]
        r2 = linprog(-coef[second], A_ub=np.array(A2), b_ub=np.array(b2), bounds=bounds, method="highs")
        if r2.success:
            r = r2
    xs = np.maximum(r.x, 0.0)
    return dict(x=xs.tolist(), profit=float(prof @ xs), co2=float(co2 @ xs))



with tab2:
    st.markdown('<div class="sec" style="margin-top:.2rem">Split the residue across routes</div>'
                '<div class="sec-sub">A linear program decides how many tonnes go to each route. It maximizes profit while meeting a '
                'CO<sub>2</sub> target (epsilon-constraint method, Mavrotas, 2009) and traces the trade-off curve.</div>',
                unsafe_allow_html=True)
    cap_pct = st.slider("Most residue any one route can take (%)", 20, 100, 40, step=10,
                        help="No single route can absorb all residue in practice (plant capacity, market demand). "
                             "This is an assumption. Change it freely.")
    cap = cap_pct / 100
    if cap * len(df) < 1:
        st.warning("These routes cannot absorb all the residue at this limit. Some residue stays unused. "
                   "Raise the limit or pick more goals.")
    a = solve_lp(df, qty, cap, "profit", second="co2")
    b = solve_lp(df, qty, cap, "co2", second="profit")
    if a is None or b is None:
        st.error("The optimization could not be solved. Check your inputs.")
    else:
        co2_a, co2_b = a["co2"], b["co2"]
        if co2_b - co2_a < 1e-6:
            st.success("No trade-off here: the most profitable split is also the best for CO₂.")
            chosen = a
        else:
            pts = []
            for k in range(9):
                eps = co2_a + (co2_b - co2_a) * k / 8
                rr = solve_lp(df, qty, cap, "profit", co2_min=eps - 1e-6)
                if rr:
                    pts.append(rr)
            t = st.slider("Move along the trade-off curve", 0, 100, 50,
                          help="0 = maximum profit, 100 = maximum CO₂ avoided")
            eps_sel = co2_a + (co2_b - co2_a) * t / 100
            chosen = solve_lp(df, qty, cap, "profit", co2_min=eps_sel - 1e-6) or a
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=[p["profit"] / 1e5 for p in pts], y=[p["co2"] / 1000 for p in pts],
                                      mode="lines+markers", name="Best possible splits", line=dict(color=LEAF, width=3),
                                      marker=dict(size=9, color=LEAF),
                                      hovertemplate="Profit ₹%{x:,.1f} lakh<br>%{y:,.0f} t CO₂<extra></extra>"))
            fig3.add_trace(go.Scatter(x=[chosen["profit"] / 1e5], y=[chosen["co2"] / 1000], mode="markers+text", name="Your choice",
                                      text=[f"{money(chosen['profit'])} · {chosen['co2'] / 1000:,.0f} t"], textposition="top center",
                                      textfont=dict(size=13, color=INK), cliponaxis=False,
                                      marker=dict(size=18, color=STRAW, line=dict(color=INK, width=2)),
                                      hovertemplate="Profit ₹%{x:,.1f} lakh<br>%{y:,.0f} t CO₂<extra></extra>"))
            fig3.update_layout(title="Trade-off curve", xaxis_title="Profit (₹ lakh per year)",
                               yaxis_title="CO₂ avoided (t per year)", legend=dict(orientation="h", y=-0.2))
            style_fig(fig3, height=380, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig3, width="stretch", config=PLOT_CONFIG)

        st.markdown(f"""
<div class="stats">
  <div class="stat gold"><b>{money(chosen['profit'])}</b><span>profit per year</span></div>
  <div class="stat teal"><b>{chosen['co2'] / 1000:,.0f} t</b><span>CO<sub>2</sub> avoided per year</span></div>
  <div class="stat"><b>{sum(chosen['x']):,.0f} of {qty:,.0f} t</b><span>residue used</span></div>
</div>""", unsafe_allow_html=True)
        if sum(chosen["x"]) < qty - 1:
            st.markdown(f'<div class="note">{qty - sum(chosen["x"]):,.0f} t of residue is left unprocessed: routes that lose money '
                        'are skipped unless they are needed to reach the CO₂ target, or the limit on each route is reached.</div>',
                        unsafe_allow_html=True)

        alloc = pd.DataFrame({
            "Pathway": df["Pathway"],
            "Residue allocated (t/yr)": [round(v, 1) for v in chosen["x"]],
            "Share (%)": [round(100 * v / qty, 1) for v in chosen["x"]],
            "Profit (₹ lakh/yr)": [round(df.loc[i, "Profit (Rs/t)"] * chosen["x"][i] / 1e5, 2) for i in range(len(df))],
            "CO₂ avoided (t/yr)": [round(df.loc[i, "Net CO2 avoided (kg/t)"] * chosen["x"][i] / 1000, 1) for i in range(len(df))],
        })
        alloc = alloc[alloc["Residue allocated (t/yr)"] > 0.05].reset_index(drop=True)
        st.markdown('<div class="sec">Recommended split</div>', unsafe_allow_html=True)
        fb = go.Figure()
        for _, rr in alloc.iterrows():
            fb.add_trace(go.Bar(y=["Residue"], x=[rr["Residue allocated (t/yr)"]], orientation="h", name=SHORT[rr["Pathway"]],
                                marker_color=PATH_COLOR[rr["Pathway"]],
                                text=[f"{SHORT[rr['Pathway']]}<br>{rr['Share (%)']:.0f}%"], textposition="inside",
                                insidetextanchor="middle", textfont=dict(color="#FFFFFF", size=13),
                                hovertemplate=f"{rr['Pathway']}<br>%{{x:,.0f}} t<extra></extra>"))
        fb.update_layout(barmode="stack", showlegend=False, xaxis_title="Tonnes of residue per year", bargap=0.2)
        fb.update_yaxes(showticklabels=False)
        style_fig(fb, height=190, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fb, width="stretch", config=PLOT_CONFIG)
        st.dataframe(alloc, width="stretch", hide_index=True)
        st.download_button("Download this split (CSV)", alloc.to_csv(index=False), "residue_split.csv", "text/csv")

                                                                       
                                          
                                                                       
st.markdown('<div class="sec" style="margin-top:2.4rem">Behind the numbers</div>', unsafe_allow_html=True)
with st.expander("Verified data and sources"):
    st.markdown("""
**Status key:** cited = taken from a source, derived = calculated from cited values, assumption = placeholder.

| Parameter | Value used | Status | Source |
|---|---|---|---|
| Rice straw heating value | 14.6 MJ/kg dry | cited | Springer chapter on rice straw (range 14.08-15.09) |
| Bagasse heating value | 17.9 MJ/kg dry | cited | Taylor & Francis bagasse entry (17.88 +/- 0.48) |
| Bagasse carbon fraction | 42.5 % | cited | Jamilatun et al. (2023), Int. J. Renewable Energy Research 13(2), Table 1, bagasse from PT Madukismo, Indonesia (a review gives up to 58 %) |
| Bagasse biochar yield, biochar carbon | 25 %, 74.9 % at 500 C | cited | Vimal, Patel and Mohan (2019), RSC Advances 9:26338, Table 1, bagasse from Ghaziabad, India, slow pyrolysis 10 C/min, 30 min |
| Bagasse biochar carbon retention | 44.1 % | derived | 25 % x 74.9 % / 42.5 % |
| Bagasse 2G ethanol yield | 135 L/t dry bagasse | derived | Rice straw's 143 L/t (IOCL Panipat) scaled by the ICCT (2021) India yields, bagasse 0.36 vs rice straw 0.38 g/g. Replaces an earlier 174 L/t whose source could not be found |
| Wheat straw heating value | 18.0 MJ/kg dry (reported range 14.9-18.0) | cited | AURI 2005 via Ontario OMAFA; INL reference sample. Upper end of range, so pellet price and CO2 may be slightly optimistic |
| Wheat straw carbon fraction | 40.6 % | cited | Wei et al. (2017), BioResources 12(2):3316, wheat straw from Henan, China, Table 2 (AURI 2005 gives 43.4 %, INL about 45 %) |
| Wheat straw biochar yield, carbon retention | 32.3 %, 52.8 % | cited / derived | Same paper, 500 C: yield 32.3 %, biochar carbon 66.4 %; retention = 32.3 % x 66.4 % / 40.6 %. Aston/Greco range 27-35 % agrees |
| Wheat straw 2G ethanol yield | 143 L/t dry straw | cited (transferred) | IOCL Panipat, the only operating Indian 2G plant (mainly paddy straw); no Indian wheat-straw plant yet. Cross-check: Clariant Podari (Romania, wheat straw) 50,000 t ethanol from about 250,000 t straw, about 250 L/t on an as-received basis. ICCT (2021) India study has wheat straw about 10 % below rice (0.34 vs 0.38 g/g) |
| Wheat straw CBG route | hidden | n/a | No Indian wheat-straw plant data found, so no figure is shown |
| Wheat straw power plant capex | ₹6.38 crore/MW | cited | CERC order 5/SM/2024: Rankine cycle, fuels other than rice straw and juliflora, water-cooled condenser (₹685 lakh if air-cooled) |
| Maize stalk heating value | 16.8 MJ/kg dry (paper sample 18.18) | derived | USDA-ARS corn stover study: 16.54 above ear (22 samples), 16.87 below (76 samples), weighted by sample count. Another sample (PLOS ONE 2016) measured 18.18 |
| Maize stalk carbon fraction | 42.9 % | derived | Same USDA-ARS study: 42.5 % above ear, 43.0 % below, weighted by sample count |
| Maize stalk biochar yield | 29.2 % at 500 C | cited | Corn stover biochar, PLOS ONE 2016, Table 2 (other study: 28 %) |
| Maize stalk biochar carbon retention | 43.9 % | derived | Yield 29.2 % x biochar carbon 64.5 % (same paper) / stover carbon 42.9 %. Stored carbon (yield x char carbon = 18.8 %) does not depend on the stover carbon value |
| Maize stalk power plant capex | ₹6.38 crore/MW | cited | CERC order 5/SM/2024, same class as wheat straw |
| Maize stalk ethanol and CBG routes | hidden | n/a | No plant-scale ethanol yield or Indian biogas plant data found for maize stalk |
| Cotton stalk heating value | 16.7 MJ/kg (4,000 kcal/kg) | cited | CIRCOT (Indian cotton research institute) briquetting presentation. Basis not stated. Other samples: 15.42 (Gujarat paper), 18.32 (Syria) |
| Cotton stalk carbon fraction | 47.9 % | cited | Makavana, Sarsavadia and Chauhan (2020), Gujarat, Table 3 (shredded cotton stalk) |
| Cotton stalk biochar yield | 36.4 % at 500 C, 60 min | cited | Same paper, Table 1 (dry ash-free basis) |
| Cotton stalk biochar carbon retention | 52.6 % | derived | Yield 36.4 % x biochar carbon 69.21 % (same paper, Table 3, 500 C, 60 min) / stalk carbon 47.9 %. Longer holds (120-240 min) give 25.2-27.0 % stored carbon; the shortest is used |
| Cotton stalk power plant capex | ₹6.38 crore/MW | cited | CERC order 5/SM/2024, same class as wheat straw |
| Cotton stalk ethanol and CBG routes | hidden | n/a | No plant-scale ethanol yield or Indian biogas plant data found for cotton stalk |
| Mustard stalk heating value | 16.9 MJ/kg dry | cited | Mustard stalk near Jaipur, torrefaction study, Materials Science for Energy Technologies (2021), Table 2: 16.92 MJ/kg dry, ash 4.41 % |
| Mustard stalk carbon fraction | 38.5 % | cited | Bera, Purakayastha and Patra (2014), Clay Research 33(1), IARI field stalk: 38.49 % (the Jaipur sample had 44.2 %) |
| Mustard stalk biochar yield | 31.0 % at 500 C | cited | Same paper (400 C: 34.2 %, 600 C: 28.6 %) |
| Mustard stalk biochar carbon retention | 50.6 % | derived | Yield 31.03 % x biochar carbon 62.77 % / stalk carbon 38.49 %. The paper itself reports carbon recovery of about 50 % |
| Mustard stalk power plant capex | ₹6.38 crore/MW | cited | CERC order 5/SM/2024, same class as wheat straw |
| Mustard stalk ethanol and CBG routes | hidden | n/a | No plant-scale ethanol yield or Indian biogas plant data found for mustard stalk |
| Arecanut husk heating value | 18.4 MJ/kg dry | cited | Areca nut husk from near Bangalore, Karnataka: Sci. Rep. 15 (2025), Table 3, 18.40 MJ/kg (second Bangalore study, ACS Omega 2024: 18.44 MJ/kg) |
| Arecanut husk carbon fraction | 49 % | cited | Same Sci. Rep. paper, Table 3, dry basis (second study: 50.1 %) |
| Arecanut husk biochar yield | 34.1 % at 600 C | cited | Same paper, Table 4 (this study has no 500 C run; 800 C gives 18.2 %). Heating 10 C/min, 45 min hold |
| Arecanut husk biochar carbon retention | 41.2 % | derived | Yield 34.12 % x biochar carbon 59.12 % (same paper, Table 4, 600 C) / husk carbon 49 % |
| Arecanut husk power plant capex | ₹6.38 crore/MW | cited | CERC order 5/SM/2024, same class as wheat straw |
| Arecanut husk ethanol and CBG routes | hidden | n/a | No plant-scale ethanol yield or Indian biogas plant data found for arecanut husk |
| Pellet price | ₹2.27 per 1000 kcal (about ₹7,900/t) | cited | Ministry of Power benchmark; NTPC paid about ₹7,000/t in 2020 |
| Pellet plant capex | ₹1 crore per t/h | cited | Down To Earth (government scheme assumes ₹35 lakh) |
| Pellet CO2 factors | 1,283 kg avoided, 63-102 kg process per t pellet | cited | NTPC presentation, 2024 |
| Station heat rate / auxiliary | 4,000 kcal/kWh, 10 % | cited | State regulator norms (2025) |
| Biomass power capex | ₹6.38-7.44 crore/MW | cited | CERC generic tariff proposal, 2026 |
| Biomass O&M | ₹54.7 lakh/MW/yr | cited | CERC RE regulations 2024 |
| Biomass power tariff | ₹5.22/kWh (CERC generic proposals ₹9.6-11.6) | cited | PSERC order FY2025-26; Powerline, Aug 2026 |
| Grid emission factor | 0.675 t CO2/MWh | cited | CEA CO2 Baseline Database v22.0 (Aug 2026): FY2025-26 weighted average incl. imports (0.727 was the FY2023-24 value) |
| CBG yield | about 105 kg/t straw | derived | Sangrur plant: 33 t/day from 1.1 lakh t/yr (Mongabay, 2023) |
| CBG price | ₹54/kg (minimum ₹46/kg to 2029) | cited | SATAT / IOCL slab (IEA Task 37 presentation) |
| CBG plant capex | ₹6.5 crore per t/day | cited | CSE national blueprint (₹6-7 crore) |
| Biogas manure (FOM) | 1.75 t per t straw at ₹3/kg, 50 % assumed sold | cited / **assumption** | Mongabay (2023); CSE blueprint |
| 2G ethanol yield | 143 L/t dry straw | cited | ThePrint: 2.1 lakh t straw -> 3 crore L |
| 2G plant capex | over ₹900 crore | cited | IOCL Panipat (PIB, ICIS) |
| Ethanol price | ₹66.61/L | cited | Weighted average ex-mill price ESY 2025-26 (Lok Sabha reply) |
| Rice straw carbon fraction | 39.2 % | cited | Wei et al. (2017), BioResources 12(2):3316, Table 2 (rice straw from Guangdong, China) |
| Biochar yield, carbon retention | 38 %, 45 % | cited / derived | SBJChem 2018; Bioresource Technology 155 (2014) |
| Biochar price and cost | ₹12,000/t, ₹2,500/t residue | **assumption** | No reliable Indian price found; cost from a Vietnam study |
| Pellet operating cost, CBG/ethanol O&M | ₹1,200/t, 5 % of capex | **assumption** | To be replaced with plant data when available |
| Capital charge on plant cost | 10 % discount rate over 20 years | **assumption** | Standard project-finance convention |
| Delivered residue cost | ₹3,000/t | cited | Verbio (Mongabay); IOCL pays ₹1,800/t at depot |

**Cross-checks:** the model's rice-straw ethanol yield reproduces IOCL Panipat, and the biogas lab range (92-280 L CH4/kg VS) gives about 118 kg CH4/t, consistent with the 105 kg CBG/t seen at Sangrur. ICCT (2021) puts the full cost of 2G ethanol at ₹80-93/L for rice straw, wheat straw and bagasse, above the ₹66.61/L price, so the ethanol profits shown here (especially bagasse) are probably too high: enzymes and chemicals are not included.

**Not yet included:** open-burning baseline (about 1,168 kg CO2 per t straw burnt; Smith et al.), enzyme costs, subsidies (for example capital grants for pellet plants and CBG plants).
""")

with st.expander("How each pathway was calculated"):
    for _, r in df.sort_values("Pathway").iterrows():
        st.markdown(f"**{r['Pathway']}.** {r['Basis']}")
    st.markdown("**Profit** = product sales - plant capital charge - operating cost - residue cost - transport charges (entered by you) - "
                "your other expenses - tax. Tax is charged only on positive profit.")

st.markdown('<div class="foot">Figures are estimates for comparing routes, built from published plant data and prices. '
            'Check the sources above before using them for a decision.</div>', unsafe_allow_html=True)
