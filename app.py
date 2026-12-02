"""FEDERATE AI — privacy-preserving collaborative intelligence workbench."""
from __future__ import annotations
import copy

import json

import pandas as pd
import plotly.express as px
import plotly.io as pio
import plotly.graph_objects as go
import streamlit as st

from federated_ai.privacy import gaussian_rdp_epsilon
from federated_ai.simulation import run_experiment, run_privacy_sweep


# Branded Plotly template used by all analytical charts.
_modern_template = copy.deepcopy(pio.templates["plotly_white"])
_modern_template.layout.update(
    paper_bgcolor="rgba(255,255,255,0)",
    plot_bgcolor="rgba(255,255,255,0)",
    font={"family": "DM Sans, Inter, sans-serif", "size": 12, "color": "#526176"},
    colorway=["#4C8FF2", "#1E3A5F", "#27A9C0", "#D8AC58", "#9278D6", "#5E9F84"],
    title={
        "font": {"family": "Manrope, DM Sans, sans-serif", "size": 16, "color": "#17243A"},
        "x": 0.025,
        "xanchor": "left",
    },
    xaxis={
        "showgrid": True,
        "gridcolor": "#E8EEF5",
        "zeroline": False,
        "linecolor": "#DCE5EE",
        "ticks": "outside",
        "tickfont": {"color": "#718096", "size": 11},
    },
    yaxis={
        "showgrid": True,
        "gridcolor": "#E8EEF5",
        "zeroline": False,
        "linecolor": "#DCE5EE",
        "ticks": "outside",
        "tickfont": {"color": "#718096", "size": 11},
    },
    legend={"bgcolor": "rgba(255,255,255,0)", "font": {"size": 11, "color": "#526176"}},
    hoverlabel={
        "bgcolor": "#14243A",
        "bordercolor": "#4C8FF2",
        "font": {"color": "#F8FAFC", "family": "DM Sans, sans-serif", "size": 12},
    },
    margin={"l": 48, "r": 24, "t": 62, "b": 46},
)
pio.templates["portfolio_modern"] = _modern_template
pio.templates.default = "portfolio_modern"

st.set_page_config(page_title="FEDERATE AI | Collaborative Intelligence",page_icon="◈",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url("https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700&display=swap");

:root{--ink:#17243a;--muted:#68778d;--line:#e3eaf1;--navy:#101c32;--blue:#3c6ed8;--cyan:#42b9d0;--teal:#149b91;--canvas:#f3f6fa}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--canvas)!important;color:var(--ink)!important}
.block-container{max-width:1500px;padding:1.35rem 2rem 3rem}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
[data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3,[data-testid="stWidgetLabel"],[data-testid="stMetricLabel"],[data-testid="stMetricValue"],label{color:var(--ink)!important}
.hero{padding:2.2rem 2.4rem;border-radius:24px;background:linear-gradient(118deg,#101c32 0%,#1e4163 56%,#126e78 100%);color:#fff;position:relative;overflow:hidden;margin-bottom:1.25rem;box-shadow:0 18px 40px rgba(16,36,58,.14)}
.hero:after{content:"";position:absolute;width:300px;height:300px;right:-95px;top:-175px;border:1px solid rgba(255,255,255,.2);border-radius:50%;box-shadow:0 0 0 35px rgba(255,255,255,.045),0 0 0 75px rgba(255,255,255,.025)}
.hero .eyebrow{font-size:.7rem;letter-spacing:.17em;text-transform:uppercase;font-weight:850;color:#bdebf0}
.hero h1{font-size:clamp(2.2rem,4.2vw,3.35rem);line-height:1.02;letter-spacing:-.05em;color:#fff!important;margin:.7rem 0}
.hero p{color:#dfedf4!important;max-width:880px;line-height:1.65;margin:0}
.hero .chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:1.15rem}
.hero .chips span{font-size:.72rem;color:#e8f8f8;border:1px solid rgba(255,255,255,.23);background:rgba(255,255,255,.08);border-radius:999px;padding:6px 10px}
.section-kicker{font-size:.68rem;letter-spacing:.16em;text-transform:uppercase;color:var(--teal);font-weight:850;margin:.35rem 0 .25rem}
.section-title{font-size:1.43rem;letter-spacing:-.03em;font-weight:780;color:var(--ink);margin:0}
.section-copy{font-size:.9rem;color:var(--muted);margin:.2rem 0 1rem}
[data-testid="stMetric"]{background:#fff!important;border:1px solid var(--line);border-radius:16px;padding:15px 17px;box-shadow:0 5px 16px rgba(24,48,74,.04)}
[data-testid="stMetricLabel"]{color:var(--muted)!important}[data-testid="stMetricValue"]{font-weight:780;color:var(--ink)!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{background:#fff;border:1px solid var(--line);border-radius:15px;padding:8px}
/* Explicit button themes: never rely on Streamlit's default secondary-button colours. */
.stButton>button,
.stButton>button[kind="secondary"],
.stButton>button[data-testid="stBaseButton-secondary"],
.stDownloadButton>button{
    background:#edf4fb!important;
    color:#23466b!important;
    border:1px solid #c7d8e9!important;
    border-radius:11px!important;
    min-height:2.65rem;
    font-weight:700;
    box-shadow:0 2px 7px rgba(25,55,85,.05);
    transition:background .16s ease,border-color .16s ease,box-shadow .16s ease,transform .16s ease;
}
.stButton>button:hover,
.stButton>button[kind="secondary"]:hover,
.stButton>button[data-testid="stBaseButton-secondary"]:hover,
.stDownloadButton>button:hover{
    background:#dcebf7!important;
    color:#173b61!important;
    border-color:#9fbad4!important;
    box-shadow:0 7px 18px rgba(49,91,145,.12);
    transform:translateY(-1px);
}
.stButton>button[kind="primary"],
.stButton>button[data-testid="stBaseButton-primary"]{
    background:linear-gradient(110deg,#315fbd,#138e91)!important;
    color:#fff!important;
    border:1px solid transparent!important;
}
.stButton>button[kind="primary"]:hover,
.stButton>button[data-testid="stBaseButton-primary"]:hover{
    background:linear-gradient(110deg,#274f9f,#0e7777)!important;
    color:#fff!important;
    box-shadow:0 8px 20px rgba(20,105,125,.2);
    transform:translateY(-1px);
}
.stButton>button:disabled,.stDownloadButton>button:disabled{
    background:#f1f4f7!important;
    color:#8995a4!important;
    border-color:#e0e6ed!important;
    box-shadow:none!important;
    transform:none!important;
}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{
    color:var(--muted)!important;
    opacity:1!important;
}
.stButton>button:focus-visible,.stDownloadButton>button:focus-visible{
    outline:3px solid rgba(20,155,145,.35)!important;
    outline-offset:2px;
}
.callout{border:1px solid #d6e7ee;background:#eaf4f7;border-radius:13px;padding:.9rem 1rem;color:#31506a;font-size:.86rem;margin:.7rem 0 1rem}
.footer{border-top:1px solid var(--line);margin-top:2rem;padding-top:1rem;color:#748198;font-size:.78rem}
@media(max-width:900px){.block-container{padding:1rem}.hero{padding:1.6rem}}
@media(max-width:600px){.block-container{padding:.75rem}.hero h1{font-size:1.95rem}.section-title{font-size:1.2rem}[data-testid="stMetric"]{padding:10px}}

/* Premium product-shell design system */
:root{--brand-accent:#4C8FF2;--brand-accent-rgb:76,143,242;--brand-dark:#0D1930;--brand-mid:#173D64;--brand-deep:#087B87}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:radial-gradient(ellipse at 92% 0%,rgba(76,143,242,.075),transparent 31%),linear-gradient(180deg,#f8faff 0%,#f2f5fa 100%)!important}
[data-testid="stHeader"]{background:rgba(248,250,255,.78)!important;backdrop-filter:blur(14px)}
.block-container{max-width:1580px!important;padding-top:1.15rem!important;padding-bottom:3.2rem!important}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0D1930 0%,#173D64 58%,#087B87 100%)!important;border-right:1px solid rgba(255,255,255,.08)!important}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:transparent!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,[data-testid="stSidebar"] label,[data-testid="stSidebar"] [data-testid="stWidgetLabel"],[data-testid="stSidebar"] [data-testid="stCaptionContainer"],[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#d9e4f2!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong{color:#fff!important}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.12)!important}
.product-brand{display:flex;align-items:center;gap:12px;padding:13px 12px;margin:0 0 15px;border:1px solid rgba(255,255,255,.13);border-radius:16px;background:linear-gradient(135deg,rgba(255,255,255,.11),rgba(255,255,255,.035));box-shadow:0 12px 28px rgba(0,0,0,.12)}
.product-mark{display:grid;place-items:center;flex:0 0 42px;height:42px;border-radius:13px;color:#fff;font-size:22px;font-weight:800;background:linear-gradient(145deg,var(--brand-accent),var(--brand-deep));box-shadow:0 7px 18px rgba(76,143,242,.25)}
.product-copy{display:flex;flex:1;min-width:0;flex-direction:column;gap:3px}.product-copy strong{font-size:.78rem;letter-spacing:.09em;line-height:1.2;color:#fff}.product-copy span{font-size:.62rem;letter-spacing:.12em;text-transform:uppercase;color:#aebed1}.product-index{font-size:.7rem;font-weight:800;color:#cbd8e8;border-left:1px solid rgba(255,255,255,.14);padding-left:10px}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]{gap:6px}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label{width:100%;padding:9px 11px;border:1px solid transparent;border-radius:11px;background:rgba(255,255,255,.035);transition:all .16s ease}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:hover{background:rgba(255,255,255,.09);border-color:rgba(255,255,255,.1)}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:has(input:checked){background:linear-gradient(100deg,rgba(76,143,242,.28),rgba(255,255,255,.075));border-color:rgba(76,143,242,.48);box-shadow:inset 3px 0 0 var(--brand-accent)}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{font-size:.84rem;font-weight:620;color:#dce8f5!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p{color:#fff!important}
[data-testid="stSidebar"] [data-baseweb="select"]>div{background:rgba(255,255,255,.09)!important;border-color:rgba(255,255,255,.18)!important;color:#fff!important}
[data-testid="stSidebar"] [data-baseweb="select"] input{color:#fff!important}
[data-testid="stSidebar"] .stButton>button{border:1px solid rgba(255,255,255,.18)!important;border-radius:11px!important;background:rgba(255,255,255,.085)!important;color:#f7fbff!important;font-weight:680;transition:all .16s ease}
[data-testid="stSidebar"] .stButton>button:hover{background:rgba(76,143,242,.22)!important;border-color:rgba(76,143,242,.48)!important;transform:translateY(-1px)}
.hero{position:relative;isolation:isolate;overflow:hidden;border:1px solid rgba(255,255,255,.12)!important;border-radius:25px!important;padding:2.35rem 2.55rem!important;background:radial-gradient(circle at 83% 22%,rgba(76,143,242,.34),transparent 27%),linear-gradient(118deg,#0D1930 0%,#173D64 58%,#087B87 100%)!important;box-shadow:0 22px 55px rgba(17,31,53,.18)!important}
.hero:before{content:"";position:absolute;inset:0;z-index:-1;pointer-events:none;opacity:.18;background-image:linear-gradient(rgba(255,255,255,.22) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.22) 1px,transparent 1px);background-size:34px 34px;mask-image:linear-gradient(90deg,transparent 5%,#000 100%)}
.hero:after{content:"";position:absolute;z-index:-1;width:310px;height:310px;right:-95px;top:-180px;border:1px solid rgba(255,255,255,.23);border-radius:50%;box-shadow:0 0 0 32px rgba(255,255,255,.045),0 0 0 70px rgba(255,255,255,.025)}
.hero h1{font-size:clamp(2.25rem,4.5vw,3.55rem)!important;letter-spacing:-.055em!important;line-height:1.02!important;color:#fff!important}
.hero p{font-size:.98rem!important;max-width:900px!important;color:#e5eef8!important}
.hero .eyebrow{font-size:.68rem!important;letter-spacing:.19em!important;color:#c8dcf3!important}
.section-title{font-size:1.5rem!important;letter-spacing:-.04em!important;font-weight:790!important}
.section-copy{font-size:.92rem!important;line-height:1.55!important;color:#697b91!important}
.section-kicker{letter-spacing:.17em!important;font-size:.67rem!important;color:var(--brand-accent)!important}
[data-testid="stMetric"]{position:relative;overflow:hidden;background:linear-gradient(180deg,#fff 0%,#fbfcff 100%)!important;border:1px solid #e1e8f1!important;border-radius:17px!important;padding:17px 18px!important;box-shadow:0 8px 22px rgba(22,42,70,.055)!important;transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease}
[data-testid="stMetric"]:before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:linear-gradient(180deg,var(--brand-accent),var(--brand-deep))}
[data-testid="stMetric"]:hover{transform:translateY(-2px);box-shadow:0 15px 30px rgba(22,42,70,.1)!important;border-color:#cbd8e8!important}
[data-testid="stMetricLabel"] p{font-size:.76rem!important;font-weight:680!important;color:#708096!important}
[data-testid="stMetricValue"]{font-size:1.65rem!important;font-weight:790!important;letter-spacing:-.04em;color:#15263d!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{background:#fff!important;border:1px solid #e2e9f1!important;border-radius:17px!important;padding:9px!important;box-shadow:0 7px 20px rgba(22,42,70,.04)!important}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:7px;border-bottom:1px solid #e3eaf2}
[data-testid="stTabs"] button[role="tab"]{border-radius:10px 10px 0 0;font-weight:680;padding:.75rem 1rem}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--brand-accent)!important;border-bottom-color:var(--brand-accent)!important}
div[data-testid="stExpander"]{background:#fff;border:1px solid #e2e9f1;border-radius:13px;overflow:hidden}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stTextArea"] textarea{border-radius:10px!important;border-color:#dbe4ee!important;background:#fff!important}
[data-baseweb="select"]>div{border-radius:10px!important;border-color:#dbe4ee!important}
.stButton>button,.stDownloadButton>button{min-height:2.65rem;border-radius:11px!important;font-weight:720!important;transition:transform .16s ease,box-shadow .16s ease,filter .16s ease}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{background:linear-gradient(110deg,var(--brand-accent),var(--brand-deep))!important;color:#fff!important;border:0!important;box-shadow:0 7px 18px rgba(76,143,242,.2)!important}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.06);transform:translateY(-1px);box-shadow:0 11px 24px rgba(76,143,242,.26)!important}
.stDownloadButton>button{background:#fff!important;border:1px solid #d9e3ee!important;color:#304761!important}
.stDownloadButton>button:hover{border-color:var(--brand-accent)!important;transform:translateY(-1px)}
[data-testid="stAlert"]{border-radius:13px!important}
[data-testid="stProgressBar"]>div>div{background:linear-gradient(90deg,var(--brand-accent),var(--brand-deep))!important}
.footer{border-top:1px solid #e0e7f0;margin-top:2.2rem;padding-top:1.15rem;color:#75849a;font-size:.78rem}
button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid rgba(76,143,242,.34)!important;outline-offset:2px}
@media(max-width:900px){.block-container{padding-left:1rem!important;padding-right:1rem!important}.hero{padding:1.65rem!important}}
@media(max-width:600px){.block-container{padding-top:.75rem!important}.hero{border-radius:17px!important;padding:1.35rem!important}.hero h1{font-size:2rem!important}.section-title{font-size:1.2rem!important}[data-testid="stMetric"]{padding:11px!important}}


/* Modern product refinement: typography, surfaces, motion and responsive spacing */
html,body,[class*="css"]{font-family:"DM Sans","Inter",system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif!important}
h1,h2,h3,h4,[data-testid="stMetricValue"]{font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stMain"]{background-image:radial-gradient(ellipse at 5% 18%,rgba(76,143,242,.045),transparent 28%)}
.product-topbar{
  position:relative;display:flex;align-items:center;justify-content:space-between;gap:14px;
  overflow:hidden;padding:11px 15px;margin:0 0 15px;border:1px solid rgba(218,228,240,.92);
  border-radius:16px;background:rgba(255,255,255,.78);
  box-shadow:0 8px 24px rgba(18,38,63,.045);backdrop-filter:blur(18px)
}
.product-topbar:after{content:"";position:absolute;right:-45px;top:-85px;width:180px;height:180px;border-radius:50%;background:radial-gradient(circle,rgba(76,143,242,.12),transparent 68%);pointer-events:none}
.product-topbar__left{display:flex;align-items:center;gap:11px;min-width:0}
.product-topbar__mark{display:grid;place-items:center;width:34px;height:34px;flex:0 0 34px;border-radius:11px;color:#fff;font-size:18px;font-weight:800;background:linear-gradient(145deg,#4C8FF2,#4C8FF299);box-shadow:0 5px 14px rgba(76,143,242,.22)}
.product-topbar__identity{display:flex;flex-direction:column;gap:2px;min-width:0}
.product-topbar__identity strong{font-size:.72rem;letter-spacing:.1em;color:#182b43;line-height:1.2}
.product-topbar__identity small{font-size:.62rem;letter-spacing:.105em;text-transform:uppercase;color:#8290a3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.product-topbar__right{display:flex;align-items:center;gap:10px;z-index:1}
.product-topbar__tag{display:inline-flex;align-items:center;gap:7px;border:1px solid rgba(76,143,242,.2);border-radius:999px;padding:6px 10px;background:rgba(76,143,242,.07);font-size:.61rem;font-weight:800;letter-spacing:.1em;color:#3d526b;white-space:nowrap}
.product-topbar__dot{width:6px;height:6px;border-radius:50%;background:#4C8FF2;box-shadow:0 0 0 4px rgba(76,143,242,.12)}
.product-topbar__index{font-size:.62rem;font-weight:800;letter-spacing:.1em;color:#8a97a8;white-space:nowrap}
.hero{transition:box-shadow .22s ease,transform .22s ease}
.hero:hover{box-shadow:0 25px 62px rgba(17,31,53,.21)!important}
.hero h1{font-family:"Manrope","DM Sans",sans-serif!important}
.hero .chips span,.hero .hero-chip{backdrop-filter:blur(10px);transition:background .16s ease,border-color .16s ease,transform .16s ease}
.hero .chips span:hover,.hero .hero-chip:hover{background:rgba(255,255,255,.16);border-color:rgba(255,255,255,.36);transform:translateY(-1px)}
.section-title{font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:17px!important;border-color:#e1e8f1!important;background:rgba(255,255,255,.7)!important}
[data-testid="stForm"]{padding:16px 17px!important;border:1px solid #e2e9f1!important;border-radius:17px!important;background:rgba(255,255,255,.76)!important;box-shadow:0 7px 22px rgba(22,42,70,.035)!important}
[data-testid="stPlotlyChart"]{transition:transform .18s ease,box-shadow .18s ease}
[data-testid="stPlotlyChart"]:hover{transform:translateY(-1px);box-shadow:0 13px 28px rgba(22,42,70,.075)!important}
[data-testid="stDataFrame"]{overflow:hidden}
[data-testid="stDataFrame"] iframe{border-radius:11px}
[data-testid="stTabs"] button[role="tab"]{transition:color .16s ease,background .16s ease}
[data-testid="stTabs"] button[role="tab"]:hover{background:rgba(76,143,242,.055)}
[data-testid="stExpander"] summary{font-weight:650}
.stButton>button,.stDownloadButton>button{letter-spacing:.005em}
.stButton>button:active,.stDownloadButton>button:active{transform:translateY(1px) scale(.995)}
[data-testid="stFileUploader"] section{border-radius:14px;border-color:#d7e2ed;background:rgba(255,255,255,.72)}
[data-testid="stAlert"]{box-shadow:0 4px 14px rgba(22,42,70,.035)}
[data-testid="stCaptionContainer"] p{letter-spacing:.005em}
@media(max-width:760px){
 .product-topbar{align-items:flex-start;padding:10px 11px}
 .product-topbar__right{flex-direction:column;align-items:flex-end;gap:5px}
 .product-topbar__index{font-size:.55rem}
 .product-topbar__tag{font-size:.55rem;padding:5px 8px}
 .product-topbar__identity small{max-width:180px}
}
@media(prefers-reduced-motion:reduce){
 *,*::before,*::after{scroll-behavior:auto!important;transition:none!important;animation:none!important}
}


/* GradeHelperAI-inspired premium product experience */
:root{
  --gh-navy:#123B70;
  --gh-blue:#2878D0;
  --gh-blue-deep:#1E5FA8;
  --gh-gold:#F4A62A;
  --gh-ink:#26384D;
  --gh-muted:#697B90;
  --gh-line:#E3EBF4;
  --gh-canvas:#F4F7FB;
}
html,body,[class*="css"]{font-family:"DM Sans",Inter,Arial,sans-serif!important}
h1,h2,h3,h4,[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3{font-family:"Manrope","DM Sans",sans-serif!important;letter-spacing:-.025em}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  background:radial-gradient(ellipse at 92% 0%,rgba(40,120,208,.055),transparent 30%),linear-gradient(180deg,#F8FBFF 0%,var(--gh-canvas) 100%)!important;
  color:var(--gh-ink)!important;
}
[data-testid="stHeader"]{background:rgba(248,251,255,.88)!important;border-bottom:1px solid rgba(227,235,244,.72)!important;backdrop-filter:blur(14px)}
.block-container{max-width:1560px!important;padding:1.25rem clamp(1rem,2.2vw,2.15rem) 3.2rem!important}
[data-testid="stSidebar"]{
  background:#FFFFFF!important;
  border-right:1px solid var(--gh-line)!important;
  box-shadow:8px 0 24px rgba(18,59,112,.035)!important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:#FFFFFF!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li{
  color:var(--gh-ink)!important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:var(--gh-muted)!important}
[data-testid="stSidebar"] hr{border-color:var(--gh-line)!important}
[data-testid="stSidebar"] .product-brand{
  background:linear-gradient(135deg,#FFFFFF 0%,#F4F8FD 100%)!important;
  border:1px solid var(--gh-line)!important;
  border-radius:16px!important;
  box-shadow:0 8px 22px rgba(18,59,112,.055)!important;
}
[data-testid="stSidebar"] .product-mark{
  background:linear-gradient(145deg,var(--gh-blue),var(--gh-navy))!important;
  color:#FFFFFF!important;
  box-shadow:0 7px 18px rgba(40,120,208,.22)!important;
}
[data-testid="stSidebar"] .product-copy strong{color:var(--gh-navy)!important;font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stSidebar"] .product-copy span{color:var(--gh-muted)!important}
[data-testid="stSidebar"] .product-index{color:var(--gh-blue)!important;border-left-color:var(--gh-line)!important}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]{gap:5px!important}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label{
  width:100%!important;
  padding:9px 11px!important;
  margin:1px 0!important;
  border:1px solid transparent!important;
  border-radius:11px!important;
  background:transparent!important;
  transition:background .16s ease,border-color .16s ease,transform .16s ease!important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:hover{
  background:#F4F8FD!important;border-color:#E5EEF8!important;transform:translateX(1px)
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:has(input:checked){
  background:#EAF3FF!important;
  border-color:#D7E8FA!important;
  box-shadow:inset 3px 0 0 var(--gh-blue)!important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{color:#52677F!important;font-size:.84rem!important;font-weight:620!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p{color:var(--gh-navy)!important;font-weight:760!important}
[data-testid="stSidebar"] [data-baseweb="select"]>div{
  background:#FFFFFF!important;border:1px solid #DCE6F0!important;border-radius:10px!important;color:var(--gh-ink)!important
}
[data-testid="stSidebar"] .stButton>button,
[data-testid="stSidebar"] .stDownloadButton>button{
  background:#F1F6FC!important;color:var(--gh-navy)!important;border:1px solid #D7E5F4!important;border-radius:11px!important;font-weight:700!important
}
[data-testid="stSidebar"] .stButton>button:hover,
[data-testid="stSidebar"] .stDownloadButton>button:hover{
  background:#E6F1FD!important;border-color:#BFD7F1!important;box-shadow:0 6px 16px rgba(40,120,208,.10)!important
}
.hero{
  position:relative!important;isolation:isolate!important;overflow:hidden!important;
  border:1px solid rgba(255,255,255,.22)!important;border-radius:24px!important;
  padding:2.15rem 2.35rem!important;margin-bottom:1.15rem!important;
  background:radial-gradient(circle at 88% 18%,rgba(244,166,42,.22),transparent 24%),linear-gradient(118deg,#123B70 0%,#1D5794 66%,#2878D0 115%)!important;
  box-shadow:0 18px 42px rgba(18,59,112,.15)!important;
}
.hero .eyebrow{color:#F8D99F!important;font-weight:800!important;letter-spacing:.16em!important}
.hero h1{font-family:"Manrope","DM Sans",sans-serif!important;color:#FFFFFF!important;letter-spacing:-.045em!important;line-height:1.08!important}
.hero p{color:#E5EFFA!important;line-height:1.68!important}
.hero .chips span,.hero .hero-chip{border-color:rgba(255,255,255,.25)!important;background:rgba(255,255,255,.09)!important;backdrop-filter:blur(10px)}
.product-topbar{
  background:rgba(255,255,255,.94)!important;border:1px solid var(--gh-line)!important;border-radius:15px!important;
  box-shadow:0 7px 20px rgba(18,59,112,.045)!important;
}
.product-topbar__mark{background:linear-gradient(145deg,var(--gh-blue),var(--gh-navy))!important;color:#FFFFFF!important}
.product-topbar__identity strong{color:var(--gh-navy)!important}
.product-topbar__identity small{color:var(--gh-muted)!important}
.section-kicker,.kicker{color:var(--gh-blue)!important;letter-spacing:.14em!important}
.section-title{font-family:"Manrope","DM Sans",sans-serif!important;color:var(--gh-navy)!important}
.section-copy{color:var(--gh-muted)!important}
[data-testid="stMetric"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:17px!important;
  padding:15px 17px!important;box-shadow:0 5px 17px rgba(18,59,112,.045)!important;
  transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease!important;
}
[data-testid="stMetric"]:hover{
  transform:translateY(-2px);border-color:#C9DDF2!important;box-shadow:0 12px 26px rgba(18,59,112,.085)!important
}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] p{color:var(--gh-muted)!important;font-weight:650!important}
[data-testid="stMetricValue"]{color:var(--gh-navy)!important;font-family:"Manrope","DM Sans",sans-serif!important;font-weight:800!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],[data-testid="stTable"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:16px!important;
  box-shadow:0 5px 18px rgba(18,59,112,.035)!important;
}
[data-testid="stTabs"] [data-baseweb="tab-list"]{
  gap:6px!important;padding:5px!important;background:#EAF1F8!important;border:0!important;border-radius:13px!important
}
[data-testid="stTabs"] button[role="tab"]{
  border:0!important;border-radius:9px!important;padding:.62rem .95rem!important;
  color:#60758C!important;font-weight:680!important;transition:background .16s ease,color .16s ease!important
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{
  background:#FFFFFF!important;color:var(--gh-navy)!important;box-shadow:0 2px 8px rgba(18,59,112,.09)!important
}
.stButton>button,.stDownloadButton>button{
  min-height:2.55rem!important;border-radius:11px!important;font-weight:700!important;
  border:1px solid #D5E4F3!important;background:#F1F6FC!important;color:var(--gh-navy)!important;
  transition:transform .16s ease,box-shadow .16s ease,background .16s ease!important
}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(110deg,#2878D0,#1F5FA8)!important;color:#FFFFFF!important;border:0!important;
  box-shadow:0 7px 18px rgba(40,120,208,.19)!important
}
.stButton>button:hover,.stDownloadButton>button:hover{
  transform:translateY(-1px)!important;box-shadow:0 8px 19px rgba(18,59,112,.12)!important;border-color:#BFD6EE!important
}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{
  background:linear-gradient(110deg,#1F6CBF,#174F91)!important;color:#FFFFFF!important
}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,[data-baseweb="select"]>div{
  border-radius:10px!important;border-color:#D9E4EF!important;background:#FFFFFF!important
}
[data-testid="stTextInput"] input:focus,[data-testid="stTextArea"] textarea:focus,[data-testid="stNumberInput"] input:focus{
  border-color:var(--gh-blue)!important;box-shadow:0 0 0 3px rgba(40,120,208,.12)!important
}
div[data-testid="stExpander"],[data-testid="stForm"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:14px!important
}
.notice,.callout{
  border:1px solid #D7E7F7!important;background:#EEF6FF!important;color:#31516F!important;border-radius:13px!important
}
.footer{border-top:1px solid var(--gh-line)!important;color:var(--gh-muted)!important}
button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid rgba(40,120,208,.30)!important;outline-offset:2px}
@media(max-width:900px){
  .block-container{padding-left:1rem!important;padding-right:1rem!important}
  .hero{padding:1.55rem!important;border-radius:18px!important}
}
@media(max-width:600px){
  .block-container{padding-top:.8rem!important}
  .hero h1{font-size:1.95rem!important}
  .section-title{font-size:1.2rem!important}
  [data-testid="stMetric"]{padding:11px!important}
  [data-testid="stTabs"] [data-baseweb="tab-list"]{overflow-x:auto!important}
}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{scroll-behavior:auto!important;transition:none!important;animation:none!important}
}


/* Accessibility contrast repair: keep every label readable on the light workspace. */
:root{
  --gh-ink:#1f2f43;
  --gh-muted:#53657a;
  --gh-subtle:#5d6f83;
}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  color:#26384d!important;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{
  color:#53657a!important;
  opacity:1!important;
  filter:none!important;
}
[data-testid="stSidebar"]{
  background:#ffffff!important;
  color:#26384d!important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] [data-testid="stRadio"] label p,
[data-testid="stSidebar"] [data-testid="stSlider"] label,
[data-testid="stSidebar"] [data-testid="stNumberInput"] label,
[data-testid="stSidebar"] [data-testid="stSelectbox"] label,
[data-testid="stSidebar"] [data-testid="stTextInput"] label{
  color:#33465c!important;
  opacity:1!important;
}
[data-testid="stSidebar"] .product-copy strong{
  color:#123b70!important;
}
[data-testid="stSidebar"] .product-copy span{
  color:#53657a!important;
  opacity:1!important;
}
[data-testid="stSidebar"] .product-index{
  color:#2878d0!important;
}
[data-testid="stSidebar"] .product-mark{
  color:#ffffff!important;
}
[data-testid="stSidebar"] [data-baseweb="select"]>div{
  background:#ffffff!important;
  border-color:#d6e1ec!important;
  color:#26384d!important;
}
[data-testid="stSidebar"] [data-baseweb="select"] *{
  color:#26384d!important;
}
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea{
  color:#26384d!important;
  -webkit-text-fill-color:#26384d!important;
}
[data-testid="stSidebar"] input::placeholder,
[data-testid="stSidebar"] textarea::placeholder{
  color:#718096!important;
  -webkit-text-fill-color:#718096!important;
  opacity:1!important;
}
/* Primary actions always use white text on a saturated blue surface. */
.stButton>button[kind="primary"],
.stButton>button[data-testid*="primary"],
.stFormSubmitButton>button[kind="primary"],
.stFormSubmitButton>button[data-testid*="primary"],
[data-testid="stBaseButton-primary"],
button[data-testid*="BaseButton-primary"],
[data-testid="stSidebar"] .stButton>button[kind="primary"],
[data-testid="stSidebar"] .stButton>button[data-testid*="primary"]{
  background:linear-gradient(110deg,#2878d0,#174f91)!important;
  color:#ffffff!important;
  -webkit-text-fill-color:#ffffff!important;
  border:1px solid transparent!important;
  font-weight:750!important;
}
.stButton>button[kind="primary"] *,
.stButton>button[data-testid*="primary"] *,
.stFormSubmitButton>button[kind="primary"] *,
[data-testid="stBaseButton-primary"] *,
button[data-testid*="BaseButton-primary"] *{
  color:inherit!important;
  -webkit-text-fill-color:inherit!important;
}
.stButton>button[kind="primary"]:hover,
.stButton>button[data-testid*="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover{
  background:linear-gradient(110deg,#1f6bbd,#123f78)!important;
  color:#ffffff!important;
}
/* Secondary buttons remain pale with dark, readable labels. */
.stButton>button:not([kind="primary"]):not([data-testid*="primary"]),
.stDownloadButton>button,
.stFormSubmitButton>button:not([kind="primary"]):not([data-testid*="primary"]){
  color:#23466b!important;
  -webkit-text-fill-color:#23466b!important;
}
.stButton>button:not([kind="primary"]):not([data-testid*="primary"]) *,
.stDownloadButton>button *,
.stFormSubmitButton>button:not([kind="primary"]):not([data-testid*="primary"]) *{
  color:inherit!important;
  -webkit-text-fill-color:inherit!important;
}
/* Form values, placeholders, dropdowns, radios and checkboxes. */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input,
[data-baseweb="select"]>div{
  color:#26384d!important;
  -webkit-text-fill-color:#26384d!important;
  opacity:1!important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stNumberInput"] input::placeholder{
  color:#718096!important;
  -webkit-text-fill-color:#718096!important;
  opacity:1!important;
}
[data-testid="stRadio"] label,
[data-testid="stRadio"] label p,
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p,
[data-testid="stSelectbox"] label,
[data-testid="stMultiSelect"] label,
[data-testid="stSlider"] label,
[data-testid="stNumberInput"] label,
[data-testid="stTextInput"] label,
[data-testid="stTextArea"] label{
  color:#33465c!important;
  opacity:1!important;
}
/* Tables and dataframe cells use dark text on light surfaces. */
[data-testid="stDataFrame"],
[data-testid="stTable"]{
  color:#26384d!important;
  --gdg-text-dark:#26384d;
  --gdg-text-medium:#53657a;
  --gdg-bg-cell:#ffffff;
  --gdg-bg-header:#edf3f9;
  --gdg-accent-color:#2878d0;
}
/* Alerts, expanders and code blocks have explicit foreground colours. */
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *{
  color:#33465c!important;
  opacity:1!important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary *{
  color:#26384d!important;
}
[data-testid="stCode"] pre,
[data-testid="stCode"] code{
  color:#e7eff8!important;
}
[data-testid="stMarkdownContainer"] a{
  color:#1f65ad!important;
  text-decoration-color:rgba(31,101,173,.45);
}
[data-testid="stMarkdownContainer"] a:hover{
  color:#12477f!important;
}
[data-testid="stTabs"] button[role="tab"]{
  color:#53657a!important;
  opacity:1!important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{
  color:#123b70!important;
}


/* Final portfolio accessibility layer: explicit light-surface contrast for Streamlit widgets. */
:root{color-scheme:light}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{color:#26384D!important}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] *,
[data-testid="stMain"] label{color:#33465C!important;opacity:1!important}
[data-testid="stMain"] .hero h1,[data-testid="stMain"] .hero h2,[data-testid="stMain"] .hero h3,
[data-testid="stMain"] .hero p,[data-testid="stMain"] .hero span,[data-testid="stMain"] .hero strong,
[data-testid="stMain"] .hero small{color:#FFFFFF!important}
[data-testid="stSidebar"],[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:#FFFFFF!important;color:#26384D!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label,[data-testid="stSidebar"] label *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{color:#33465C!important;opacity:1!important}
[data-baseweb="select"]>div{background:#FFFFFF!important;color:#26384D!important;border-color:#D6E1EC!important}
[data-baseweb="select"] input,[data-baseweb="select"] [role="combobox"],[data-baseweb="select"] span,[data-baseweb="select"] div{color:#26384D!important;-webkit-text-fill-color:#26384D!important;opacity:1!important}
[data-baseweb="select"] svg{fill:#53657A!important;color:#53657A!important}
[data-baseweb="popover"],[data-baseweb="popover"]>div,[data-baseweb="menu"],[role="listbox"]{background:#FFFFFF!important;color:#26384D!important}
[role="option"],[role="listbox"] [role="option"]{background:#FFFFFF!important;color:#26384D!important;-webkit-text-fill-color:#26384D!important;opacity:1!important}
[role="option"]:hover,[role="option"][aria-selected="true"],[role="option"][data-highlighted="true"]{background:#EAF3FF!important;color:#123B70!important;-webkit-text-fill-color:#123B70!important}
[role="option"] *{color:inherit!important;-webkit-text-fill-color:inherit!important}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stDateInput"] input{background:#FFFFFF!important;color:#26384D!important;-webkit-text-fill-color:#26384D!important;border-color:#D6E1EC!important}
[data-testid="stTextInput"] input::placeholder,[data-testid="stNumberInput"] input::placeholder,[data-testid="stTextArea"] textarea::placeholder{color:#718096!important;-webkit-text-fill-color:#718096!important;opacity:1!important}
[data-testid="stAlert"],[data-testid="stAlert"]>div{background:#EEF6FF!important;color:#24425E!important;border-color:#CFE0F2!important}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *,
[data-testid="stAlert"] p,[data-testid="stAlert"] span{color:#24425E!important;-webkit-text-fill-color:#24425E!important;opacity:1!important}
.notice,.callout{background:#EEF6FF!important;color:#31516F!important;border:1px solid #D7E7F7!important}
.notice *,.callout *{color:#31516F!important;opacity:1!important}
[data-testid="stExpander"],[data-testid="stExpander"] details,[data-testid="stForm"]{background:#FFFFFF!important;color:#26384D!important}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"],[data-testid="stExpander"] [data-testid="stMarkdownContainer"] *{color:#26384D!important;opacity:1!important}
.stButton>button[kind="primary"],.stButton>button[data-testid*="primary"],.stFormSubmitButton>button[kind="primary"],[data-testid="stBaseButton-primary"]{background:#2878D0!important;color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important;border-color:#2878D0!important}
.stButton>button:not([kind="primary"]),.stDownloadButton>button,.stFormSubmitButton>button:not([kind="primary"]){background:#F1F6FC!important;color:#23466B!important;-webkit-text-fill-color:#23466B!important;border-color:#D5E4F3!important}
.stButton>button:disabled,.stDownloadButton>button:disabled{background:#F1F4F7!important;color:#718096!important;-webkit-text-fill-color:#718096!important}
[data-testid="stDataFrame"],[data-testid="stTable"]{--gdg-text-dark:#26384D;--gdg-text-medium:#53657A;--gdg-bg-cell:#FFFFFF;--gdg-bg-header:#EDF3F9;--gdg-accent-color:#2878D0}


/* Portfolio-wide accessibility repair: explicit contrast for Streamlit and BaseWeb widgets. */
:root { color-scheme: light; --portfolio-ink:#26384D; --portfolio-muted:#53657A; --portfolio-border:#D9E4EF; }
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"],.stApp{color:var(--portfolio-ink)!important}
[data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,[data-testid="stWidgetLabel"],[data-testid="stWidgetLabel"] *,[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p,[data-testid="stMetricLabel"],[data-testid="stMetricValue"],label{color:var(--portfolio-ink)!important;opacity:1!important}
.hero,.hero *{color:#FFFFFF}.hero p{color:#E5EFFA!important}.hero .eyebrow{color:#F8D99F!important}
[data-testid="stSidebar"],[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:#FFFFFF!important;color:var(--portfolio-ink)!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,[data-testid="stSidebar"] [data-testid="stWidgetLabel"],[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,[data-testid="stSidebar"] label,[data-testid="stSidebar"] label *,[data-testid="stSidebar"] [data-testid="stCaptionContainer"],[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{color:var(--portfolio-ink)!important;opacity:1!important}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{color:var(--portfolio-muted)!important}
[data-testid="stSidebar"] .product-copy strong{color:#123B70!important}[data-testid="stSidebar"] .product-copy span{color:#53657A!important}[data-testid="stSidebar"] .product-index{color:#2878D0!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{color:#33465C!important}[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p{color:#123B70!important}
[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stMultiSelect"] [data-baseweb="select"]>div,[data-baseweb="select"]>div{background:#FFFFFF!important;color:var(--portfolio-ink)!important;border-color:var(--portfolio-border)!important}
[data-testid="stSelectbox"] [data-baseweb="select"] *,[data-testid="stMultiSelect"] [data-baseweb="select"] *,[data-baseweb="select"] input,[data-baseweb="select"] [role="combobox"]{color:var(--portfolio-ink)!important;-webkit-text-fill-color:var(--portfolio-ink)!important}
[data-baseweb="popover"],[data-baseweb="popover"]>div,[data-baseweb="menu"],ul[role="listbox"]{background:#FFFFFF!important;color:var(--portfolio-ink)!important}
[data-baseweb="popover"] *,[data-baseweb="menu"] *,[role="listbox"] *,[role="option"]{color:var(--portfolio-ink)!important;-webkit-text-fill-color:var(--portfolio-ink)!important}
[role="option"]:hover,[role="option"][aria-selected="true"]{background:#EAF3FF!important;color:#123B70!important}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stDateInput"] input{background:#FFFFFF!important;color:var(--portfolio-ink)!important;-webkit-text-fill-color:var(--portfolio-ink)!important;border-color:var(--portfolio-border)!important}
[data-testid="stTextInput"] input::placeholder,[data-testid="stNumberInput"] input::placeholder,[data-testid="stTextArea"] textarea::placeholder{color:#718096!important;-webkit-text-fill-color:#718096!important;opacity:1!important}
[data-testid="stAlert"]{background:#EEF6FF!important;border:1px solid #CFE0F2!important;color:#294967!important}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *,[data-testid="stAlert"] p,[data-testid="stAlert"] span{color:#294967!important;-webkit-text-fill-color:#294967!important;opacity:1!important}
.notice,.callout{background:#EEF6FF!important;color:#294967!important;border:1px solid #CFE0F2!important}.notice *,.callout *{color:#294967!important}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button{background:#F1F6FC!important;color:#123B70!important;-webkit-text-fill-color:#123B70!important;border:1px solid #D5E4F3!important}
.stButton>button[kind="primary"],.stButton>button[data-testid*="primary"],.stFormSubmitButton>button[kind="primary"],[data-testid="stBaseButton-primary"]{background:#2878D0!important;color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important;border-color:#2878D0!important}
.stButton>button:disabled,.stDownloadButton>button:disabled{background:#F1F4F7!important;color:#7A8796!important;-webkit-text-fill-color:#7A8796!important}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *,[data-testid="stTabs"] button[role="tab"]{color:#33465C!important;opacity:1!important}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:#123B70!important}
[data-testid="stDataFrame"],[data-testid="stTable"]{--gdg-text-dark:#26384D;--gdg-text-medium:#53657A;--gdg-bg-cell:#FFFFFF;--gdg-bg-header:#EDF3F9;--gdg-accent-color:#2878D0}
[data-testid="stCode"] pre,[data-testid="stCode"] code{background:#14243A!important;color:#E7EFF8!important}

</style>
""",unsafe_allow_html=True)

def section(kicker: str,title: str,copy: str) -> None:
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div><div class="section-copy">{copy}</div>',unsafe_allow_html=True)

def style_chart(fig: go.Figure,height: int=360) -> go.Figure:
    fig.update_layout(template="portfolio_modern",height=height,margin=dict(l=12,r=12,t=55,b=12),
        paper_bgcolor="rgba(255,255,255,0)",plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="Arial, sans-serif",color="#53647a",size=12),
        title=dict(font=dict(size=14,color="#1d2c43"),x=.02,xanchor="left"))
    fig.update_xaxes(showgrid=False,linecolor="#e6ebf2")
    fig.update_yaxes(gridcolor="#edf1f6",zeroline=False)
    return fig

PRESETS = {
    "Balanced collaboration": {
        "n_clients": 6, "rounds": 12, "local_epochs": 2, "alpha": 5.0,
        "algorithm": "FedAvg", "dp_enabled": False, "noise_multiplier": 1.5,
        "clip_norm": 1.0, "secure_aggregation": True, "seed": 42,
    },
    "Heterogeneous clients": {
        "n_clients": 8, "rounds": 16, "local_epochs": 2, "alpha": 0.2,
        "algorithm": "FedProx", "dp_enabled": False, "noise_multiplier": 1.5,
        "clip_norm": 1.0, "secure_aggregation": True, "seed": 42,
    },
    "Privacy stress test": {
        "n_clients": 6, "rounds": 8, "local_epochs": 1, "alpha": 0.4,
        "algorithm": "FedAvg", "dp_enabled": True, "noise_multiplier": 2.5,
        "clip_norm": 1.0, "secure_aggregation": True, "seed": 42,
    },
}


def apply_preset(name: str) -> None:
    """Apply a complete experiment preset and immediately run it."""
    preset = PRESETS[name]
    for key, value in preset.items():
        st.session_state[key] = value
    st.session_state["run_requested"] = True


with st.sidebar:
    st.markdown(
        """<div class="product-brand"><div class="product-mark">◎</div><div class="product-copy"><strong>FEDERATE AI</strong><span>PRIVACY-PRESERVING INTELLIGENCE</span></div><div class="product-index">07</div></div>""",
        unsafe_allow_html=True,
    )
    st.caption("Privacy-preserving research workbench")
    st.divider()
    st.markdown("### QUICK EXPERIMENTS")
    st.caption("Choose a preset to configure and run a complete experiment.")
    st.button("Balanced collaboration", use_container_width=True,
              on_click=apply_preset, args=("Balanced collaboration",))
    st.button("Heterogeneous clients", use_container_width=True,
              on_click=apply_preset, args=("Heterogeneous clients",))
    st.button("Privacy stress test", use_container_width=True,
              on_click=apply_preset, args=("Privacy stress test",))
    st.divider()
    st.markdown("### EXPERIMENT DESIGN")
    n_clients=st.slider("Participating clients",3,10,6,key="n_clients")
    rounds=st.slider("Communication rounds",4,20,12,key="rounds")
    local_epochs=st.slider("Local epochs per round",1,4,2,key="local_epochs")
    alpha=st.select_slider("Client data heterogeneity",options=[0.1,0.2,0.4,0.7,1.0,2.0,5.0,10.0],value=0.4,key="alpha",
        help="Lower values create stronger label skew; higher values approach IID partitions.")
    algorithm=st.selectbox("Federated optimiser",["FedAvg","FedProx"],key="algorithm")
    st.divider()
    st.markdown("### PRIVACY CONTROLS")
    dp_enabled=st.toggle("Enable gradient clipping + noise",value=False,key="dp_enabled")
    noise_multiplier=st.slider("Gaussian noise multiplier",0.5,4.0,1.5,0.1,key="noise_multiplier",disabled=not dp_enabled)
    clip_norm=st.slider("Per-example clipping norm",0.25,3.0,1.0,0.25,key="clip_norm",disabled=not dp_enabled)
    secure_aggregation=st.toggle("Demonstrate pairwise mask cancellation",value=True,key="secure_aggregation")
    seed=st.number_input("Experiment seed",min_value=1,max_value=99999,value=42,step=1,key="seed")
    st.divider()
    run=st.button("Run configured experiment",type="primary",use_container_width=True)
    st.caption("Small synthetic workload · CPU-only · No cloud compute required")
    st.markdown("[GitHub repository ↗](https://github.com/trevorsixey-svg/federated-learning-privacy-platform)")

config={"n_clients":n_clients,"rounds":rounds,"local_epochs":local_epochs,"alpha":alpha,"algorithm":algorithm,
    "dp_enabled":dp_enabled,"noise_multiplier":noise_multiplier,"clip_norm":clip_norm,
    "secure_aggregation":secure_aggregation,"seed":int(seed)}
config_key=json.dumps(config,sort_keys=True)
should_run = bool(run) or bool(st.session_state.get("run_requested", False)) or "federated_result" not in st.session_state
st.session_state["run_requested"] = False
if should_run:
    with st.spinner("Coordinating clients, training local models and aggregating updates..."):
        st.session_state.federated_result=run_experiment(**config)
        st.session_state.federated_config=config_key
        st.success("Experiment completed. Results and diagnostics have been refreshed.")
elif st.session_state.get("federated_config")!=config_key:
    st.info("Experiment settings have changed. Select **Run configured experiment** or choose a quick experiment preset.")

result=st.session_state.federated_result
summary=result["summary"]
history=result["history"]
profile=result["client_profile"]
comparison=result["comparison"]
federated=summary["federated_metrics"]
central=summary["centralised_metrics"]
privacy=summary["privacy"]

st.markdown(
    """<div class="product-topbar">
      <div class="product-topbar__left">
        <span class="product-topbar__mark">◎</span>
        <span class="product-topbar__identity">
          <strong>FEDERATE AI</strong>
          <small>PRIVACY-PRESERVING INTELLIGENCE</small>
        </span>
      </div>
      <div class="product-topbar__right">
        <span class="product-topbar__tag"><span class="product-topbar__dot"></span> INTERACTIVE WORKSPACE</span>
        <span class="product-topbar__index">PORTFOLIO / 07 OF 10</span>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

st.markdown("""<section class="hero"><div class="eyebrow">DISTRIBUTED MACHINE LEARNING · PRIVACY ENGINEERING · RESEARCH</div>
<h1>FEDERATE AI</h1><p>Collaborative intelligence without centralising raw training data. Explore client heterogeneity, federated optimisation, gradient privacy and communication-round convergence in one reproducible laboratory.</p>
<div class="chips"><span>FedAvg + FedProx</span><span>Client-level simulation</span><span>Differential privacy</span><span>Reproducible experiments</span></div></section>""",unsafe_allow_html=True)
st.markdown('<div class="callout"><strong>Research-use notice:</strong> This application uses synthetic data. Its pairwise-mask feature is an arithmetic demonstration, not production cryptographic secure aggregation. The privacy estimate is conditional on the documented Gaussian RDP assumptions and is not a certification.</div>',unsafe_allow_html=True)

with st.sidebar:
    st.divider()
    st.markdown("### WORKSPACE NAVIGATION")
    page=st.radio("Navigate",["Executive overview","Federation laboratory","Privacy laboratory","Privacy–utility sweep","Client diagnostics","Research & exports"],key="page",label_visibility="collapsed")

if page=="Executive overview":
    section("01 / COMMAND CENTRE","Federated learning at a glance","A live summary of the current experiment, with a centralised reference for context.")
    metrics=st.columns(4)
    metrics[0].metric("Participating clients",summary["n_clients"])
    metrics[1].metric("Communication rounds",summary["rounds"])
    metrics[2].metric("Federated ROC-AUC",f"{federated['roc_auc']:.3f}")
    metrics[3].metric("Average precision",f"{federated['average_precision']:.3f}")
    a,b=st.columns([1.15,.85])
    fig=px.line(history,x="round",y=["roc_auc","average_precision"],markers=True,title="Global model convergence",color_discrete_sequence=["#315fbd","#149b91"])
    fig.update_layout(yaxis_title="Holdout metric",xaxis_title="Communication round",legend_title="")
    a.plotly_chart(style_chart(fig,390),use_container_width=True)
    fig=px.bar(comparison,x="approach",y=["roc_auc","average_precision","f1"],barmode="group",title="Federated vs centralised reference",color_discrete_sequence=["#315fbd","#149b91","#d69e36"])
    b.plotly_chart(style_chart(fig,390),use_container_width=True)
    st.dataframe(comparison.round(4),use_container_width=True,hide_index=True)
    st.caption(f"Experiment runtime: {summary['runtime_seconds']:.2f} seconds · Seed: {summary['seed']}")
elif page=="Federation laboratory":
    section("02 / FEDERATION LAB","Distributed optimisation experiments","Inspect communication-round performance, client heterogeneity and the aggregation protocol.")
    left,right=st.columns(2)
    left.metric("Federated optimiser",summary["algorithm"])
    right.metric("Partition regime",summary["partition_type"])
    st.plotly_chart(style_chart(px.line(history,x="round",y=["accuracy","f1","roc_auc"],markers=True,title="Performance by communication round",color_discrete_sequence=["#315fbd","#149b91","#d69e36"]),390),use_container_width=True)
    st.markdown("#### Aggregation protocol")
    st.markdown("Each client trains on its own partition and returns a model delta. The coordinator computes a sample-count-weighted update. "+("Pairwise masks are added and cancel in the aggregate in this single-process demonstration." if summary["secure_aggregation_demo"] else "Plain weighted FedAvg aggregation is used."))
    st.dataframe(comparison.round(4),use_container_width=True,hide_index=True)
elif page=="Privacy laboratory":
    section("03 / PRIVACY ENGINEERING","Privacy–utility analysis","Inspect clipping, Gaussian perturbation and the stated RDP composition estimate.")
    if privacy["enabled"]:
        p=st.columns(4)
        p[0].metric("Epsilon estimate",f"{privacy['epsilon_estimate']:.2f}")
        p[1].metric("Delta",f"{privacy['delta']:.0e}")
        p[2].metric("Noise multiplier",f"{privacy['noise_multiplier']:.2f}")
        p[3].metric("Composed steps",privacy["composed_steps"])
        noise_values=[0.5,0.75,1.0,1.25,1.5,2.0,2.5,3.0,3.5,4.0]
        curve=pd.DataFrame({"noise_multiplier":noise_values,"epsilon_estimate":[gaussian_rdp_epsilon(value,privacy["composed_steps"],privacy["delta"]) for value in noise_values]})
        st.plotly_chart(style_chart(px.line(curve,x="noise_multiplier",y="epsilon_estimate",markers=True,title="Illustrative privacy budget vs Gaussian noise",color_discrete_sequence=["#149b91"]),360),use_container_width=True)
        st.info(privacy["interpretation"])
    else:
        st.warning("Differential privacy is disabled for this run. Enable gradient clipping and noise in the sidebar, then rerun the experiment.")
    st.markdown("#### Privacy mechanism")
    st.markdown("Per-example gradients are clipped to the configured L2 norm before Gaussian noise is added to each client's mean gradient. The displayed estimate uses Gaussian RDP composition without sampling amplification and assumes replace-one-record adjacency.")
elif page=="Privacy–utility sweep":
    section(
        "04 / EXPERIMENT DESIGN",
        "Privacy–utility frontier",
        "Run matched federated experiments across Gaussian noise multipliers to quantify the trade-off between model utility and the simulator's stated privacy estimate.",
    )
    noise_options=[0.0,0.25,0.5,0.75,1.0,1.25,1.5,2.0,2.5,3.0,4.0]
    noise_levels=st.multiselect(
        "Noise multipliers to compare",
        options=noise_options,
        default=[0.0,0.5,1.0,1.5,2.0],
        help="Zero is the non-DP reference. Positive values enable clipping and Gaussian noise.",
    )
    st.caption(
        f"Matched configuration: {config['algorithm']} · {config['n_clients']} clients · "
        f"{config['rounds']} rounds · {config['local_epochs']} local epochs · "
        f"Dirichlet alpha {config['alpha']} · seed {config['seed']}."
    )
    if st.button("Run matched privacy–utility sweep",type="primary",disabled=not noise_levels):
        with st.spinner("Running matched client partitions across selected privacy settings..."):
            st.session_state.privacy_sweep=run_privacy_sweep(
                noise_multipliers=noise_levels,
                n_clients=config["n_clients"],
                rounds=config["rounds"],
                local_epochs=config["local_epochs"],
                alpha=config["alpha"],
                algorithm=config["algorithm"],
                clip_norm=config["clip_norm"],
                secure_aggregation=config["secure_aggregation"],
                seed=config["seed"],
            )
            st.session_state.privacy_sweep_config=json.dumps(
                {"noise_levels":noise_levels,**config},sort_keys=True
            )
    sweep=st.session_state.get("privacy_sweep")
    if sweep is not None:
        sweep=sweep.sort_values("noise_multiplier")
        baseline=sweep[~sweep["dp_enabled"]]
        private=sweep[sweep["dp_enabled"]]
        baseline_accuracy=float(baseline.iloc[0]["accuracy"]) if not baseline.empty else float("nan")
        best_private=private.sort_values("accuracy",ascending=False).iloc[0] if not private.empty else None
        summary_metrics=st.columns(4)
        summary_metrics[0].metric("Settings compared",len(sweep))
        summary_metrics[1].metric("Non-DP reference",f"{baseline_accuracy:.3f}" if pd.notna(baseline_accuracy) else "—")
        summary_metrics[2].metric("Best DP accuracy",f"{float(best_private['accuracy']):.3f}" if best_private is not None else "—")
        summary_metrics[3].metric("Best DP epsilon",f"{float(best_private['epsilon_estimate']):.2f}" if best_private is not None else "—")

        left,right=st.columns(2)
        accuracy_chart=px.line(
            sweep,x="noise_multiplier",y=["accuracy","f1","roc_auc"],markers=True,
            title="Model utility as noise increases",
            labels={"noise_multiplier":"Gaussian noise multiplier","value":"Metric","variable":"Metric"},
            color_discrete_sequence=["#315fbd","#149b91","#d69e36"],
        )
        left.plotly_chart(style_chart(accuracy_chart,370),use_container_width=True)
        if not private.empty:
            frontier=px.scatter(
                private,x="epsilon_estimate",y="accuracy",color="noise_multiplier",
                size="f1",hover_data=["precision","recall","roc_auc","brier_score"],
                title="Privacy estimate vs predictive utility",
                labels={"epsilon_estimate":"Estimated epsilon (lower is more private)","accuracy":"Holdout accuracy"},
                color_continuous_scale="Tealgrn",
            )
            right.plotly_chart(style_chart(frontier,370),use_container_width=True)
        else:
            right.info("Select at least one positive noise multiplier to display the privacy–utility frontier.")
        st.markdown("### Matched experiment results")
        st.dataframe(sweep.round(4),use_container_width=True,hide_index=True)
        st.download_button(
            "Download privacy–utility experiment (CSV)",
            sweep.to_csv(index=False).encode("utf-8"),
            "federate_ai_privacy_utility_sweep.csv",
            "text/csv",
        )
        st.warning(
            "The epsilon values are simulator estimates under the documented Gaussian RDP composition and adjacency assumptions. "
            "They are not formal privacy guarantees or an independent privacy audit. Utility metrics are measured on the same synthetic holdout."
        )
    else:
        st.info("Choose noise multipliers and run the matched sweep to build a privacy–utility comparison.")
elif page=="Client diagnostics":
    section("05 / CLIENT DIAGNOSTICS","Data heterogeneity across participants","Inspect partition sizes and label prevalence without exposing client-level feature records.")
    a,b=st.columns(2)
    a.metric("Smallest client",f"{profile['records'].min():,} records")
    b.metric("Largest client",f"{profile['records'].max():,} records")
    fig=px.bar(profile,x="client",y="records",color="positive_rate",title="Client partition sizes and positive-label rate",color_continuous_scale=["#dbeafe","#149b91"])
    st.plotly_chart(style_chart(fig,370),use_container_width=True)
    st.dataframe(profile.round(3),use_container_width=True,hide_index=True)
    st.caption("The Dirichlet parameter controls label skew. Lower alpha generally increases variation in client label prevalence.")
else:
    section("05 / RESEARCH OUTPUTS","Reproducibility and experiment exports","Download metrics and inspect the configuration used for this run.")
    with st.expander("Full experiment configuration and summary",expanded=True):
        st.json(summary)
    st.download_button("Download round history",history.to_csv(index=False),"federated_round_history.csv","text/csv")
    st.download_button("Download client diagnostics",profile.to_csv(index=False),"client_diagnostics.csv","text/csv")
    st.download_button("Download model comparison",comparison.to_csv(index=False),"federated_centralised_comparison.csv","text/csv")
    st.download_button("Download experiment summary",json.dumps(summary,indent=2),"federated_experiment_summary.json","application/json")
st.markdown('<div class="footer"><strong>FEDERATE AI</strong> · Privacy-preserving collaborative intelligence · v1.0.0<br>Synthetic benchmark · Local simulation · Research prototype, not a production privacy service</div>',unsafe_allow_html=True)
