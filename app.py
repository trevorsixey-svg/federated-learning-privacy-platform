"""FEDERATE AI — privacy-preserving collaborative intelligence workbench."""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from federated_ai.privacy import gaussian_rdp_epsilon
from federated_ai.simulation import run_experiment

st.set_page_config(page_title="FEDERATE AI | Collaborative Intelligence",page_icon="◈",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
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
</style>
""",unsafe_allow_html=True)

def section(kicker: str,title: str,copy: str) -> None:
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div><div class="section-copy">{copy}</div>',unsafe_allow_html=True)

def style_chart(fig: go.Figure,height: int=360) -> go.Figure:
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=12,r=12,t=55,b=12),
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
    st.markdown("## ◈ FEDERATE AI")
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

st.markdown("""<section class="hero"><div class="eyebrow">DISTRIBUTED MACHINE LEARNING · PRIVACY ENGINEERING · RESEARCH</div>
<h1>FEDERATE AI</h1><p>Collaborative intelligence without centralising raw training data. Explore client heterogeneity, federated optimisation, gradient privacy and communication-round convergence in one reproducible laboratory.</p>
<div class="chips"><span>FedAvg + FedProx</span><span>Client-level simulation</span><span>Differential privacy</span><span>Reproducible experiments</span></div></section>""",unsafe_allow_html=True)
st.markdown('<div class="callout"><strong>Research-use notice:</strong> This application uses synthetic data. Its pairwise-mask feature is an arithmetic demonstration, not production cryptographic secure aggregation. The privacy estimate is conditional on the documented Gaussian RDP assumptions and is not a certification.</div>',unsafe_allow_html=True)

with st.sidebar:
    st.divider()
    st.markdown("### WORKSPACE NAVIGATION")
    page=st.radio("Navigate",["Executive overview","Federation laboratory","Privacy laboratory","Client diagnostics","Research & exports"],key="page",label_visibility="collapsed")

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
elif page=="Client diagnostics":
    section("04 / CLIENT DIAGNOSTICS","Data heterogeneity across participants","Inspect partition sizes and label prevalence without exposing client-level feature records.")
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
