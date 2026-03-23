"""
Bayesian Prior → Posterior Interactive Demo
OGZ2 – Lessenreeks C, Sessie 2

Run:  streamlit run bayesian_demo.py
"""

import numpy as np
import streamlit as st
from scipy import stats
import plotly.graph_objects as go

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Bayesiaanse Demo – OGZ2",
    page_icon="🎲",
    layout="wide",
)

# ── Colours ──────────────────────────────────────────────────
COL_PRIOR = "#534AB7"
COL_LIKE  = "#BA7517"
COL_POST  = "#0F6E56"

# ── Title ────────────────────────────────────────────────────
st.markdown("## Bayesiaanse updating: van prior naar posterior")
st.markdown(
    "Stel je voor dat je de **prevalentie van een aandoening** in een populatie wil schatten. "
    "Kies een **prior** (wat je al denkt te weten) en **screeningsdata** (hoeveel patiënten positief testten). "
    "Zie hoe de **posterior** (je bijgewerkte schatting) verandert."
)

# ── Sidebar controls ─────────────────────────────────────────
st.sidebar.header("① Prior verdeling")
st.sidebar.markdown("*Wat weet je al over de prevalentie vóór de screening?*")

prior_presets = {
    "Geen voorkennis (vlak)":        (1, 1),
    "Zwak: \"rond 50%\"":            (5, 5),
    "Sterk: \"rond 30%\"":           (15, 35),
    "Sterk: \"rond 70%\"":           (35, 15),
    "Expert: \"vrijwel zeker ~60%\"": (60, 40),
    "Aangepast (sliders)":           None,
}

prior_choice = st.sidebar.radio(
    "Kies een prior",
    list(prior_presets.keys()),
    index=0,
)

if prior_presets[prior_choice] is not None:
    prior_a, prior_b = prior_presets[prior_choice]
else:
    prior_mean_input = st.sidebar.slider(
        "Verwachte prevalentie", min_value=0.01, max_value=0.99, value=0.50, step=0.01,
        help="Waar verwacht je het gemiddelde van de verdeling? (0 = 0%, 1 = 100%)"
    )
    prior_strength_input = st.sidebar.slider(
        "Zekerheid (sterkte prior)", min_value=2, max_value=200, value=2, step=1,
        help="Hogere waarde = smallere verdeling = meer zekerheid. Komt overeen met α+β hypothetische observaties."
    )
    prior_a = prior_mean_input * prior_strength_input
    prior_b = (1 - prior_mean_input) * prior_strength_input

prior_strength = prior_a + prior_b
st.sidebar.info(f"**Effectieve prior steekproefgrootte:** α + β = {prior_strength:.1f}\n\n"
                f"De prior weegt even zwaar als {prior_strength:.1f} hypothetische observaties.")

st.sidebar.markdown("---")
st.sidebar.header("② Screeningsdata")
st.sidebar.markdown("*Hoeveel patiënten werden gescreend, en hoeveel testten positief?*")

data_presets = {
    "Kleine screening (n=10, 7 positief)":    (10, 7),
    "Matige screening (n=30, 21 positief)":   (30, 21),
    "Grote screening (n=100, 70 positief)":   (100, 70),
    "Enorme screening (n=500, 350 positief)": (500, 350),
    "Aangepast (sliders)":                    None,
}

data_choice = st.sidebar.radio(
    "Kies een dataset",
    list(data_presets.keys()),
    index=0,
)

if data_presets[data_choice] is not None:
    n, k = data_presets[data_choice]
else:
    n = st.sidebar.slider("Gescreende patiënten (n)", min_value=1, max_value=1000, value=30, step=1)
    k = st.sidebar.slider("Positief getest (k)", min_value=0, max_value=n, value=int(n * 0.7), step=1)

# ── Compute distributions ────────────────────────────────────
post_a = prior_a + k
post_b = prior_b + (n - k)

x = np.linspace(0.001, 0.999, 500)

prior_pdf = stats.beta.pdf(x, prior_a, prior_b)
post_pdf  = stats.beta.pdf(x, post_a, post_b)

# Datasignaal (scaled to match posterior peak for visual comparison)
like_raw = x**k * (1 - x)**(n - k)
like_max = like_raw.max()
if like_max > 0:
    like_scaled = like_raw / like_max * post_pdf.max() * 0.8
else:
    like_scaled = like_raw

# CrI
cri_low, cri_high = stats.beta.interval(0.95, post_a, post_b)

# ── Plot ─────────────────────────────────────────────────────
fig = go.Figure()

# Prior
fig.add_trace(go.Scatter(
    x=x, y=prior_pdf, mode="lines",
    name="Prior",
    line=dict(color=COL_PRIOR, width=3, dash="dash"),
    opacity=0.8,
))

# Datasignaal (scaled)
fig.add_trace(go.Scatter(
    x=x, y=like_scaled, mode="lines",
    name="Datasignaal (geschaald)",
    line=dict(color=COL_LIKE, width=2, dash="dot"),
    opacity=0.7,
))

# Posterior fill
fig.add_trace(go.Scatter(
    x=x, y=post_pdf, mode="lines",
    name="Posterior",
    line=dict(color=COL_POST, width=3.5),
    fill="tozeroy",
    fillcolor="rgba(15, 110, 86, 0.10)",
))

# CrI region
cri_mask = (x >= cri_low) & (x <= cri_high)
fig.add_trace(go.Scatter(
    x=x[cri_mask], y=post_pdf[cri_mask], mode="lines",
    name=f"95% CrI [{cri_low:.3f}, {cri_high:.3f}]",
    line=dict(color=COL_POST, width=0),
    fill="tozeroy",
    fillcolor="rgba(15, 110, 86, 0.25)",
    showlegend=True,
))

fig.update_layout(
    xaxis_title="θ (prevalentie)",
    yaxis_title="Densiteit",
    template="plotly_white",
    height=450,
    margin=dict(t=30, b=60, l=60, r=30),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0,
        font=dict(size=13),
    ),
    xaxis=dict(range=[0, 1], dtick=0.1),
    font=dict(family="Calibri, sans-serif", size=14),
)

st.plotly_chart(fig, use_container_width=True)

# ── Metric cards ─────────────────────────────────────────────
prior_mean = prior_a / (prior_a + prior_b)
data_prop  = k / n
post_mean  = post_a / (post_a + post_b)
pull       = post_mean - data_prop

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        label="Prior gemiddelde",
        value=f"{prior_mean:.3f}",
    )
with col2:
    st.metric(
        label="Data proportie (k/n)",
        value=f"{data_prop:.3f}",
    )
with col3:
    st.metric(
        label="Posterior gemiddelde",
        value=f"{post_mean:.3f}",
    )
with col4:
    st.metric(
        label="95% CrI",
        value=f"[{cri_low:.3f}, {cri_high:.3f}]",
    )
with col5:
    direction = "↑ richting prior" if pull > 0 else "↓ richting prior"
    st.metric(
        label="Prior invloed (Δ)",
        value=f"{pull:+.3f}",
        help=f"Hoeveel de posterior verschuift t.o.v. de ruwe dataproportie ({direction}). "
             f"Nul betekent dat de prior geen effect heeft.",
    )

# ── Formulas ─────────────────────────────────────────────────
st.markdown("---")

left, right = st.columns(2)

with left:
    st.markdown("##### Wat hier gebeurt")
    st.latex(
        r"\text{Posterior} \;\propto\; \underbrace{\text{Likelihood}}_{\text{datasignaal}} \;\times\; \text{Prior}"
    )
    st.latex(
        rf"\text{{Beta}}(\alpha={prior_a} + {k},\; \beta={prior_b} + {n - k})"
        rf"\;=\; \text{{Beta}}({post_a},\; {post_b})"
    )

with right:
    st.markdown("##### Wat te zien")
    st.markdown(
        "- **Vlakke prior** → posterior volgt de data.\n"
        "- **Sterke prior + weinig data** → prior domineert.\n"
        "- **Sterke prior + veel data** → data overweldigt de prior.\n"
        "- Dat laatste heet ***swamping of the prior***."
    )

# ── Sensitivity analysis ──────────────────────────────────────
with st.expander("🔍 Gevoeligheidsanalyse: wat als de prior anders was?"):
    st.markdown(
        "Dezelfde screeningsdata, drie verschillende priors. "
        "Zo zie je direct hoe gevoelig de posterior is voor de keuze van de prior."
    )

    sensitivity_priors = {
        "Vlak (geen voorkennis)": (1, 1),
        f"Gekozen prior ({prior_choice.split(':')[0]})": (prior_a, prior_b),
        "Sterk expert-prior (~60%)": (60, 40),
    }
    sens_colors = ["#AAAACC", COL_PRIOR, "#CC4444"]

    fig2 = go.Figure()

    for (label, (a, b)), color in zip(sensitivity_priors.items(), sens_colors):
        pa = a + k
        pb = b + (n - k)
        pdf = stats.beta.pdf(x, pa, pb)
        fig2.add_trace(go.Scatter(
            x=x, y=pdf, mode="lines",
            name=f"{label} → posterior gem. {pa/(pa+pb):.3f}",
            line=dict(color=color, width=2.5),
        ))

    # Data proportion reference line
    fig2.add_vline(
        x=data_prop, line_dash="dot", line_color=COL_LIKE,
        annotation_text=f"Data: {data_prop:.3f}",
        annotation_position="top right",
    )

    fig2.update_layout(
        xaxis_title="θ (prevalentie)",
        yaxis_title="Densiteit",
        template="plotly_white",
        height=350,
        margin=dict(t=20, b=60, l=60, r=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=12)),
        xaxis=dict(range=[0, 1], dtick=0.1),
        font=dict(family="Calibri, sans-serif", size=13),
    )

    st.plotly_chart(fig2, use_container_width=True)
