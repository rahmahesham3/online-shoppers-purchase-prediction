"""Look and feel for the app: colours, CSS, cards and chart styling.

Everything visual lives here so the page files stay about the story.
"""

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------- palette
INDIGO = "#4F46E5"
VIOLET = "#7C3AED"
SKY = "#0EA5E9"
MINT = "#10B981"
AMBER = "#F59E0B"
ROSE = "#F43F5E"
INK = "#0F172A"
MUTED = "#64748B"
GRID = "#E9ECF5"

MODEL_COLORS = {
    "Logistic Regression": "#6366F1",
    "Decision Tree": "#10B981",
    "Naive Bayes": "#F59E0B",
    "KNN": "#0EA5E9",
    "SVM": "#F43F5E",
}

REG_COLORS = {
    "Simple Linear (Attendance)": "#94A3B8",
    "Multiple Linear (all features)": "#4F46E5",
    "Polynomial (degree 2)": "#F59E0B",
}

FONT = "Inter, sans-serif"


def inject_css() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
  background:
    radial-gradient(1100px 520px at 8% -12%, #EEF2FF 0%, rgba(238,242,255,0) 62%),
    radial-gradient(900px 480px at 100% -6%, #ECFEFF 0%, rgba(236,254,255,0) 58%),
    #F7F8FC;
}
html, body, .stApp, [data-testid="stMarkdownContainer"] p { font-family: 'Inter', sans-serif; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E9ECF5; }

.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }

/* ---------------- hero ---------------- */
.hero {
  position: relative; overflow: hidden; border-radius: 26px; padding: 42px 40px 38px;
  color: #fff; margin-bottom: 26px;
  background: linear-gradient(120deg, #4338CA 0%, #6D28D9 34%, #0EA5E9 68%, #10B981 100%);
  background-size: 220% 220%;
  animation: drift 18s ease-in-out infinite;
  box-shadow: 0 28px 60px -28px rgba(67, 56, 202, .55);
}
@keyframes drift {
  0% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}
.hero h1 {
  font-family: 'Inter', sans-serif; font-weight: 800; font-size: 40px;
  line-height: 1.2; margin: 10px 0 6px; letter-spacing: -.5px;
}
.hero .en { font-size: 15px; opacity: .9; margin: 0; }
.hero .chips { margin-top: 18px; }
.chip {
  display: inline-block; margin: 0 8px 8px 0; padding: 8px 15px; border-radius: 999px;
  background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.3);
  font-size: 13px; backdrop-filter: blur(6px); animation: float 7s ease-in-out infinite;
}
.chip:nth-child(2) { animation-delay: .8s; }
.chip:nth-child(3) { animation-delay: 1.6s; }
@keyframes float {
  0%, 100% { transform: translateY(0); }
  50% { transform: translateY(-4px); }
}

/* ---------------- section headers ---------------- */
h2.sec {
  font-family: 'Inter', sans-serif; font-size: 24px; font-weight: 800;
  color: #0F172A; margin: 4px 0 2px;
}
.sec-en { color: #64748B; font-size: 13.5px; margin: 0 0 14px; }

/* ---------------- cards ---------------- */
.card {
  background: #fff; border: 1px solid #E9ECF5; border-radius: 18px;
  padding: 20px 22px; box-shadow: 0 12px 30px -22px rgba(15,23,42,.45);
  height: 100%; transition: transform .22s ease, box-shadow .22s ease, border-color .22s ease;
}
.card:hover {
  transform: translateY(-3px); border-color: #DDD6FE;
  box-shadow: 0 20px 44px -24px rgba(79,70,229,.42);
}
.kpi .value {
  font-size: 32px; font-weight: 800; color: #0F172A; letter-spacing: -1px;
  font-variant-numeric: tabular-nums; line-height: 1.1;
}
.kpi .label { font-size: 14px; color: #334155; margin-top: 6px; }
.kpi .label-en { font-size: 12px; color: #94A3B8; margin-top: 1px; }
.kpi .accent { height: 4px; width: 42px; border-radius: 99px; margin-bottom: 14px; }

.takeaway {
  background: #fff; border-left: 5px solid #4F46E5; overflow: hidden; border-radius: 14px;
  padding: 15px 18px; margin-bottom: 12px; text-align: left;
  font-size: 14.5px; color: #1E293B; line-height: 1.6;
  box-shadow: 0 10px 26px -22px rgba(15,23,42,.5);
}
.takeaway b { color: #4338CA; }

.fade { animation: fadeUp .65s ease both; }
@keyframes fadeUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }

.pill {
  display: inline-block; padding: 4px 11px; border-radius: 999px; font-size: 12px;
  font-weight: 600; background: #EEF2FF; color: #4338CA; margin-bottom: 8px;
}
.note { color: #64748B; font-size: 12.5px; }
a { color: #4F46E5; }
</style>
""",
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str, chips: list[str]) -> None:
    """Top banner: the project name, one line of context, and a few facts."""
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    st.markdown(
        f"""
<div class="hero fade">
  <h1>{title}</h1>
  <p class="en">{subtitle}</p>
  <div class="chips">{chip_html}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str) -> None:
    st.markdown(
        f'<h2 class="sec">{title}</h2>'
        f'<p class="sec-en">{subtitle}</p>',
        unsafe_allow_html=True,
    )


def kpi(value: str, label: str, sub: str, accent: str = INDIGO) -> None:
    st.markdown(
        f"""
<div class="card kpi fade">
  <div class="accent" style="background:{accent}"></div>
  <div class="value">{value}</div>
  <div class="label">{label}</div>
  <div class="label-en">{sub}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def takeaway(html: str) -> None:
    st.markdown(f'<div class="takeaway">{html}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<p class="sec-en">{text}</p>', unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 380, showlegend: bool = True) -> go.Figure:
    """Consistent chart chrome: left-aligned title, legend underneath, soft grid."""
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=16, t=62, b=92),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12.5, color=INK),
        title=dict(
            x=0,
            xanchor="left",
            y=0.97,
            yanchor="top",
            font=dict(family=FONT, size=15.5, color=INK),
        ),
        showlegend=showlegend,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.2,
            x=0,
            xanchor="left",
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5),
        ),
        hoverlabel=dict(font=dict(family=FONT, size=12)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig
