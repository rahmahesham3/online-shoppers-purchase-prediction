"""Online shoppers: will a visitor buy? A standalone Streamlit app."""

import streamlit as st

from theme import inject_css

st.set_page_config(
    page_title="Online Shoppers Purchase Prediction · Rahma Hesham",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_css()

with st.sidebar:
    st.markdown(
        """
<div style="padding:6px 2px 14px">
  <div style="font-weight:800;font-size:19px;color:#0F172A">Rahma Hesham</div>
  <div style="font-size:12.5px;color:#64748B;margin-top:2px">CS &amp; AI · Minia National University</div>
  <div style="height:1px;background:#E9ECF5;margin:14px 0"></div>
  <div style="font-size:12px;color:#94A3B8;line-height:1.7">
  Five classifiers on the UCI online shoppers dataset.<br>
  Machine learning coursework, visualised.
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown("[Notebook & code](https://github.com/rahmahesham3/online-shoppers-purchase-prediction)")

import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import theme
from theme import MODEL_COLORS, kpi, section, style_fig, takeaway
from modeling import shoppers_results

res = shoppers_results()
models = res["models"]
best = max(models.items(), key=lambda kv: kv[1]["accuracy"])

theme.hero(
    "Online Shoppers Purchase Prediction",
    "UCI Online Shoppers Purchasing Intention · five classifiers on 12,205 real store visits.",
    [
        f"{res['rows']:,} visits after removing {res['duplicates']} duplicate rows",
        f"Only {res['purchase_rate'] * 100:.1f}% of visits end in a purchase",
        f"Best model: {best[0]} · {best[1]['accuracy'] * 100:.1f}% accuracy",
    ],
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi(f"{res['rows']:,}", "Visits analysed", f"{res['columns']} columns", theme.SKY)
with c2:
    kpi(f"{res['purchase_rate'] * 100:.1f}%", "Purchase rate", "of all visits", theme.INDIGO)
with c3:
    kpi(f"{res['encoded_columns']}", "Features after one-hot", "from 17 raw columns", theme.VIOLET)
with c4:
    kpi(f"{res['baseline'] * 100:.1f}%", "Baseline accuracy", "always predict no purchase", theme.MUTED)

# ------------------------------------------------------------------ problem
st.write("")
section("The data is imbalanced", "Why accuracy alone can lie")

col_a, col_b = st.columns([1, 1.25], gap="large")
with col_a:
    purchase = int(round(res["purchase_rate"] * res["rows"]))
    fig = go.Figure(
        go.Pie(
            labels=["No purchase", "Purchase"],
            values=[res["rows"] - purchase, purchase],
            hole=0.68,
            marker=dict(colors=["#CBD5E1", theme.INDIGO], line=dict(color="#FFFFFF", width=3)),
            textinfo="none",
            hovertemplate="%{label}: %{value:,} visits<extra></extra>",
        )
    )
    fig.update_layout(
        annotations=[
            dict(
                text=f"<b>{res['purchase_rate'] * 100:.1f}%</b><br><span style='font-size:11px;color:#64748B'>buy</span>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=30, color=theme.INK, family="Inter"),
            )
        ]
    )
    style_fig(fig, height=320, showlegend=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("Only 1 in 6 visits ends in a purchase.")

with col_b:
    takeaway(
        f"A model that always answers <b>no purchase</b> scores <b>{res['baseline'] * 100:.1f}%</b> "
        "without learning anything. That is why these models are judged on <b>Precision</b>, "
        "<b>Recall</b> and <b>F1</b>, not on accuracy alone."
    )
    takeaway(
        "The split uses <b>stratify</b>, so the share of buyers stays the same in the training and "
        "test sets and the comparison between models is fair."
    )
    takeaway(
        f"The test set holds <b>{res['test_rows']:,}</b> visits, <b>{res['test_counts']['purchase']:,}</b> "
        "of them real purchases."
    )

# ------------------------------------------------------------- key signals
st.write("")
section("Page values separate buyers from browsers", "PageValues and ExitRates, by outcome")

eda = res["eda"]
col1, col2 = st.columns(2, gap="large")

with col1:
    share = (
        eda.assign(has_value=eda["PageValues"] > 0)
        .groupby("Revenue")["has_value"]
        .mean()
    )
    labels = ["No purchase", "Purchase"]
    values = [share.get(False, 0) * 100, share.get(True, 0) * 100]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=[100 - v for v in values],
            name="PageValues = 0",
            marker_color="#E2E8F0",
            text=[f"{100 - v:.1f}%" for v in values],
            textposition="inside",
            insidetextfont=dict(color="#475569"),
            hovertemplate="%{x}: %{y:.1f}% with no page value<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            name="PageValues > 0",
            marker_color=theme.INDIGO,
            text=[f"{v:.1f}%" for v in values],
            textposition="inside",
            insidetextfont=dict(color="white"),
            hovertemplate="%{x}: %{y:.1f}% with a page value<extra></extra>",
        )
    )
    fig.update_layout(
        title="Share of visits with PageValues > 0",
        barmode="stack",
        yaxis=dict(title="% of visits", range=[0, 108]),
        xaxis_title="",
    )
    style_fig(fig, height=380)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption(
        "A page value of 0 means the visitor never reached a product page that counted. "
        "Buyers almost always do."
    )

with col2:
    fig = go.Figure()
    for label, value, color in (
        ("No purchase", False, "#CBD5E1"),
        ("Purchase", True, theme.MINT),
    ):
        fig.add_trace(
            go.Histogram(
                x=eda.loc[eda["Revenue"] == value, "ExitRates"],
                name=label,
                marker_color=color,
                opacity=0.8,
                nbinsx=40,
            )
        )
    fig.update_layout(
        title="ExitRates by purchase outcome",
        barmode="overlay",
        xaxis_title="ExitRates",
        yaxis_title="Visits",
    )
    style_fig(fig, height=380)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("Buyers exit fewer pages: the green curve sits to the left.")

# ---------------------------------------------------------------- monthly
st.write("")
section("November is the buying month", "Purchase rate by month, with visit volume behind it")

month_order = [m for m in res["month_order"] if m in set(eda["Month"])]
by_month = (
    eda.groupby("Month")["Revenue"].agg(["mean", "size"]).reindex(month_order).reset_index()
)
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=by_month["Month"],
        y=by_month["mean"] * 100,
        name="Purchase rate %",
        marker=dict(
            color=by_month["mean"] * 100,
            colorscale=[[0, "#E0E7FF"], [1, "#4F46E5"]],
            line=dict(width=0),
        ),
        text=[f"{v * 100:.1f}%" for v in by_month["mean"]],
        textposition="outside",
        hovertemplate="%{x}: %{y:.1f}% purchase rate<extra></extra>",
    )
)
fig.add_trace(
    go.Scatter(
        x=by_month["Month"],
        y=by_month["size"],
        name="Visits",
        yaxis="y2",
        mode="lines+markers",
        line=dict(color=theme.AMBER, width=3, shape="spline"),
        marker=dict(size=8),
        hovertemplate="%{x}: %{y:,} visits<extra></extra>",
    )
)
fig.update_layout(
    title="Purchase rate by month (bars) and visit volume (line)",
    yaxis=dict(title="Purchase rate %", range=[0, max(by_month["mean"] * 100) * 1.35]),
    yaxis2=dict(title="Visits", overlaying="y", side="right", showgrid=False, rangemode="tozero"),
    bargap=0.35,
)
style_fig(fig, height=420)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ------------------------------------------------------------ animation
st.write("")
section("Watch the visits move, month by month", "Animated: bounce rate vs exit rate, coloured by outcome")

sample = eda.sample(min(5000, len(eda)), random_state=42)
anim = px.scatter(
    sample,
    x="BounceRates",
    y="ExitRates",
    color=sample["Revenue"].map({False: "No purchase", True: "Purchase"}),
    animation_frame="Month",
    category_orders={"Month": month_order},
    color_discrete_map={"No purchase": "#CBD5E1", "Purchase": "#4F46E5"},
    opacity=0.7,
    labels={"color": ""},
)
anim.update_layout(
    title="One dot per visit: bounce rate against exit rate",
    margin=dict(l=16, r=16, t=64, b=110),
)
anim.update_traces(marker=dict(size=7, line=dict(width=0)))
style_fig(anim, height=500)
anim.update_layout(margin=dict(l=16, r=16, t=64, b=110))
anim.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 550
anim.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 350
st.plotly_chart(anim, use_container_width=True, config={"displayModeBar": False})
st.caption(
    "Press play to run the months. The closer a dot sits to the bottom left, the less the visitor "
    "bounced and exited, and that is where the buyers (purple) collect."
)

# ------------------------------------------------------------- leaderboard
st.write("")
section("Five models on the same test set", "Accuracy against the baseline")

acc = {k: v["accuracy"] * 100 for k, v in models.items()}
order = sorted(acc, key=acc.get)
fig = go.Figure(
    go.Bar(
        x=[acc[m] for m in order],
        y=order,
        orientation="h",
        marker=dict(
            color=[theme.MINT if m == best[0] else "#A5B4FC" for m in order],
            line=dict(width=0),
        ),
        text=[f"{acc[m]:.1f}%" for m in order],
        textposition="outside",
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    )
)
fig.add_vline(
    x=res["baseline"] * 100,
    line=dict(color=theme.ROSE, dash="dash", width=2),
    annotation_text=f"baseline {res['baseline'] * 100:.1f}%",
    annotation_position="top",
)
fig.update_layout(
    title="Accuracy per model",
    xaxis=dict(range=[70, 95], title="Accuracy %"),
    yaxis=dict(title=""),
)
style_fig(fig, height=360, showlegend=False)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

col_r, col_t = st.columns([1, 1], gap="large")

with col_r:
    metrics = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1"]
    fig = go.Figure()
    for name, values in models.items():
        is_best = name == best[0]
        fig.add_trace(
            go.Scatterpolar(
                r=[values[m] for m in metrics] + [values[metrics[0]]],
                theta=metric_labels + [metric_labels[0]],
                name=name,
                line=dict(color=MODEL_COLORS[name], width=3.2 if is_best else 2),
                fill="toself" if is_best else "none",
                fillcolor=MODEL_COLORS[name],
                opacity=1 if is_best else 0.85,
                hovertemplate="%{theta}: %{r:.3f}<extra>" + name + "</extra>",
            )
        )
    fig.update_layout(
        title="Four metrics, five models",
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor=theme.GRID, tickfont=dict(size=9)),
            angularaxis=dict(gridcolor=theme.GRID),
        ),
    )
    style_fig(fig, height=470)
    fig.update_layout(legend=dict(orientation="h", y=-0.14, x=0, xanchor="left", font=dict(size=11)))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("The wider the shape, the better the balance. Note how KNN keeps accuracy but loses recall.")

with col_t:
    ranking = sorted(models.items(), key=lambda kv: kv[1]["f1"], reverse=True)
    rows = "".join(
        f"""<tr>
        <td style="padding:9px 10px;font-weight:600;color:#0F172A">{name}</td>
        <td style="padding:9px 10px;color:#334155">{v['precision']:.2f}</td>
        <td style="padding:9px 10px;color:#334155">{v['recall']:.2f}</td>
        <td style="padding:9px 10px;font-weight:700;color:{theme.INDIGO}">{v['f1']:.2f}</td>
      </tr>"""
        for name, v in ranking
    )
    st.markdown(
        f"""
<div class="card">
  <div style="font-weight:800;font-size:16px;color:#0F172A;margin-bottom:4px">
    Ranked by F1-score
  </div>
  <div style="font-size:12px;color:#64748B;margin-bottom:10px">F1 balances precision and recall, and it is the honest metric here</div>
  <table style="width:100%;border-collapse:collapse;font-size:13.5px">
    <thead>
      <tr style="color:#94A3B8;font-size:12px;text-align:left">
        <th style="padding:6px 10px;text-align:left">Model</th>
        <th style="padding:6px 10px;text-align:left">Precision</th>
        <th style="padding:6px 10px;text-align:left">Recall</th>
        <th style="padding:6px 10px;text-align:left">F1</th>
      </tr>
    </thead>
    <tbody>{rows}</tbody>
  </table>
</div>
""",
        unsafe_allow_html=True,
    )
    st.write("")
    takeaway(
        f"<b>{ranking[0][0]}</b> leads on F1 (<b>{ranking[0][1]['f1']:.2f}</b>): it catches "
        f"{ranking[0][1]['recall'] * 100:.0f}% of real buyers. SVM and Logistic Regression make more "
        "reliable purchase predictions, but they miss more than half of the buyers."
    )

# --------------------------------------------------------- confusion mats
st.write("")
section("Where each model fails", "Confusion matrix on the same test set")

tabs = st.tabs(list(models.keys()))
for tab, (name, v) in zip(tabs, models.items()):
    with tab:
        cm = np.array(v["confusion"])
        fig = go.Figure(
            go.Heatmap(
                z=cm,
                x=["Predicted: no purchase", "Predicted: purchase"],
                y=["Actual: no purchase", "Actual: purchase"],
                colorscale=[[0, "#F8FAFF"], [1, MODEL_COLORS[name]]],
                text=cm,
                texttemplate="%{text:,}",
                textfont=dict(size=18, color=theme.INK),
                showscale=False,
                hovertemplate="%{y} / %{x}: %{z:,}<extra></extra>",
            )
        )
        fig.update_layout(title=f"{name} · accuracy {v['accuracy'] * 100:.1f}%")
        style_fig(fig, height=330, showlegend=False)
        fig.update_yaxes(autorange="reversed", title="")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            f"""<p class="sec-en" style="font-size:13.5px">
            <b>Precision {v['precision']:.2f}</b> · <b>Recall {v['recall']:.2f}</b> · <b>F1 {v['f1']:.2f}</b><br>
            Of {cm[1].sum():,} real buyers the model caught <b>{cm[1][1]:,}</b> and missed
            <b>{cm[1][0]:,}</b>, and it flagged <b>{cm[0][1]:,}</b> visits that did not buy.
            </p>""",
            unsafe_allow_html=True,
        )

# ------------------------------------------------------------ importance
st.write("")
section("Why the tree wins", "What the decision tree splits on")

imp = pd.Series(res["importances"]).sort_values()
fig = go.Figure(
    go.Bar(
        x=imp.values,
        y=imp.index,
        orientation="h",
        marker=dict(color=imp.values, colorscale=[[0, "#C7D2FE"], [1, "#4F46E5"]], line=dict(width=0)),
        text=[f"{v:.2f}" for v in imp.values],
        textposition="outside",
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    )
)
fig.update_layout(title="Top 10 feature importances · Decision Tree", xaxis_title="importance", yaxis_title="")
style_fig(fig, height=400, showlegend=False)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ------------------------------------------------------------------ smote
st.write("")
section("Does balancing the classes close the gap?", "SMOTE inside the pipeline, on the training folds only")

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "smote_artifacts.json")) as handle:
    art = json.load(handle)

smote_metrics = art["smote_metrics"]
counts = art["counts"]
before = {k: {"accuracy": v["accuracy"], "precision": v["precision"], "recall": v["recall"], "f1": v["f1"]} for k, v in models.items()}
after = {
    k: {"accuracy": v["accuracy"], "precision": v["precision_1"], "recall": v["recall_1"], "f1": v["f1_1"],
        "precision_0": v["precision_0"], "recall_0": v["recall_0"], "f1_0": v["f1_0"]}
    for k, v in smote_metrics.items()
}
order_models = list(models)

c1, c2, c3 = st.columns(3)
with c1:
    kpi(f"{counts['train_before']['0']:,} / {counts['train_before']['1']:,}", "Training rows before SMOTE", "no purchase / purchase", theme.MUTED)
with c2:
    kpi(f"{counts['train_after']['0']:,} / {counts['train_after']['1']:,}", "After SMOTE", "balanced 50 / 50", theme.INDIGO)
with c3:
    kpi(f"{counts['baseline'] * 100:.1f}%", "The baseline to beat", "always predict no purchase", theme.ROSE)

col1, col2 = st.columns(2, gap="large")
with col1:
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Before SMOTE", x=order_models, y=[before[m]["recall"] for m in order_models],
                         marker_color="#CBD5E1", text=[f"{before[m]['recall']:.2f}" for m in order_models], textposition="outside"))
    fig.add_trace(go.Bar(name="With SMOTE", x=order_models, y=[after[m]["recall"] for m in order_models],
                         marker_color=theme.INDIGO, text=[f"{after[m]['recall']:.2f}" for m in order_models], textposition="outside"))
    fig.update_layout(title="Purchase recall, before and after SMOTE", barmode="group",
                      yaxis=dict(title="Recall", range=[0, 1.05]), xaxis_tickangle=-15)
    style_fig(fig, height=400)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with col2:
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Before SMOTE", x=order_models, y=[before[m]["accuracy"] for m in order_models],
                         marker_color="#CBD5E1", text=[f"{before[m]['accuracy']:.2f}" for m in order_models], textposition="outside"))
    fig.add_trace(go.Bar(name="With SMOTE", x=order_models, y=[after[m]["accuracy"] for m in order_models],
                         marker_color=theme.VIOLET, text=[f"{after[m]['accuracy']:.2f}" for m in order_models], textposition="outside"))
    fig.add_hline(y=counts["baseline"], line=dict(color=theme.ROSE, dash="dash", width=2),
                  annotation_text=f"baseline {counts['baseline'] * 100:.1f}%", annotation_position="top")
    fig.update_layout(title="Accuracy, before and after SMOTE", barmode="group",
                      yaxis=dict(title="Accuracy", range=[0.4, 1.0]), xaxis_tickangle=-15)
    style_fig(fig, height=400)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

rows = "".join(
    f"""<tr>
    <td style="padding:8px 10px;font-weight:600;color:#0F172A">{m}</td>
    <td style="padding:8px 10px;color:#334155">{after[m]['precision']:.2f}</td>
    <td style="padding:8px 10px;color:#334155">{after[m]['recall']:.2f}</td>
    <td style="padding:8px 10px;font-weight:700;color:{theme.INDIGO}">{after[m]['f1']:.2f}</td>
    <td style="padding:8px 10px;color:#334155">{after[m]['recall_0']:.2f}</td>
    <td style="padding:8px 10px;color:#334155">{after[m]['f1_0']:.2f}</td>
  </tr>"""
    for m in order_models
)
st.markdown(
    f"""
<div class="card">
  <div style="font-weight:800;font-size:16px;color:#0F172A;margin-bottom:4px">After SMOTE, per class</div>
  <div style="font-size:12px;color:#64748B;margin-bottom:10px">Purchase side on the left, no-purchase side on the right</div>
  <table style="width:100%;border-collapse:collapse;font-size:13.5px">
    <thead>
      <tr style="color:#94A3B8;font-size:12px;text-align:left">
        <th style="padding:6px 10px">Model</th>
        <th style="padding:6px 10px">P (buy)</th>
        <th style="padding:6px 10px">R (buy)</th>
        <th style="padding:6px 10px">F1 (buy)</th>
        <th style="padding:6px 10px">R (no buy)</th>
        <th style="padding:6px 10px">F1 (no buy)</th>
      </tr>
    </thead>
    <tbody>{rows}</tbody>
  </table>
</div>
""",
    unsafe_allow_html=True,
)

st.write("")
takeaway(
    "<b>The gap closes, and it costs accuracy.</b> The Decision Tree finds "
    f"<b>{after['Decision Tree']['recall'] * 100:.0f}%</b> of the buyers instead of "
    f"{before['Decision Tree']['recall'] * 100:.0f}%, while its precision drops from "
    f"{before['Decision Tree']['precision']:.2f} to {after['Decision Tree']['precision']:.2f} and accuracy from "
    f"{before['Decision Tree']['accuracy']:.3f} to {after['Decision Tree']['accuracy']:.3f}."
)
takeaway(
    "<b>Two models get worse, not better.</b> Naive Bayes and KNN fall below the "
    f"{counts['baseline'] * 100:.1f}% baseline once the classes are balanced "
    f"({after['Naive Bayes']['accuracy']:.3f} and {after['KNN']['accuracy']:.3f}). Balancing moves their errors from "
    "missed buyers to false alarms; it cannot rescue a model that separates the classes poorly."
)

# -------------------------------------------------------- learning curves
st.write("")
section("Learning curves on the metric that matters", "Train against cross-validation, 5-fold stratified")

curve_metric = st.radio("Metric", ["Accuracy", "F1", "Recall"], horizontal=True, key="curve_metric")
curve_key = {"Accuracy": "accuracy", "F1": "f1", "Recall": "recall"}[curve_metric]
curve_model = st.selectbox("Model", order_models, key="curve_model")
curve = art["curves"][curve_key][curve_model]

col_l, col_r = st.columns([1.2, 1], gap="large")
with col_l:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["sizes"], y=curve["train"], name="Training", mode="lines+markers",
                             line=dict(color=theme.AMBER, width=3), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=curve["sizes"], y=curve["val"], name="Validation", mode="lines+markers",
                             line=dict(color=theme.INDIGO, width=3), marker=dict(size=8)))
    fig.update_layout(title=f"{curve_model} · {curve_metric} learning curve",
                      xaxis_title="Training rows", yaxis_title=curve_metric)
    style_fig(fig, height=400)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with col_r:
    gaps = {m: art["curves"][curve_key][m]["train"][-1] - art["curves"][curve_key][m]["val"][-1] for m in order_models}
    gap_order = sorted(gaps, key=gaps.get)
    fig = go.Figure(
        go.Bar(x=[gaps[m] for m in gap_order], y=gap_order, orientation="h",
               marker=dict(color=[theme.ROSE if gaps[m] > 0.1 else "#A5B4FC" for m in gap_order], line=dict(width=0)),
               text=[f"{gaps[m]:.3f}" for m in gap_order], textposition="outside",
               hovertemplate="%{y}: gap %{x:.3f}<extra></extra>")
    )
    fig.update_layout(title=f"Train minus validation, {curve_metric}", xaxis_title="gap", yaxis_title="")
    style_fig(fig, height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

worst = max(gaps, key=gaps.get)
st.caption(
    f"Largest gap: {worst} at {gaps[worst]:.3f}. On accuracy the models look close; on F1 and recall the gap "
    "opens up, which is the overfitting the doctor asked about."
)

# ------------------------------------------------------------ boundaries
st.write("")
section("Where the boundary actually sits", "kNN and SVM on a two-component PCA projection")

col_knn, col_svm = st.columns(2, gap="large")
for column, name in ((col_knn, "KNN"), (col_svm, "SVM")):
    with column:
        b = art["boundaries"][name]
        fig = go.Figure()
        fig.add_trace(go.Contour(x=b["xx"], y=b["yy"], z=b["z"], showscale=False,
                                 colorscale=[[0, "rgba(226,232,240,0.75)"], [1, "rgba(129,140,248,0.75)"]],
                                 contours=dict(showlines=True, coloring="fill"), hoverinfo="skip"))
        for label, color, text in ((0, "#94A3B8", "No purchase"), (1, "#4F46E5", "Purchase")):
            idx = [i for i, v in enumerate(b["labels"]) if v == label]
            fig.add_trace(go.Scattergl(x=[b["x"][i] for i in idx], y=[b["y"][i] for i in idx], mode="markers",
                                       name=text, marker=dict(size=5, color=color, opacity=0.6, line=dict(width=0))))
        fig.update_layout(title=f"{name} boundary · {b['accuracy_2d'] * 100:.1f}% accuracy on two components",
                          xaxis_title="Principal component 1", yaxis_title="Principal component 2")
        style_fig(fig, height=430)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

st.caption(
    "The two components keep only about "
    f"{(art['boundaries']['KNN']['explained'][0] + art['boundaries']['KNN']['explained'][1]) * 100:.0f}% of the "
    "variance, so this is the shape of the boundary in PCA space, not the real 68-feature decision surface."
)

# -------------------------------------------------------------- takeaways
st.write("")
section("What this project shows", "Three lines are enough")

takeaway(
    f"<b>Result:</b> the decision tree is the best of the five (accuracy "
    f"{models['Decision Tree']['accuracy'] * 100:.1f}%, F1 {models['Decision Tree']['f1']:.2f}), "
    "but it is not perfect: it misses about a third of the real buyers."
)
takeaway(
    "<b>Why:</b> <b>PageValues</b> and <b>ExitRates</b> carry the signal. The tree takes roughly 77% "
    "of its decision from PageValues, which is exactly what the charts above show."
)
takeaway(
    "<b>Limits:</b> the models run close to their default settings, with no class weights and no "
    "tuning, on a single split. Handling the class imbalance is the natural next step."
)
