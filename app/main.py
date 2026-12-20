"""Interactive Streamlit dashboard for ChurnIQ."""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.api_client import (
    PredictionAPIError,
    batch_results_frame,
    customer_records_from_frame,
    get_api_health,
    get_model_info,
    predict_batch,
    predict_customer,
)
from app.icons import lucide_svg
from app.services import (
    CATEGORY_OPTIONS,
    DATA_PATH,
    DEFAULT_THRESHOLD,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    saved_shap_waterfall_path,
)
from app.styles import PALETTE, inject_styles
from src.preprocessing import load_data

REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
SHAP_FIGURES = FIGURES / "shap"
CLUSTER_FIGURES = FIGURES / "clustering"

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    layout="wide",
    initial_sidebar_state="auto",
)

PAGES = (
    "Dashboard",
    "Churn Prediction",
    "Model Analytics",
    "Explainable AI",
    "Customer Segments",
    "Batch Prediction",
)
PAGE_KEYS = {
    "Dashboard": "dashboard",
    "Churn Prediction": "churn_prediction",
    "Model Analytics": "model_analytics",
    "Explainable AI": "explainable_ai",
    "Customer Segments": "customer_segments",
    "Batch Prediction": "batch_prediction",
}
@st.cache_data(show_spinner=False)
def cached_dataset() -> pd.DataFrame:
    return load_data(DATA_PATH)


@st.cache_data(show_spinner=False)
def cached_json(path: str) -> dict:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


@st.cache_data(show_spinner=False)
def cached_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(ttl=10, show_spinner=False)
def cached_prediction_service_status() -> dict:
    try:
        health = get_api_health()
        if not health.get("model_loaded") or not health.get("preprocessing_loaded"):
            return {
                "available": False,
                "message": (
                    "The prediction API is running, but its model artifacts "
                    "are unavailable."
                ),
            }
        model_info = get_model_info()
        return {
            "available": True,
            "model_name": model_info["model_name"],
            "threshold": model_info["threshold"],
        }
    except PredictionAPIError as error:
        return {"available": False, "message": str(error)}


def figure_or_notice(path: Path, caption: str | None = None) -> None:
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info("This project figure is not available in the current workspace.")


def plotly_layout(fig: go.Figure, height: int = 270) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": PALETTE["secondary"], "size": 13},
        margin={"l": 8, "r": 8, "t": 18, "b": 12},
        legend={
            "font": {"color": PALETTE["secondary"], "size": 12},
            "orientation": "h",
            "y": 1.12,
        },
        hoverlabel={
            "bgcolor": PALETTE["sidebar"],
            "font_color": PALETTE["text"],
            "font_size": 13,
        },
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=PALETTE["border"],
        tickfont={"color": PALETTE["secondary"]},
        title_font={"color": PALETTE["muted"]},
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(52, 67, 92, .48)",
        zerolinecolor=PALETTE["border"],
        tickfont={"color": PALETTE["secondary"]},
        title_font={"color": PALETTE["muted"]},
    )
    return fig


def show_plotly(fig: go.Figure, *, height: int = 270, key: str | None = None) -> None:
    st.plotly_chart(
        plotly_layout(fig, height),
        width="stretch",
        config={"displayModeBar": False, "responsive": True},
        key=key,
    )


def observed_churn_rate(data: pd.DataFrame, column: str, value: str) -> float:
    subset = data.loc[data[column].eq(value), "Churn"]
    return float(subset.eq("Yes").mean() * 100)


def confusion_figure(matrix: list[list[int]], title: str) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Predicted No", "Predicted Yes"],
            y=["Actual No", "Actual Yes"],
            colorscale=[
                [0.0, PALETTE["card"]],
                [0.5, PALETTE["violet"]],
                [1.0, PALETTE["violet"]],
            ],
            text=matrix,
            texttemplate="%{text:,}",
            textfont={"color": PALETTE["text"], "size": 15},
            hovertemplate="%{y} / %{x}: %{z:,}<extra></extra>",
            showscale=False,
        )
    )
    fig.update_layout(title={"text": title, "font": {"size": 13}}, xaxis={"side": "bottom"})
    return fig


def page_header(
    title: str,
    subtitle: str,
    page_name: str,
    status_label: str = "Analytics ready",
) -> None:
    topbar_left, topbar_search, topbar_profile = st.columns([1.05, 1.35, 0.8], gap="small")
    with topbar_search:
        with st.form("workspace_search", border=False):
            search_icon_col, search_col, button_col = st.columns([0.38, 4.5, 1.1], gap="small")
            with search_icon_col:
                st.markdown(
                    f'<div class="search-icon">{lucide_svg("search", 19)}</div>',
                    unsafe_allow_html=True,
                )
            with search_col:
                query = st.text_input(
                    "Search workspace",
                    placeholder="Search pages",
                    label_visibility="collapsed",
                    key="workspace_search_query",
                )
            with button_col:
                submitted = st.form_submit_button("Go", help="Go to a dashboard page")
        if submitted and query.strip():
            match = next(
                (page for page in PAGES if query.strip().casefold() in page.casefold()),
                None,
            )
            if match:
                st.session_state["active_page"] = match
                st.session_state["mobile_navigation"] = match
                st.rerun()
            st.session_state["search_message"] = f"No page found for “{query.strip()}”."
    with topbar_profile:
        st.markdown(
            '<div class="topbar-profile"><span>ChurnIQ workspace</span>'
            f'<span class="profile-mark">{lucide_svg("user-round", 19)}</span></div>',
            unsafe_allow_html=True,
        )
    with topbar_left:
        st.markdown(
            f'<div class="topbar-breadcrumb">Workspace&nbsp; / &nbsp;{html.escape(page_name)}</div>',
            unsafe_allow_html=True,
        )
        with st.container(key="mobile_nav_container"):
            active_page = st.session_state.get("active_page", PAGES[0])
            if st.session_state.get("mobile_navigation") != active_page:
                st.session_state["mobile_navigation"] = active_page
            selected_page = st.selectbox(
                "Navigate",
                PAGES,
                key="mobile_navigation",
                label_visibility="collapsed",
            )
            if selected_page != active_page:
                st.session_state["active_page"] = selected_page
                st.rerun()
    search_message = st.session_state.pop("search_message", None)
    if search_message:
        st.info(search_message)
    st.markdown(
        f"""
        <div class="page-header">
          <div>
            <h1>{title}</h1>
            <p class="page-subtitle">{subtitle}</p>
          </div>
          <div class="ready-pill"><span class="status-dot"></span>&nbsp; {html.escape(status_label)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title: str, detail: str = "") -> None:
    st.markdown(
        f'<div class="section-heading"><h2>{title}</h2><span>{detail}</span></div>',
        unsafe_allow_html=True,
    )


def kpi_cards(items: list[tuple[str, str, str, str]]) -> None:
    columns = st.columns(len(items), gap="small")
    for column, (label, value, note, icon) in zip(columns, items):
        column.markdown(
            f"""
            <div class="kpi-card">
              <span class="kpi-icon">{lucide_svg(icon, 21)}</span>
              <div class="kpi-label">{label}</div>
              <div class="kpi-value">{value}</div>
              <div class="kpi-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def surface_heading(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="surface-title">{title}</div>'
        f'<div class="surface-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def render_overview(data: pd.DataFrame, improvement: dict) -> None:
    churn_yes = int(data["Churn"].eq("Yes").sum())
    churn_rate = float(data["Churn"].eq("Yes").mean() * 100)
    improved = improvement["test_comparison"]["improved_model"]["oof_selected_threshold"]
    baseline = improvement["test_comparison"]["baseline_gradient_boosting"]["default_threshold"]
    selected = improvement["training_cv"]["selected_model"]
    profiles = cached_csv(str(REPORTS / "cluster_profiles.csv"))
    churn_profiles = cached_csv(str(REPORTS / "cluster_churn_comparison.csv"))

    page_header(
        "Dashboard",
        "Monitor customer churn, model performance and customer intelligence.",
        "Dashboard",
    )
    kpi_cards(
        [
            ("Total customers", f"{len(data):,}", "IBM Telco sample", "users"),
            ("Observed churn", f"{churn_rate:.1f}%", f"{churn_yes:,} labelled Yes", "chart-pie"),
            ("Improved model F1", f"{improved['f1']:.4f}", "Test set · threshold 0.575", "chart-no-axes-combined"),
            ("ROC-AUC", f"{improved['roc_auc']:.4f}", "Held-out test split", "activity"),
        ]
    )

    section_heading("Analytics", "Observed sample labels · held-out test results")
    left, right = st.columns([1, 1], gap="medium")
    with left:
        with st.container(border=True):
            surface_heading("Churn analytics", "Observed customer distribution in the source dataset")
            churn_counts = data["Churn"].value_counts().reindex(["No", "Yes"], fill_value=0)
            fig = go.Figure(
                go.Pie(
                    labels=["Retained", "Churned"],
                    values=[int(churn_counts["No"]), int(churn_counts["Yes"])],
                    hole=0.68,
                    sort=False,
                    marker={"colors": [PALETTE["violet"], PALETTE["risk"]]},
                    textinfo="label+percent",
                    textfont={"color": PALETTE["text"], "size": 12},
                    hovertemplate="%{label}: %{value:,} customers (%{percent})<extra></extra>",
                )
            )
            fig.update_layout(
                annotations=[
                    {
                        "text": f"{len(data):,}<br><span style='font-size:11px'>customers</span>",
                        "x": 0.5,
                        "y": 0.5,
                        "showarrow": False,
                        "font": {"size": 20, "color": PALETTE["text"]},
                    }
                ],
                showlegend=False,
            )
            show_plotly(fig, height=245, key="overview_churn_distribution")
            st.markdown(
                f'<div class="surface-subtitle">{100 - churn_rate:.1f}% labelled No'
                f'&nbsp;&nbsp;·&nbsp;&nbsp;{churn_rate:.1f}% labelled Yes</div>',
                unsafe_allow_html=True,
            )
    with right:
        with st.container(border=True):
            surface_heading("Model performance", "Baseline vs improved · held-out test")
            fig = go.Figure()
            for metric, color in (
                ("precision", PALETTE["violet"]),
                ("recall", PALETTE["purple"]),
                ("f1", PALETTE["secondary"]),
            ):
                fig.add_bar(
                    name=metric.title(),
                    x=["Baseline · 0.500", "Improved · 0.575"],
                    y=[baseline[metric], improved[metric]],
                    marker_color=color,
                    hovertemplate=f"{metric.title()}: %{{y:.3f}}<extra></extra>",
                )
            fig.update_layout(
                barmode="group",
                yaxis={"range": [0, 1], "title": "Score"},
                legend={"orientation": "h", "y": 1.14},
            )
            show_plotly(fig, height=245, key="overview_model_comparison")
            st.markdown(
                f'<div class="surface-subtitle">Training-only {selected["cross_validation"]["folds"]}-fold CV F1: '
                f'{selected["cross_validation"]["mean_f1"]:.4f} '
                f'± {selected["cross_validation"]["std_f1"]:.4f}</div>',
                unsafe_allow_html=True,
            )

    section_heading("Customer intelligence", "Exploratory segments and observed dataset patterns")
    segment_column, insight_column = st.columns([1, 1], gap="medium")
    with segment_column:
        with st.container(border=True):
            surface_heading("Customer segments", "Saved K-Means profiles · descriptive, not predictive")
            rates = churn_profiles.set_index("Cluster")["percent__Yes"]
            fig = go.Figure()
            fig.add_bar(
                name="Customers",
                x=[f"Cluster {int(value)}" for value in profiles["Cluster"]],
                y=profiles["customer_count"],
                marker_color=[PALETTE["violet"], PALETTE["purple"], PALETTE["secondary"]],
                text=[f"{int(value):,}" for value in profiles["customer_count"]],
                textposition="outside",
                customdata=[
                    [float(rates.loc[row["Cluster"]])]
                    for _, row in profiles.iterrows()
                ],
                hovertemplate=(
                    "%{x}<br>Customers: %{y:,}<br>Observed churn: "
                    "%{customdata[0]:.1f}%<extra></extra>"
                ),
            )
            fig.update_layout(
                showlegend=False,
                yaxis={"title": "Customers", "rangemode": "tozero"},
            )
            show_plotly(fig, height=230, key="overview_segment_sizes")
            st.markdown(
                "Observed churn by cluster: "
                + " · ".join(
                    f"C{int(row['Cluster'])} {rates.loc[row['Cluster']]:.1f}%"
                    for _, row in profiles.iterrows()
                ),
                help="Cluster labels are arbitrary; churn was not used as a clustering input.",
            )
    with insight_column:
        with st.container(border=True):
            surface_heading("Key insights", "Observed sample statistics · not causal conclusions")
            median_yes = float(data.loc[data["Churn"].eq("Yes"), "tenure"].median())
            median_no = float(data.loc[data["Churn"].eq("No"), "tenure"].median())
            insight_items = [
                f"Median tenure: {median_yes:.0f} months for churned customers vs "
                f"{median_no:.0f} months for retained customers.",
                f"Month-to-month contract churn rate: "
                f"{observed_churn_rate(data, 'Contract', 'Month-to-month'):.1f}%.",
                f"Two-year contract churn rate: "
                f"{observed_churn_rate(data, 'Contract', 'Two year'):.1f}%.",
                f"Fiber optic churn rate: "
                f"{observed_churn_rate(data, 'InternetService', 'Fiber optic'):.1f}%.",
                f"No internet service churn rate: "
                f"{observed_churn_rate(data, 'InternetService', 'No'):.1f}%.",
            ]
            for insight in insight_items:
                st.markdown(
                    f'<div class="insight-row">{insight}</div>',
                    unsafe_allow_html=True,
                )
    st.caption(
        f"IBM Telco sample · {data.shape[0]:,} records · {data.shape[1]} columns · "
        f"training-only CV F1 {selected['cross_validation']['mean_f1']:.4f}. "
        "These descriptive relationships are not causal conclusions or guarantees of future behavior."
    )


def render_prediction(data: pd.DataFrame, api_available: bool) -> None:
    page_header(
        "Churn Prediction",
        "Estimate a churn probability from the customer’s current account profile.",
        "Churn Prediction",
        "Prediction API available" if api_available else "Prediction API unavailable",
    )
    st.caption(
        f"Risk classification threshold · {DEFAULT_THRESHOLD:.3f} · "
        "Feature engineering and preprocessing run inside the saved model."
    )
    defaults: dict[str, object] = {}
    for column in MODEL_FEATURES:
        if column in NUMERIC_FEATURES:
            defaults[column] = float(pd.to_numeric(data[column], errors="coerce").median())
        else:
            modes = data[column].mode(dropna=True)
            defaults[column] = str(modes.iloc[0]) if not modes.empty else CATEGORY_OPTIONS[column][0]
    feature_labels = {
        "gender": "Gender",
        "Partner": "Partner",
        "Dependents": "Dependents",
        "PhoneService": "Phone service",
        "MultipleLines": "Multiple lines",
        "InternetService": "Internet service",
        "OnlineSecurity": "Online security",
        "OnlineBackup": "Online backup",
        "DeviceProtection": "Device protection",
        "TechSupport": "Tech support",
        "StreamingTV": "Streaming TV",
        "StreamingMovies": "Streaming movies",
        "Contract": "Contract",
        "PaperlessBilling": "Paperless billing",
        "PaymentMethod": "Payment method",
    }

    with st.form("individual_prediction_form"):
        entered: dict[str, object] = {}
        groups = {
            "Customer information": ("gender", "SeniorCitizen", "Partner", "Dependents"),
            "Account information": ("tenure", "Contract"),
            "Services": (
                "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
                "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
                "StreamingMovies",
            ),
            "Billing information": (
                "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
            ),
        }
        for group_name, features in groups.items():
            with st.container(border=True):
                st.markdown(f"#### {group_name}")
                feature_columns = st.columns(2, gap="medium")
                for index, feature in enumerate(features):
                    with feature_columns[index % 2]:
                        label = feature_labels.get(feature, feature.replace("_", " "))
                        if feature in CATEGORY_OPTIONS:
                            options = list(CATEGORY_OPTIONS[feature])
                            entered[feature] = st.selectbox(
                                label,
                                options,
                                index=options.index(defaults[feature]),
                                key=f"prediction_{feature}",
                            )
                        elif feature == "SeniorCitizen":
                            entered[feature] = st.selectbox(
                                "Senior citizen",
                                [0, 1],
                                index=int(defaults[feature]),
                                format_func=lambda value: "Yes" if value == 1 else "No",
                                key="prediction_SeniorCitizen",
                            )
                        elif feature == "tenure":
                            entered[feature] = st.slider(
                                "Tenure (months)",
                                0,
                                72,
                                int(defaults[feature]),
                                key="prediction_tenure",
                            )
                        elif feature == "MonthlyCharges":
                            entered[feature] = st.slider(
                                "Monthly charges ($)",
                                0.0,
                                200.0,
                                min(200.0, max(0.0, float(defaults[feature]))),
                                step=0.5,
                                key="prediction_MonthlyCharges",
                            )
                        elif feature == "TotalCharges":
                            entered[feature] = st.number_input(
                                "Total charges ($)",
                                min_value=0.0,
                                value=max(0.0, float(defaults[feature])),
                                step=10.0,
                                key="prediction_TotalCharges",
                            )
        submitted = st.form_submit_button(
            "Run risk assessment", type="primary", width="stretch"
        )

    if submitted:
        try:
            prediction = predict_customer(entered)
        except PredictionAPIError as error:
            st.error(f"Prediction service unavailable: {error}")
            return
        probability = float(prediction["churn_probability"])
        predicted_class = str(prediction["predicted_churn"])
        threshold = float(prediction["threshold"])
        above_threshold = predicted_class == "Yes"
        risk_class = "risk-yes" if above_threshold else "risk-no"
        outcome = "Churn predicted" if above_threshold else "Below threshold"
        st.markdown(
            f"""
            <div class="risk-panel {risk_class}">
              <div class="risk-overline">Model risk assessment</div>
              <div class="risk-value">{probability:.1%}</div>
              <div class="risk-outcome">{outcome}</div>
              <div class="risk-detail">Threshold {threshold:.3f} ·
                {'At or above threshold' if above_threshold else 'Below selected threshold'}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(probability, text=f"Estimated churn probability · {probability:.1%}")
        st.caption(
            f"{prediction['model_name']} · This is an estimate, not a guarantee, "
            "causal explanation, or certainty about future behavior."
        )


def render_model_performance(evaluation: dict, improvement: dict) -> None:
    page_header(
        "Model Analytics",
        "Compare baseline and improved results on the preserved test set.",
        "Model Analytics",
    )
    test_metrics = evaluation["models"]
    baseline = improvement["test_comparison"]["baseline_gradient_boosting"]["default_threshold"]
    candidate = improvement["test_comparison"]["improved_model"]
    selected = improvement["training_cv"]["selected_model"]
    section_heading(
        "Improved model · held-out test",
        f"Training-only {selected['cross_validation']['folds']}-fold CV F1 "
        f"{selected['cross_validation']['mean_f1']:.4f} "
        f"± {selected['cross_validation']['std_f1']:.4f}",
    )
    improved_metrics = candidate["oof_selected_threshold"]
    kpi_cards(
        [
            ("Precision", f"{improved_metrics['precision']:.4f}", "Test · threshold 0.575", "target"),
            ("Recall", f"{improved_metrics['recall']:.4f}", "Test · threshold 0.575", "scan-eye"),
            ("F1 score", f"{improved_metrics['f1']:.4f}", "Test · threshold 0.575", "chart-no-axes-combined"),
            ("ROC-AUC", f"{improved_metrics['roc_auc']:.4f}", "Threshold-independent", "activity"),
            ("Avg. precision", f"{improved_metrics['average_precision']:.4f}", "PR-AUC · test", "chart-pie"),
        ]
    )

    section_heading("Model comparison", "Baseline models · held-out test · positive class is Churn=Yes")
    rows = []
    for name in ("logistic_regression", "decision_tree", "random_forest", "gradient_boosting"):
        metrics = test_metrics[name]["test_metrics"]
        rows.append(
            {
                "Model": name.replace("_", " ").title(),
                "Evaluation": "Original baseline • test",
                **{metric: metrics[metric] for metric in
                   ("precision", "recall", "f1", "roc_auc", "average_precision")},
            }
        )
    for threshold_label, metrics in [
        ("Improved • test • 0.500", candidate["default_threshold"]),
        (f"Improved • test • {DEFAULT_THRESHOLD:.3f}", candidate["oof_selected_threshold"]),
    ]:
        rows.append(
            {
                "Model": "Gradient Boosting",
                "Evaluation": threshold_label,
                **{metric: metrics[metric] for metric in
                   ("precision", "recall", "f1", "roc_auc", "average_precision")},
            }
        )
    comparison_frame = pd.DataFrame(rows)
    comparison_figure = go.Figure()
    display_rows = comparison_frame.loc[
        comparison_frame["Evaluation"].isin(
            ["Original baseline • test", f"Improved • test • {DEFAULT_THRESHOLD:.3f}"]
        )
    ]
    for metric, color in (
        ("precision", PALETTE["violet"]),
        ("recall", PALETTE["purple"]),
        ("f1", PALETTE["secondary"]),
    ):
        comparison_figure.add_bar(
            name=metric.title(),
            x=display_rows["Evaluation"],
            y=display_rows[metric],
            marker_color=color,
            hovertemplate=f"{metric.title()}: %{{y:.3f}}<extra></extra>",
        )
    comparison_figure.update_layout(
        barmode="group",
        yaxis={"range": [0, 1], "title": "Score"},
        legend={"orientation": "h", "y": 1.14},
    )
    show_plotly(comparison_figure, height=280, key="model_metric_comparison")
    st.dataframe(comparison_frame, hide_index=True, width="stretch")
    st.caption(
        "Baseline test metrics use each model's default prediction decision. "
        "Improved metrics at 0.575 use the saved improved pipeline on the same held-out "
        "split. The 0.575 threshold was fixed using training-only out-of-fold scores. "
        "Cross-validation F1 is a separate training-only estimate, not a test result."
    )
    with st.container(border=True):
        surface_heading("Precision / recall trade-off", "Threshold set using training-only out-of-fold predictions")
        st.markdown(
            f"At **{DEFAULT_THRESHOLD:.3f}**, precision is "
            f"**{improved_metrics['precision']:.3f}** and recall is "
            f"**{improved_metrics['recall']:.3f}**. Raising the threshold generally "
            "reduces positive classifications and false positives, but may increase "
            "missed churners. Threshold choice should reflect intervention capacity "
            "and the relative costs of those errors."
        )

    section_heading("Ranking quality", "Saved baseline evaluation curves · held-out test")
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            surface_heading("ROC curve", "Baseline model comparison · test split")
            figure_or_notice(FIGURES / "roc_curves.png")
    with right:
        with st.container(border=True):
            surface_heading("Precision–recall curve", "Baseline model comparison · test split")
            figure_or_notice(FIGURES / "precision_recall_curves.png")

    st.subheader("Additional baseline model views")
    extra_columns = st.columns(3)
    for column, name, title in zip(
        extra_columns,
        ("model_comparison.png", "confusion_matrix_decision_tree.png",
         "confusion_matrix_random_forest.png"),
        ("Metric comparison", "Decision Tree · test", "Random Forest · test"),
    ):
        with column:
            figure_or_notice(FIGURES / name, title)

    st.subheader("Confusion matrices · held-out test")
    fp = candidate["oof_selected_threshold"]["false_positives"]
    fn = candidate["oof_selected_threshold"]["false_negatives"]
    total_yes = evaluation["split"]["testing_class_counts"]["Yes"]
    total_no = evaluation["split"]["testing_class_counts"]["No"]
    improved_confusion = [[total_no - fp, fp], [fn, total_yes - fn]]
    baseline_confusion = evaluation["models"]["gradient_boosting"]["test_metrics"][
        "confusion_matrix"
    ]
    baseline_matrix, improved_matrix = st.columns(2, gap="medium")
    with baseline_matrix:
        with st.container(border=True):
            surface_heading("Baseline Gradient Boosting", "Default threshold · 0.500")
            show_plotly(
                confusion_figure(baseline_confusion, "Actual vs predicted"),
                height=280,
                key="baseline_confusion_matrix",
            )
    with improved_matrix:
        with st.container(border=True):
            surface_heading("Improved Gradient Boosting", f"Selected threshold · {DEFAULT_THRESHOLD:.3f}")
            show_plotly(
                confusion_figure(improved_confusion, "Actual vs predicted"),
                height=280,
                key="improved_confusion_matrix",
            )
    st.caption(
        "Counts are reconstructed from the saved improvement summary's test-set false "
        "positive/negative counts and saved test class counts. The test set was not used "
        "to choose the threshold."
    )
    st.caption(
        f"Baseline Gradient Boosting at 0.500: precision "
        f"{baseline['precision']:.3f}, recall {baseline['recall']:.3f}, "
        f"F1 {baseline['f1']:.3f}. The improved pipeline's test ROC-AUC and average "
        "precision are nearly unchanged; the visible F1 difference primarily reflects "
        "its operating threshold."
    )


def render_explainability() -> None:
    page_header(
        "Explainable AI",
        "Explore saved feature contributions for selected fitted-model predictions.",
        "Explainable AI",
    )
    summary = cached_json(str(REPORTS / "shap" / "shap_explanation_summary.json"))
    importance = cached_csv(str(REPORTS / "shap" / "global_feature_importance.csv"))
    st.caption(
        f"Saved explainer · {summary['explainer']} · raw model output is log-odds, not probability."
    )
    st.info(
        "These saved explanations are for the original baseline Gradient Boosting model. "
        "They are not recalculated for the improved model."
    )
    section_heading("Global feature influence", "Saved SHAP results · sampled held-out customers")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            surface_heading("SHAP summary", "Feature values and direction of model output")
            figure_or_notice(SHAP_FIGURES / "shap_summary.png")
    with right:
        with st.container(border=True):
            surface_heading("Global feature importance", "Grouped to original customer attributes")
            figure_or_notice(SHAP_FIGURES / "shap_global_importance_by_original_feature.png")
            top_importance = importance.sort_values(
                "mean_absolute_shap_raw_output", ascending=True
            ).tail(10)
            fig = go.Figure(
                go.Bar(
                    x=top_importance["mean_absolute_shap_raw_output"],
                    y=top_importance["feature"],
                    orientation="h",
                    marker_color=PALETTE["violet"],
                    hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4f}<extra></extra>",
                )
            )
            fig.update_layout(
                showlegend=False,
                xaxis={"title": "Mean absolute contribution (log-odds)"},
                yaxis={"title": ""},
            )
            show_plotly(fig, height=310, key="shap_global_importance")
    section_heading("Feature ranking", "Mean absolute contribution on raw log-odds scale")
    shown = importance.rename(
        columns={
            "feature": "Feature",
            "mean_absolute_shap_raw_output": "Mean |SHAP| (log-odds)",
            "mean_signed_shap_raw_output": "Mean signed SHAP (log-odds)",
        }
    )
    st.dataframe(shown, hide_index=True, width="stretch")
    with st.container(border=True):
        surface_heading("Reading a SHAP contribution", "Model behavior, not causality")
        st.markdown(
            "A positive SHAP contribution moves the model’s raw output toward higher "
            "estimated churn; a negative contribution moves it lower. Mean absolute "
            "contribution summarizes influence magnitude in the explained sample. "
            "None of these values establish a causal reason for churn."
        )

    section_heading("Individual explanations", "Saved examples only · actual labels shown for context")
    individual = cached_csv(str(REPORTS / "shap" / "individual_explanations.csv"))
    customers = (
        individual.groupby(
            ["test_row_index", "actual_churn_label", "predicted_churn_probability"],
            as_index=False,
        )
        .first()
        .sort_values("test_row_index")
    )
    choices = customers["test_row_index"].astype(int).tolist()
    selected = st.selectbox("Saved test customer example", choices)
    customer = customers.loc[customers["test_row_index"].eq(selected)].iloc[0]
    waterfall_path = saved_shap_waterfall_path(summary, int(selected))
    kpi_cards(
        [
            ("Saved model probability", f"{customer['predicted_churn_probability']:.1%}", "Original baseline model", "gauge"),
            ("Observed label", str(customer["actual_churn_label"]), "Held-out test outcome", "badge-check"),
            ("Example", f"{choices.index(int(selected)) + 1} of {len(choices)}", "Saved explanation", "layers"),
        ]
    )
    with st.container(border=True):
        surface_heading("Contribution waterfall", "Saved SHAP values · raw log-odds")
        figure_or_notice(waterfall_path)
    contributions = individual.loc[
        individual["test_row_index"].eq(selected),
        ["feature", "feature_value", "shap_value_raw_output", "contribution_direction"],
    ].rename(
        columns={
            "feature": "Feature",
            "feature_value": "Observed feature value",
            "shap_value_raw_output": "Contribution (log-odds)",
            "contribution_direction": "Model-output direction",
        }
    )
    st.dataframe(contributions, hide_index=True, width="stretch")
    st.caption(
        "These are selected examples from the saved explanation output, not explanations "
        "for customers entered into the prediction form."
    )


def segment_distribution(
    title: str,
    icon_name: str,
    values: list[tuple[str, float]],
) -> str:
    total = sum(value for _, value in values)
    segments = []
    legend = []
    for label, value in values:
        width = max(0.0, value / total * 100) if total else 0.0
        escaped_label = html.escape(label)
        segments.append(
            f'<span style="width:{width:.3f}%" title="{escaped_label}: {value:.1f}%"></span>'
        )
        legend.append(f"<span>{escaped_label} {value:.0f}%</span>")
    return (
        '<div class="distribution">'
        f'<div class="distribution-title">{lucide_svg(icon_name, 15)}{html.escape(title)}</div>'
        f'<div class="distribution-bar">{"".join(segments)}</div>'
        f'<div class="distribution-legend">{"".join(legend)}</div>'
        "</div>"
    )


def render_segmentation() -> None:
    page_header(
        "Customer Segments",
        "Compare three exploratory groups from the saved K-Means analysis.",
        "Customer Segments",
    )
    profiles = cached_csv(str(REPORTS / "cluster_profiles.csv"))
    churn = cached_csv(str(REPORTS / "cluster_churn_comparison.csv"))
    contracts = cached_csv(str(REPORTS / "cluster_contract_distribution.csv"))
    internet = cached_csv(str(REPORTS / "cluster_internet_distribution.csv"))
    section_heading("Segment profiles", "Observed churn added after clustering · not a model input")
    segment_columns = st.columns(3, gap="small")
    for column, (_, row) in zip(segment_columns, profiles.iterrows()):
        cluster_id = int(row["Cluster"])
        churn_row = churn.loc[churn["Cluster"].eq(cluster_id)].iloc[0]
        contract_row = contracts.loc[contracts["Cluster"].eq(cluster_id)].iloc[0]
        internet_row = internet.loc[internet["Cluster"].eq(cluster_id)].iloc[0]
        churn_rate = float(churn_row["percent__Yes"])
        contract_distribution = segment_distribution(
            "Contract distribution",
            "file-spreadsheet",
            [
                ("Month-to-month", float(contract_row["contract_percent__Month-to-month"])),
                ("1 year", float(contract_row["contract_percent__One year"])),
                ("2 year", float(contract_row["contract_percent__Two year"])),
            ],
        )
        internet_distribution = segment_distribution(
            "Internet service",
            "wifi",
            [
                ("DSL", float(internet_row["internet_percent__DSL"])),
                ("Fiber optic", float(internet_row["internet_percent__Fiber optic"])),
                ("No service", float(internet_row["internet_percent__No"])),
            ],
        )
        column.markdown(
            f"""
            <div class="segment-card">
              <div class="segment-top">
                <span class="segment-name-wrap">
                  <span class="segment-dot cluster-{cluster_id}"></span>
                  <span class="segment-name">Cluster {cluster_id}</span>
                </span>
                <span class="segment-share">{row['customer_percent']:.1f}% of sample</span>
              </div>
              <div class="segment-count">{int(row['customer_count']):,}
                <span>customers</span></div>
              <div class="segment-stats">
                <div class="segment-stat">
                  <span class="segment-stat-icon">{lucide_svg("clock-3", 17)}</span>
                  <div><div class="segment-stat-label">Average tenure</div>
                    <div class="segment-stat-value">{row['average_tenure']:.1f} months</div></div>
                </div>
                <div class="segment-stat">
                  <span class="segment-stat-icon">{lucide_svg("credit-card", 17)}</span>
                  <div><div class="segment-stat-label">Monthly charges</div>
                    <div class="segment-stat-value">${row['average_monthly_charges']:.2f}</div></div>
                </div>
              </div>
              <div class="segment-churn">
                <div class="segment-churn-heading">
                  <span class="segment-churn-label">Observed churn</span>
                  <span class="segment-churn-value">{churn_rate:.1f}%</span>
                </div>
                <div class="segment-progress">
                  <span style="width:{min(100.0, max(0.0, churn_rate)):.2f}%"></span>
                </div>
              </div>
              {contract_distribution}
              {internet_distribution}
            </div>
            """,
            unsafe_allow_html=True,
        )

    profile_display = profiles.merge(
        churn[["Cluster", "percent__Yes"]].rename(columns={"percent__Yes": "observed_churn_rate"}),
        on="Cluster",
    ).rename(
        columns={
            "Cluster": "Cluster",
            "average_tenure": "Avg. tenure (months)",
            "average_monthly_charges": "Avg. monthly charges",
            "average_total_charges": "Avg. total charges",
            "observed_churn_rate": "Observed churn (%)",
        }
    )
    columns = [
        "Cluster", "customer_count", "customer_percent", "Avg. tenure (months)",
        "Avg. monthly charges", "Avg. total charges", "Observed churn (%)",
    ]
    section_heading("Segment comparison", "Customer count, spending and observed churn")
    st.dataframe(profile_display[columns], hide_index=True, width="stretch")
    metric_left, metric_right = st.columns(2, gap="medium")
    with metric_left:
        with st.container(border=True):
            surface_heading("Cluster size", "Number of customers in each saved segment")
            fig = go.Figure(
                go.Bar(
                    x=[f"Cluster {int(value)}" for value in profiles["Cluster"]],
                    y=profiles["customer_count"],
                    marker_color=[PALETTE["violet"], PALETTE["purple"], PALETTE["secondary"]],
                    text=[f"{int(value):,}" for value in profiles["customer_count"]],
                    textposition="outside",
                    hovertemplate="%{x}<br>%{y:,} customers<extra></extra>",
                )
            )
            fig.update_layout(showlegend=False, yaxis={"title": "Customers"})
            show_plotly(fig, height=260, key="segment_sizes")
    with metric_right:
        with st.container(border=True):
            surface_heading("Observed churn rate", "Descriptive outcome after clustering")
            fig = go.Figure(
                go.Bar(
                    x=[f"Cluster {int(value)}" for value in churn["Cluster"]],
                    y=churn["percent__Yes"],
                    marker_color=[PALETTE["risk"], PALETTE["warning"], PALETTE["positive"]],
                    text=[f"{value:.1f}%" for value in churn["percent__Yes"]],
                    textposition="outside",
                    hovertemplate="%{x}<br>Observed churn: %{y:.1f}%<extra></extra>",
                )
            )
            fig.update_layout(
                showlegend=False,
                yaxis={"title": "Observed churn (%)", "range": [0, 55]},
            )
            show_plotly(fig, height=260, key="segment_churn_rates")

    section_heading("Cluster visualisation", "Saved PCA projection and profile charts")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            surface_heading("PCA projection", "Two-component view of the saved clustering")
            figure_or_notice(CLUSTER_FIGURES / "clusters_pca_2d.png")
        with st.container(border=True):
            surface_heading("Contract distribution", "Within-cluster percentage")
            contract_columns = [
                "Month-to-month",
                "One year",
                "Two year",
            ]
            fig = go.Figure()
            for label, color in zip(
                contract_columns,
                (PALETTE["violet"], PALETTE["purple"], PALETTE["secondary"]),
            ):
                fig.add_bar(
                    name=label,
                    x=[f"Cluster {int(value)}" for value in contracts["Cluster"]],
                    y=contracts[f"contract_percent__{label}"],
                    marker_color=color,
                    hovertemplate=f"{label}: %{{y:.1f}}%<extra></extra>",
                )
            fig.update_layout(
                barmode="stack",
                yaxis={"title": "Customers (%)", "range": [0, 100]},
                legend={"orientation": "h", "y": 1.13},
            )
            show_plotly(fig, height=285, key="segment_contract_distribution")
    with right:
        with st.container(border=True):
            surface_heading("Observed churn", "Descriptive comparison after clustering")
            figure_or_notice(CLUSTER_FIGURES / "churn_distribution_by_cluster.png")
        with st.container(border=True):
            surface_heading("Internet service", "Within-cluster percentage")
            internet_columns = ["DSL", "Fiber optic", "No"]
            fig = go.Figure()
            for label, color in zip(
                internet_columns,
                (PALETTE["purple"], PALETTE["violet"], PALETTE["secondary"]),
            ):
                fig.add_bar(
                    name=label,
                    x=[f"Cluster {int(value)}" for value in internet["Cluster"]],
                    y=internet[f"internet_percent__{label}"],
                    marker_color=color,
                    hovertemplate=f"{label}: %{{y:.1f}}%<extra></extra>",
                )
            fig.update_layout(
                barmode="stack",
                yaxis={"title": "Customers (%)", "range": [0, 100]},
                legend={"orientation": "h", "y": 1.13},
            )
            show_plotly(fig, height=285, key="segment_internet_distribution")
    with st.container(border=True):
        surface_heading("Numeric cluster profiles", "Saved analysis")
        figure_or_notice(CLUSTER_FIGURES / "cluster_numeric_profiles.png")
    st.caption(
        "Observed churn rates are descriptive, do not establish that cluster traits cause "
        "churn, and do not validate future behavior. PCA compresses the original feature "
        "space into two dimensions and can obscure structure."
    )

    st.subheader("New customer cluster assignment")
    st.warning(
        "Unavailable: this workspace contains the saved cluster profiles and plots, "
        "but no persisted K-Means estimator or fitted clustering preprocessing pipeline. "
        "The dashboard will not refit or approximate the clusters."
    )
    st.button("Cluster assignment unavailable", disabled=True)


def render_batch_prediction(api_available: bool) -> None:
    page_header(
        "Batch Prediction",
        "Score customer records in bulk with the saved improved model.",
        "Batch Prediction",
        "Prediction API available" if api_available else "Prediction API unavailable",
    )
    st.markdown(
        """
        <div class="upload-empty">
          <div class="upload-title">Upload a customer file</div>
          <div class="upload-copy">
            CSV format · include all 19 customer features. <code>customerID</code> is
            optional and will be preserved in the output. <code>Churn</code> is optional
            metadata and is never sent to the model. Blank numeric values are handled by
            the saved pipeline.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader("Customer CSV", type=["csv"], accept_multiple_files=False)
    if uploaded is None:
        with st.container(border=True):
            surface_heading("Ready when you are", "Your file is checked before any predictions are produced")
            st.markdown(
                f"Required input fields: **{len(MODEL_FEATURES)}** · "
                f"Classification threshold: **{DEFAULT_THRESHOLD:.3f}** · "
                "Output includes the estimated probability, threshold-based class, "
                "and optional customer identifier."
            )
        return
    try:
        batch = pd.read_csv(uploaded)
        customers = customer_records_from_frame(batch)
        response = predict_batch(customers)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not read the CSV file: {error}")
        return
    except ValueError as error:
        st.error(str(error))
        return
    except PredictionAPIError as error:
        st.error(f"Prediction service unavailable: {error}")
        return

    try:
        results = batch_results_frame(batch, response)
    except PredictionAPIError as error:
        st.error(str(error))
        return

    predictions = response["predictions"]
    total = int(response["total_records"])
    successful = int(response["successful_records"])
    invalid = int(response["invalid_records"])
    positive_count = sum(
        item.get("predicted_churn") == "Yes" for item in predictions
    )
    if invalid:
        st.warning(
            f"Received {total:,} row(s): {successful:,} scored and "
            f"{invalid:,} rejected by API validation. Invalid rows are included "
            "in the downloadable results with field-level errors."
        )
    else:
        st.success(
            f"Validated and scored all {successful:,} customer row(s) through the API."
        )
    threshold = next(
        (
            float(item["threshold"])
            for item in predictions
            if item.get("threshold") is not None
        ),
        DEFAULT_THRESHOLD,
    )
    kpi_cards(
        [
            ("Rows scored", f"{successful:,}", f"{invalid:,} invalid", "file-spreadsheet"),
            (
                "Predicted churn",
                f"{positive_count:,}",
                f"{positive_count / successful:.1%} of scored rows"
                if successful
                else "No valid rows",
                "target",
            ),
            ("Below threshold", f"{successful - positive_count:,}", "Predicted class: No", "activity"),
            ("Threshold", f"{threshold:.3f}", "API model threshold", "gauge"),
        ]
    )
    with st.container(border=True):
        surface_heading(
            "Prediction summary",
            f"Classification at the API threshold {threshold:.3f}",
        )
        fig = go.Figure(
            go.Pie(
                labels=["Predicted No", "Predicted Yes"],
                values=[successful - positive_count, positive_count],
                hole=0.67,
                sort=False,
                marker={"colors": [PALETTE["violet"], PALETTE["risk"]]},
                textinfo="label+value",
                hovertemplate="%{label}: %{value:,} rows (%{percent})<extra></extra>",
            )
        )
        show_plotly(fig, height=250, key="batch_prediction_summary")
    section_heading("Prediction results", "Estimated probability and class for each uploaded row")
    st.dataframe(results.head(100), hide_index=True, width="stretch")
    st.caption(
        "Showing up to the first 100 rows; the download contains all input rows "
        "and validation results."
    )
    st.download_button(
        "Download predictions as CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="churniq_batch_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def main() -> None:
    inject_styles()
    try:
        data = cached_dataset()
        evaluation = cached_json(str(REPORTS / "model_evaluation_summary.json"))
        improvement = cached_json(str(REPORTS / "model_improvement_summary.json"))
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()
    service_status = cached_prediction_service_status()

    if "active_page" not in st.session_state or st.session_state["active_page"] not in PAGES:
        st.session_state["active_page"] = "Dashboard"
    if "mobile_navigation" not in st.session_state:
        st.session_state["mobile_navigation"] = st.session_state["active_page"]
    navigation_column, content_column = st.columns(
        [1, 3],
        gap="small",
        vertical_alignment="top",
    )
    with navigation_column:
        with st.container(key="navigation_panel"):
            st.markdown(
                """
                <div class="brand">
                  <div class="brand-mark">""" + lucide_svg("layout-dashboard", 21) + """</div>
                  <div><div class="brand-name">ChurnIQ</div>
                    <div class="brand-subtitle">Customer Intelligence Platform</div></div>
                </div>
                <div class="nav-label">Workspace</div>
                """,
                unsafe_allow_html=True,
            )
            for page_name in PAGES:
                if st.button(
                    page_name,
                    key=f"navigate_{PAGE_KEYS[page_name]}",
                    type="primary" if st.session_state["active_page"] == page_name else "secondary",
                    width="stretch",
                ):
                    st.session_state["active_page"] = page_name
                    st.session_state["mobile_navigation"] = page_name
                    st.rerun()
            st.markdown(
                f"""
                <div class="sidebar-status">
                  <div class="sidebar-status-title"><span class="status-dot"></span>
                    {'Prediction API available' if service_status['available'] else 'Prediction API unavailable'}
                  </div>
                  <div class="sidebar-meta">{html.escape(service_status.get('model_name', 'Start the API to enable predictions.'))}</div>
                  <div class="sidebar-meta">Threshold · {service_status.get('threshold', DEFAULT_THRESHOLD):.3f}</div>
                  <div class="sidebar-meta">Dataset · IBM Telco Customer Churn</div>
                  <div class="sidebar-meta">Static observational dataset</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    page = st.session_state["active_page"]
    with content_column:
        if not service_status["available"] and page in {
            "Churn Prediction",
            "Batch Prediction",
        }:
            st.error(
                "The prediction backend is unavailable. Start the FastAPI service "
                "and confirm CHURNIQ_API_URL before submitting predictions. "
                f"{service_status['message']}"
            )
        if page == "Dashboard":
            render_overview(data, improvement)
        elif page == "Churn Prediction":
            render_prediction(data, service_status["available"])
        elif page == "Model Analytics":
            render_model_performance(evaluation, improvement)
        elif page == "Explainable AI":
            render_explainability()
        elif page == "Customer Segments":
            render_segmentation()
        else:
            render_batch_prediction(service_status["available"])


if __name__ == "__main__":
    main()
