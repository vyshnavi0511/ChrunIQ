"""Shared visual system and Streamlit CSS for ChurnIQ."""

from __future__ import annotations

import streamlit as st

from app.icons import lucide_mask_data_uri

PALETTE = {
    "outer": "#B8B5E8",
    "workspace": "#1B263A",
    "content": "#202D43",
    "sidebar": "#172337",
    "card": "#202D43",
    "border": "#34435C",
    "violet": "#705BFF",
    "purple": "#A18CFF",
    "text": "#F1F3FA",
    "secondary": "#A7B0C3",
    "muted": "#77849C",
    "positive": "#73DDA9",
    "warning": "#F4BF69",
    "risk": "#F17D8B",
}

PAGE_ICONS = {
    "dashboard": "layout-dashboard",
    "churn_prediction": "target",
    "model_analytics": "chart-no-axes-combined",
    "explainable_ai": "brain-circuit",
    "customer_segments": "users",
    "batch_prediction": "file-spreadsheet",
}

def _icon_rules() -> str:
    rules = []
    for key, name in PAGE_ICONS.items():
        uri = lucide_mask_data_uri(name)
        rules.append(
            f"""
            .st-key-navigate_{key} button p::before {{
                -webkit-mask-image: url("{uri}");
                mask-image: url("{uri}");
            }}
            """
        )
    return "\n".join(rules)


def inject_styles() -> None:
    """Apply the shared ChurnIQ shell, typography, controls, and icon styles."""
    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: dark;
            --outer: {PALETTE["outer"]};
            --workspace: {PALETTE["workspace"]};
            --content: {PALETTE["content"]};
            --sidebar: {PALETTE["sidebar"]};
            --card: {PALETTE["card"]};
            --border: {PALETTE["border"]};
            --violet: {PALETTE["violet"]};
            --purple: {PALETTE["purple"]};
            --text: {PALETTE["text"]};
            --secondary: {PALETTE["secondary"]};
            --muted: {PALETTE["muted"]};
            --positive: {PALETTE["positive"]};
            --warning: {PALETTE["warning"]};
            --risk: {PALETTE["risk"]};
        }}
        html, body, [class*="css"] {{
            font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont,
                         "Segoe UI", sans-serif;
        }}
        .stApp, [data-testid="stAppViewContainer"] {{
            background: var(--outer);
            color: var(--text);
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stToolbar"], [data-testid="stSidebar"] {{ display: none; }}
        .block-container {{
            max-width: none;
            width: calc(100% - 16px);
            box-sizing: border-box;
            height: auto !important;
            flex: 0 0 auto;
            align-self: stretch;
            min-height: calc(100vh - 16px);
            margin: 8px auto;
            padding: 24px;
            border: 1px solid var(--border);
            border-radius: 12px;
            background: var(--workspace);
        }}
        h1, h2, h3, h4 {{
            color: var(--text); letter-spacing: -.025em; font-weight: 650;
        }}
        h1 {{ font-size: 28px; margin: .15rem 0 .22rem; }}
        .page-header h1 {{
            font-size: 28px !important;
            line-height: 1.2 !important; margin: .1rem 0 .2rem !important;
        }}
        h2 {{ font-size: 19px; margin-top: .2rem; }}
        h3 {{ font-size: 16px; }}
        p, li {{ color: var(--secondary); font-size: 14px; }}
        .stCaption, [data-testid="stCaptionContainer"] {{ color: var(--muted); }}
        [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] {{
            margin-bottom: .12rem;
        }}
        .brand {{
            display: flex; align-items: center; gap: .62rem; padding: .35rem .25rem .75rem;
        }}
        .brand-mark {{
            display: grid; place-items: center; width: 2.35rem; height: 2.35rem;
            flex: 0 0 auto; border-radius: 10px; color: var(--text);
            background: var(--violet); border: 1px solid var(--violet);
        }}
        .brand-mark .lucide {{ width: 21px; height: 21px; }}
        .brand-name {{ color: var(--text); font-size: 1.03rem; font-weight: 720; }}
        .brand-subtitle {{ color: var(--secondary); font-size: .75rem; margin-top: .1rem; }}
        .nav-label {{
            color: var(--muted); font-size: .72rem; text-transform: uppercase;
            letter-spacing: .13em; font-weight: 700; padding: .4rem .3rem .6rem;
        }}
        .st-key-navigation_panel {{
            padding: .5rem .75rem .75rem; border: 0; background: transparent;
        }}
        .st-key-navigation_panel {{
            display: flex; flex-direction: column;
            min-height: calc(100vh - 100px) !important;
        }}
        .st-key-navigation_panel > [data-testid="stElementContainer"]:has(.sidebar-status) {{
            margin-top: auto;
        }}
        main div[data-testid="stHorizontalBlock"]:has(.st-key-navigation_panel) {{
            align-items: stretch;
        }}
        main div[data-testid="stHorizontalBlock"]:has(.st-key-navigation_panel) > div:nth-child(1),
        main div[data-testid="stHorizontalBlock"]:has(.st-key-navigation_panel) > div:nth-child(2) {{
            min-height: calc(100vh - 66px);
            box-sizing: border-box;
            border: 1px solid var(--border);
        }}
        main div[data-testid="stHorizontalBlock"]:has(.st-key-navigation_panel) > div:nth-child(1) {{
            flex: 0 0 250px !important; width: 250px !important; max-width: 250px !important;
            border-radius: 11px; background: var(--sidebar);
        }}
        main div[data-testid="stHorizontalBlock"]:has(.st-key-navigation_panel) > div:nth-child(2) {{
            flex: 1 1 0% !important; width: auto !important; max-width: none !important;
            min-width: 0; background: transparent; border: 0;
        }}
        .st-key-navigation_panel button[kind="secondary"],
        .st-key-navigation_panel button[kind="primary"] {{
            width: 100%; justify-content: flex-start; text-align: left;
            border-radius: 9px; min-height: 2.8rem; padding: .4rem .65rem;
        }}
        .st-key-navigation_panel button[kind="secondary"] {{
            color: var(--secondary); background: transparent; border: 1px solid transparent;
        }}
        .st-key-navigation_panel button[kind="secondary"]:hover {{
            color: var(--text); background: var(--content); border-color: var(--border);
        }}
        .st-key-navigation_panel button[kind="primary"] {{
            color: var(--text); background: var(--violet); border: 1px solid var(--violet);
        }}
        .st-key-navigation_panel button p {{
            display: flex; align-items: center; gap: .78rem;
            font-size: 14px; font-weight: 550; line-height: 1.2;
        }}
        .st-key-navigation_panel button p::before {{
            content: ""; display: block; width: 20px; height: 20px; flex: 0 0 20px;
            background: currentColor; -webkit-mask-repeat: no-repeat;
            mask-repeat: no-repeat; -webkit-mask-position: center; mask-position: center;
            -webkit-mask-size: contain; mask-size: contain;
        }}
        .st-key-navigation_panel hr {{ border-color: var(--border); margin: .8rem 0; }}
        .sidebar-status {{
            border: 1px solid var(--border); border-radius: 12px;
            background: var(--card); padding: .72rem .75rem; margin-top: .8rem;
        }}
        .sidebar-status-title {{
            color: var(--text); font-size: .84rem; font-weight: 650;
            display: flex; align-items: center; gap: .45rem;
        }}
        .status-dot {{
            display: inline-block; width: .43rem; height: .43rem;
            flex: 0 0 auto; border-radius: 99px; background: var(--positive);
        }}
        .sidebar-meta {{ color: var(--secondary); font-size: 12px; margin-top: .3rem; }}
        .page-header {{
            display: flex; justify-content: space-between; align-items: flex-end;
            gap: 1rem; margin: .2rem 0 1.1rem;
        }}
        .topbar-breadcrumb {{
            display: flex; align-items: center; min-height: 2.45rem;
            color: var(--secondary); font-size: .8rem; letter-spacing: .015em;
        }}
        .page-subtitle {{ color: var(--secondary); font-size: 14px; margin: .13rem 0 0; }}
        .ready-pill {{
            white-space: nowrap; border: 1px solid var(--border);
            color: var(--positive); border-radius: 8px; padding: .34rem .62rem;
            font-size: 12px; background: var(--card); margin-bottom: .2rem;
        }}
        .topbar-profile {{
            display: flex; justify-content: flex-end; align-items: center; gap: .58rem;
            color: var(--secondary); font-size: .82rem; min-height: 2.45rem;
        }}
        .profile-mark {{
            display: grid; place-items: center; width: 2.15rem; height: 2.15rem;
            border-radius: 9px; color: var(--purple); background: var(--card);
            border: 1px solid var(--border);
        }}
        .profile-mark .lucide {{ width: 19px; height: 19px; }}
        .search-icon {{
            min-height: 2.45rem; display: grid; place-items: center;
            color: var(--secondary);
        }}
        .search-icon .lucide {{ width: 19px; height: 19px; }}
        .st-key-mobile_nav_container {{ display: none; }}
        .kpi-card {{
            min-height: 110px; box-sizing: border-box; position: relative;
            padding: 16px; border: 1px solid var(--border);
            border-radius: 11px; background: var(--card);
        }}
        .kpi-card:hover {{
            border-color: var(--purple);
        }}
        .kpi-label {{ color: var(--secondary); font-size: 13px; font-weight: 550; }}
        .kpi-value {{
            color: var(--text); font-size: 32px; line-height: 1.2;
            font-weight: 700; letter-spacing: -.035em; margin-top: .42rem;
        }}
        .kpi-note {{ color: var(--secondary); font-size: 12px; margin-top: .28rem; }}
        .kpi-icon {{
            position: absolute; right: .88rem; top: .78rem; color: var(--purple);
            border: 1px solid var(--border); border-radius: 9px;
            width: 2.25rem; height: 2.25rem; display: grid; place-items: center;
            background: var(--sidebar);
        }}
        .kpi-icon .lucide {{ width: 21px; height: 21px; }}
        .surface {{
            background: var(--card); border: 1px solid var(--border);
            border-radius: 11px; padding: 16px;
        }}
        .surface-title {{ color: var(--text); font-size: 16px; font-weight: 640; }}
        .surface-subtitle {{ color: var(--secondary); font-size: 12px; margin-top: .2rem; }}
        .insight-row {{
            padding: .68rem .1rem .68rem .75rem;
            border-left: 2px solid var(--purple);
            border-bottom: 1px solid var(--border);
            color: var(--secondary); font-size: 13px; line-height: 1.45;
        }}
        .insight-row:last-child {{ border-bottom: 0; padding-bottom: .1rem; }}
        .section-heading {{
            display: flex; align-items: end; justify-content: space-between;
            gap: .75rem; margin: 22px 0 12px;
        }}
        .section-heading h2 {{ margin: 0; font-size: 19px; font-weight: 620; }}
        .section-heading span {{ color: var(--secondary); font-size: 12px; }}
        .segment-card {{
            min-height: 300px; height: 100%; box-sizing: border-box;
            padding: 16px; border: 1px solid var(--border);
            border-radius: 11px; background: var(--card);
        }}
        .segment-card:hover {{ border-color: var(--purple); }}
        .segment-top {{ display: flex; justify-content: space-between; align-items: center; gap: .5rem; }}
        .segment-name-wrap {{ display: flex; align-items: center; gap: .48rem; }}
        .segment-dot {{ width: .58rem; height: .58rem; border-radius: 99px; }}
        .cluster-0 {{ background: var(--violet); }}
        .cluster-1 {{ background: var(--purple); }}
        .cluster-2 {{ background: var(--purple); }}
        .segment-name {{ color: var(--text); font-weight: 650; font-size: .98rem; }}
        .segment-share {{ color: var(--purple); font-size: .76rem; white-space: nowrap; }}
        .segment-count {{ color: var(--text); font-size: 1.65rem; font-weight: 700; margin: .52rem 0 .62rem; }}
        .segment-count span {{ color: var(--secondary); font-size: .84rem; font-weight: 450; }}
        .segment-stats {{ display: grid; grid-template-columns: 1fr 1fr; gap: .55rem; }}
        .segment-stat {{
            min-width: 0; display: flex; align-items: center; gap: .48rem;
            padding: .52rem; border: 1px solid var(--border);
            border-radius: 9px; background: var(--content);
        }}
        .segment-stat-icon {{ color: var(--purple); display: grid; place-items: center; }}
        .segment-stat-icon .lucide {{ width: 17px; height: 17px; }}
        .segment-stat-label {{ color: var(--secondary); font-size: .7rem; line-height: 1.2; }}
        .segment-stat-value {{ color: var(--text); font-size: .88rem; font-weight: 620; margin-top: .12rem; }}
        .segment-churn {{ margin: .62rem 0; }}
        .segment-churn-heading {{ display: flex; justify-content: space-between; gap: .5rem; }}
        .segment-churn-label {{ color: var(--secondary); font-size: .78rem; }}
        .segment-churn-value {{ color: var(--risk); font-size: .9rem; font-weight: 650; }}
        .segment-progress {{
            height: 6px; margin-top: .38rem; border-radius: 99px; overflow: hidden;
            background: var(--border);
        }}
        .segment-progress span {{ display: block; height: 100%; border-radius: inherit; background: var(--risk); }}
        .distribution {{ margin-top: .48rem; }}
        .distribution-title {{
            display: flex; align-items: center; gap: .42rem;
            color: var(--secondary); font-size: .76rem; font-weight: 570;
        }}
        .distribution-title .lucide {{ width: 15px; height: 15px; color: var(--purple); }}
        .distribution-bar {{
            height: 7px; display: flex; overflow: hidden; margin-top: .36rem;
            border-radius: 99px; background: var(--border);
        }}
        .distribution-bar span {{ min-width: 1px; }}
        .distribution-bar span:nth-child(1) {{ background: var(--violet); }}
        .distribution-bar span:nth-child(2) {{ background: var(--purple); }}
        .distribution-bar span:nth-child(3) {{ background: var(--violet); }}
        .distribution-legend {{
            display: flex; flex-wrap: wrap; gap: .24rem .55rem;
            margin-top: .3rem; color: var(--secondary); font-size: .72rem;
        }}
        .distribution-legend span {{ white-space: nowrap; }}
        .risk-panel {{
            border: 1px solid var(--border); border-radius: 11px;
            background: var(--card); padding: 18px; margin: .5rem 0 1rem;
        }}
        .risk-panel.risk-yes {{ border-color: var(--risk); }}
        .risk-panel.risk-no {{ border-color: var(--positive); }}
        .risk-overline {{ color: var(--secondary); text-transform: uppercase; letter-spacing: .1em; font-size: 12px; }}
        .risk-value {{ font-size: 32px; color: var(--text); font-weight: 700; margin: .25rem 0; }}
        .risk-outcome {{ color: var(--text); font-size: 16px; font-weight: 650; }}
        .risk-detail {{ color: var(--secondary); font-size: 13px; margin-top: .35rem; }}
        .upload-empty {{
            border: 1px dashed var(--border); background: var(--card);
            border-radius: 11px; padding: 16px; margin: .3rem 0 .8rem;
        }}
        .upload-title {{ color: var(--text); font-weight: 620; font-size: 16px; }}
        .upload-copy {{ color: var(--secondary); font-size: 14px; margin-top: .35rem; line-height: 1.5; }}
        [data-testid="stFileUploader"] section {{
            background: var(--card); border: 1px dashed var(--border); border-radius: 11px;
        }}
        [data-testid="stFileUploader"] button {{ border-radius: 8px; }}
        [data-testid="stForm"] {{ border: 0; padding: 0; background: transparent; }}
        [data-testid="stForm"] [data-testid="stVerticalBlockBorderWrapper"] {{
            border-color: var(--border); border-radius: 11px; background: var(--card);
        }}
        [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] [role="combobox"] {{
            background: var(--content); border-color: var(--border); border-radius: 8px;
            color: var(--text); min-height: 2.55rem;
        }}
        [data-testid="stSlider"] [role="slider"] {{ accent-color: var(--violet); }}
        [data-testid="stTextInput"] label, [data-testid="stNumberInput"] label,
        [data-testid="stSelectbox"] label, [data-testid="stSlider"] label {{
            color: var(--secondary);
        }}
        [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button,
        [data-testid="stDownloadButton"] button {{
            border-radius: 9px;
        }}
        [data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {{
            border-color: var(--purple);
        }}
        [data-testid="stAlert"] {{ border-radius: 10px; }}
        [data-testid="stDataFrame"] {{ border: 1px solid var(--border); border-radius: 10px; }}
        [data-testid="stImage"] img {{ border-radius: 10px; }}
        [data-testid="stPlotlyChart"] {{ border-radius: 11px; max-width: 100%; }}
        [data-testid="stMetric"] {{
            background: var(--card); border: 1px solid var(--border);
            border-radius: 12px; padding: .7rem .82rem;
        }}
        .st-key-workspace_search [data-testid="stTextInput"] input {{ min-height: 2.45rem; }}
        .st-key-workspace_search [data-testid="stFormSubmitButton"] button {{ min-height: 2.45rem; }}
        .st-key-mobile_nav_container [data-testid="stSelectbox"] {{ margin-top: .25rem; }}
        {_icon_rules()}
        @media (max-width: 1050px) {{
            .block-container {{
                width: calc(100% - 12px); margin: 6px auto; padding: 18px;
                min-height: calc(100vh - 12px);
            }}
            main div[data-testid="stHorizontalBlock"]:has(.st-key-navigation_panel) {{ gap: 0; }}
            main div[data-testid="stHorizontalBlock"]:has(.st-key-navigation_panel) > div:nth-child(1) {{
                display: none !important;
            }}
            main div[data-testid="stHorizontalBlock"]:has(.st-key-navigation_panel) > div:nth-child(2) {{
                width: 100% !important; max-width: 100% !important; flex: 1 1 100% !important;
            }}
            .st-key-mobile_nav_container {{ display: block; }}
            .topbar-breadcrumb {{ display: none; }}
        }}
        @media (max-width: 900px) {{
            .kpi-card {{ min-height: 110px; padding: 14px; }}
            .kpi-value {{ font-size: 30px; }}
            .segment-card {{ min-height: 300px; }}
        }}
        @media (max-width: 640px) {{
            .block-container {{ border-radius: 10px; padding: 16px; }}
            .page-header {{ align-items: flex-start; flex-direction: column; }}
            .ready-pill {{ margin-top: .25rem; }}
            .kpi-card {{ min-height: 110px; }}
            [data-testid="stForm"]:has(input[placeholder="Search pages"]) {{
                display: none !important;
            }}
            .segment-card {{ min-height: 0; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
