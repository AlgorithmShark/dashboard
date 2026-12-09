"""Sistem desain visual Navya Satya — Modern Blue High-Contrast UI."""

from __future__ import annotations

from typing import Dict, Optional

import streamlit as st

from src.config import ALERT_CLASSES, WAITING_STATUS

ICONS: Dict[str, str] = {
    "activity": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "database": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3"/></svg>',
    "message": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "cpu": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "radio": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9"/><path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"/><circle cx="12" cy="12" r="2"/><path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"/><path d="M19.1 4.9C23 8.8 23 15.1 19.1 19"/></svg>',
    "shield": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "phone": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6 19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72 12.84 12.84 0 0 0 .7 2.81 2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45 12.84 12.84 0 0 0 2.81.7A2 2 0 0 1 22 16.92z"/></svg>',
    "alert": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
}

BRAND_MARK_SVG = (
    '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="blueGrad" x1="0" y1="0" x2="24" y2="24" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#3B82F6"/><stop offset="100%" stop-color="#1D4ED8"/>'
    '</linearGradient></defs>'
    '<rect x="1" y="1" width="22" height="22" rx="7" fill="url(#blueGrad)"/>'
    '<path d="M7.5 16.5L12 7L16.5 16.5" stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="12" cy="14" r="1.4" fill="#DBEAFE"/>'
    '</svg>'
)


def render_html(html: str) -> None:
    """Merender blok HTML di Streamlit dengan aman."""
    compact = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_global_styles() -> None:
    """Menyuntikkan CSS UI Web Modern Serba Biru dengan Kontras Tombol & Panel yang Tegas."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

        :root {
            --bg-canvas: #EEF3FA;
            --bg-sidebar: #FFFFFF;
            --bg-surface: #FFFFFF;
            --bg-subtle: #EFF6FF;
            --ink-primary: #0F172A;
            --ink-secondary: #334155;
            --ink-muted: #475569;
            --blue-light: #60A5FA;
            --blue-main: #2563EB;
            --blue-deep: #1E40AF;
            --blue-tint: #EFF6FF;
            --blue-tint-strong: #DBEAFE;
            --radius-md: 11px;
            --radius-lg: 16px;
            --shadow-soft: 0 3px 14px rgba(30, 64, 175, 0.06), 0 1px 3px rgba(15, 23, 42, 0.04);
            --shadow-hover: 0 6px 18px rgba(37, 99, 235, 0.14);
            --ease-ui: cubic-bezier(0.22, 1, 0.36, 1);
            --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
        }

        html, body, [class*="css"], .stApp {
            font-family: var(--font-sans);
            color: var(--ink-primary);
            background-color: var(--bg-canvas);
            font-size: 15px;
            -webkit-font-smoothing: antialiased;
        }

        header[data-testid="stHeader"] {
            background: transparent;
            border-bottom: none;
        }
        [data-testid="stAppDeployButton"],
        .stAppDeployButton,
        [data-testid="stMainMenu"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
        }
        [data-testid="stDecoration"] { display: none; }

        .block-container {
            padding-top: 1rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1460px;
        }
        @media (max-width: 900px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
        }

        /* Sidebar Putih Bersih */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1.5px solid #CBD5E1;
            width: 272px !important;
            min-width: 272px !important;
        }
        section[data-testid="stSidebar"] > div {
            padding-top: 1rem;
            padding-left: 0.95rem;
            padding-right: 0.95rem;
        }
        section[data-testid="stSidebar"] div[data-baseweb="input"] input {
            font-family: var(--font-mono) !important;
            font-size: 0.82rem !important;
            color: var(--ink-primary) !important;
            background-color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] {
            background-color: #EFF6FF;
            border: 1.5px solid #BFDBFE;
            border-radius: 12px;
        }

        h1, h2, h3, h4 {
            font-family: var(--font-sans) !important;
            color: var(--ink-primary) !important;
            letter-spacing: -0.02em;
        }
        .stCaption, [data-testid="stCaptionContainer"] p {
            color: var(--ink-secondary) !important;
            font-size: 0.87rem !important;
        }

        /* TOMBOL SEKUNDER KONTRAS TINGGI (Tidak Menyatu dengan Kartu Putih) */
        .stButton > button, .stDownloadButton > button {
            font-family: var(--font-sans);
            font-weight: 600;
            font-size: 0.9rem;
            border-radius: var(--radius-md);
            border: 1.5px solid #60A5FA;
            background-color: #EFF6FF;
            color: #1E3A8A;
            padding: 0.5rem 1.05rem;
            min-height: 43px;
            box-shadow: 0 2px 5px rgba(37, 99, 235, 0.08);
            transition: all 150ms var(--ease-ui);
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background-color: #DBEAFE;
            border-color: #2563EB;
            color: #1E3A8A;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.16);
            transform: translateY(-1px);
        }
        .stButton > button:active, .stDownloadButton > button:active {
            transform: translateY(0px);
        }
        .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
            outline: 3px solid #2563EB;
            outline-offset: 2px;
        }

        /* TOMBOL UTAMA BIRU SOLID */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
            border: 1.5px solid #1E40AF;
            color: #FFFFFF;
            box-shadow: 0 4px 12px rgba(29, 78, 216, 0.28);
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%);
            border-color: #1E3A8A;
            color: #FFFFFF;
            box-shadow: 0 6px 16px rgba(29, 78, 216, 0.36);
        }

        /* Input, Select, Uploader & Code Block Tegas */
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div,
        .stTextArea textarea,
        [data-testid="stChatInput"] > div {
            background-color: #FFFFFF !important;
            border: 1.5px solid #93C5FD !important;
            border-radius: 11px !important;
            color: var(--ink-primary) !important;
            font-size: 0.9rem !important;
            min-height: 42px;
        }
        div[data-baseweb="input"] > div:focus-within,
        div[data-baseweb="select"] > div:focus-within,
        .stTextArea textarea:focus,
        [data-testid="stChatInput"] > div:focus-within {
            border-color: #2563EB !important;
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.18) !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #EFF6FF !important;
            border: 1.5px dashed #3B82F6 !important;
            border-radius: 14px !important;
        }
        [data-testid="stCode"], pre {
            background-color: #EFF6FF !important;
            border: 1.5px solid #BFDBFE !important;
            border-radius: 12px !important;
        }

        /* Navigasi Sidebar Kontras Jelas */
        section[data-testid="stSidebar"] .st-key-ns_nav {
            gap: 6px !important;
        }
        section[data-testid="stSidebar"] .st-key-ns_nav .stButton > button {
            justify-content: flex-start !important;
            text-align: left !important;
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            box-shadow: none;
            color: #0F172A;
            font-weight: 600;
            font-size: 0.93rem;
            padding: 0 14px;
            min-height: 43px;
            border-radius: 10px;
        }
        section[data-testid="stSidebar"] .st-key-ns_nav .stButton > button:hover {
            background: #DBEAFE;
            border-color: #60A5FA;
            color: #1E3A8A;
            transform: none;
        }
        section[data-testid="stSidebar"] .st-key-ns_nav .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
            border: 1.5px solid #1E40AF;
            color: #FFFFFF;
            font-weight: 700;
            box-shadow: 0 3px 10px rgba(37, 99, 235, 0.24);
        }

        /* Tabs */
        button[data-baseweb="tab"] {
            font-family: var(--font-sans) !important;
            font-size: 0.94rem !important;
            font-weight: 600 !important;
            color: var(--ink-secondary) !important;
            padding: 10px 16px !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #1D4ED8 !important;
            border-bottom-color: #2563EB !important;
        }

        /* Kartu Putih Terdefinisi Rapi dengan Ruang Bawah Lega */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1.5px solid #CBD5E1 !important;
            border-radius: var(--radius-lg) !important;
            box-shadow: var(--shadow-soft) !important;
            padding: 18px 20px 22px 20px !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] > div {
            padding-bottom: 6px !important;
        }

        /* Gelembung Chat */
        [data-testid="stChatMessage"] {
            background-color: #EFF6FF !important;
            border: 1px solid #BFDBFE !important;
            border-radius: 14px !important;
            padding: 14px 16px !important;
            margin-bottom: 10px !important;
        }
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li {
            font-size: 0.95rem !important;
            line-height: 1.62 !important;
            color: var(--ink-primary) !important;
        }

        [data-testid="stDataFrame"], .stTable {
            font-variant-numeric: tabular-nums;
            border-radius: 12px;
            font-size: 0.89rem !important;
        }

        ::-webkit-scrollbar { width: 7px; height: 7px; }
        ::-webkit-scrollbar-track { background: #E2E8F0; }
        ::-webkit-scrollbar-thumb { background: #94A3B8; border-radius: 4px; }
        ::-webkit-scrollbar-thumb:hover { background: #64748B; }

        /* ---------------- Komponen Kontras Tinggi ---------------- */
        .ns-brand {
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 8px 10px 14px 10px;
            margin-bottom: 12px;
            background: #EFF6FF;
            border: 1.5px solid #BFDBFE;
            border-radius: 12px;
        }
        .ns-brand-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: var(--ink-primary);
            line-height: 1.15;
        }
        .ns-brand-sub {
            font-size: 0.76rem;
            font-weight: 700;
            color: #1D4ED8;
            line-height: 1.25;
            margin-top: 2px;
        }

        .ns-page-header {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 16px;
            padding: 4px 2px 14px 2px;
            margin-bottom: 16px;
            border-bottom: 2px solid #DBEAFE;
        }
        .ns-breadcrumb {
            font-size: 0.8rem;
            font-weight: 700;
            color: #1D4ED8;
            margin-bottom: 4px;
        }
        .ns-page-title {
            font-size: 1.75rem !important;
            font-weight: 700 !important;
            color: var(--ink-primary) !important;
            line-height: 1.15 !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        .ns-page-desc {
            font-size: 0.92rem;
            color: var(--ink-secondary);
            font-weight: 500;
            margin: 4px 0 0 0 !important;
            line-height: 1.45;
        }
        .ns-header-meta {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 8px;
            flex-wrap: wrap;
            flex-shrink: 0;
        }
        @media (max-width: 1180px) {
            .ns-page-header { flex-direction: column; align-items: flex-start; }
            .ns-header-meta { justify-content: flex-start; }
        }

        .ns-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 6px 13px;
            border-radius: 999px;
            font-size: 0.81rem;
            font-weight: 600;
            background: #FFFFFF;
            border: 1.5px solid #93C5FD;
            color: #0F172A;
            box-shadow: 0 1px 4px rgba(37, 99, 235, 0.08);
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }
        .ns-pill-mono {
            font-family: var(--font-mono);
            font-size: 0.78rem;
        }
        .ns-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }

        .ns-alert-banner {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 14px;
            padding: 15px 18px;
            border-radius: var(--radius-lg);
            border: 2px solid;
            margin-bottom: 18px;
            box-shadow: var(--shadow-soft);
        }
        .ns-alert-banner-left { display: flex; align-items: center; gap: 12px; }
        .ns-alert-banner-title { font-size: 1.02rem; font-weight: 700; line-height: 1.3; }
        .ns-alert-banner-sub { font-size: 0.88rem; font-weight: 500; color: var(--ink-primary); margin-top: 2px; }
        .ns-alert-banner-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

        /* Kartu KPI */
        .ns-stat-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px;
            margin-bottom: 18px;
        }
        .ns-stat-card {
            background: #FFFFFF;
            border: 1.5px solid #CBD5E1;
            border-top: 4px solid #2563EB;
            border-radius: var(--radius-lg);
            padding: 18px 20px;
            box-shadow: var(--shadow-soft);
            transition: transform 160ms var(--ease-ui), box-shadow 160ms var(--ease-ui);
        }
        .ns-stat-card:hover {
            transform: translateY(-2px);
            box-shadow: var(--shadow-hover);
            border-color: #60A5FA;
        }
        .ns-stat-label {
            font-size: 0.9rem;
            color: var(--ink-secondary);
            font-weight: 700;
            margin-bottom: 12px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
        }
        .ns-stat-pin {
            font-family: var(--font-mono);
            font-size: 0.75rem;
            font-weight: 700;
            color: #1E3A8A;
            background: #DBEAFE;
            border: 1px solid #93C5FD;
            padding: 3px 9px;
            border-radius: 999px;
        }
        .ns-stat-value-row { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }
        .ns-stat-num { display: flex; align-items: baseline; gap: 6px; }
        .ns-stat-value {
            font-family: var(--font-mono);
            font-size: 2.25rem;
            font-weight: 700;
            line-height: 1.05;
            color: var(--ink-primary);
            font-variant-numeric: tabular-nums;
        }
        .ns-stat-unit { font-size: 0.96rem; color: var(--ink-muted); font-weight: 600; }
        .ns-stat-tag {
            font-size: 0.79rem;
            font-weight: 700;
            padding: 4px 11px;
            border-radius: 999px;
            border: 1px solid #93C5FD;
            white-space: nowrap;
        }
        .ns-stat-delta {
            font-size: 0.84rem;
            font-weight: 500;
            color: var(--ink-secondary);
            margin-top: 10px;
            font-variant-numeric: tabular-nums;
        }

        /* Header Panel Internal */
        .ns-panel {
            background: #FFFFFF;
            border: 1.5px solid #CBD5E1;
            border-radius: var(--radius-lg);
            padding: 18px 20px;
            box-shadow: var(--shadow-soft);
            margin-bottom: 16px;
        }
        .ns-panel-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding-bottom: 10px;
            margin-bottom: 14px;
            border-bottom: 1px solid #E2E8F0;
        }
        .ns-panel-title { font-size: 1.04rem; font-weight: 700; color: var(--ink-primary); margin: 0; }
        .ns-panel-meta {
            font-family: var(--font-mono);
            font-size: 0.78rem;
            font-weight: 700;
            color: #1E3A8A;
            background: #DBEAFE;
            border: 1px solid #93C5FD;
            padding: 4px 10px;
            border-radius: 999px;
            font-variant-numeric: tabular-nums;
        }

        /* TOMBOL KONTAK DARURAT KONTRAS TINGGI */
        .ns-emg-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 12px;
            margin-bottom: 16px;
        }
        .ns-emg-btn {
            display: flex;
            flex-direction: column;
            gap: 6px;
            padding: 14px 16px;
            border-radius: 13px;
            background: #EFF6FF;
            border: 1.5px solid #60A5FA;
            color: #0F172A;
            text-decoration: none !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.08);
            transition: all 150ms var(--ease-ui);
            cursor: pointer;
        }
        .ns-emg-btn:hover {
            background: #DBEAFE;
            border-color: #1D4ED8;
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(37, 99, 235, 0.16);
        }
        .ns-emg-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            font-size: 0.92rem;
            font-weight: 700;
            color: #1E3A8A;
        }
        .ns-emg-num {
            font-family: var(--font-mono);
            font-size: 0.94rem;
            font-weight: 700;
            padding: 2px 11px;
            border-radius: 999px;
            background: #1D4ED8;
            color: #FFFFFF;
        }
        .ns-emg-role {
            font-size: 0.82rem;
            font-weight: 500;
            color: #334155;
            line-height: 1.4;
        }

        /* Kotak Status Prediksi AI */
        .ns-status-box {
            border-radius: 13px;
            border: 1.5px solid #93C5FD;
            padding: 15px 16px;
            margin-bottom: 14px;
        }
        .ns-status-top { display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: 4px 10px; }
        .ns-status-name { font-size: 1.12rem; font-weight: 700; line-height: 1.25; display: inline-flex; align-items: center; gap: 8px; }
        .ns-status-conf { font-family: var(--font-mono); font-size: 0.9rem; font-weight: 700; font-variant-numeric: tabular-nums; }
        .ns-status-desc { font-size: 0.88rem; font-weight: 500; color: var(--ink-primary); margin-top: 6px; line-height: 1.5; }

        /* Bar Probabilitas 4 Kelas */
        .ns-prob-list { display: flex; flex-direction: column; gap: 9px; margin-bottom: 16px; }
        .ns-prob-row { display: grid; grid-template-columns: 82px 1fr 54px; align-items: center; gap: 10px; font-size: 0.85rem; font-weight: 600; }
        .ns-prob-label { color: var(--ink-primary); }
        .ns-prob-track { height: 9px; background: #DBEAFE; border-radius: 999px; overflow: hidden; }
        .ns-prob-fill { height: 100%; border-radius: 999px; transition: width 220ms var(--ease-ui); }
        .ns-prob-val { font-family: var(--font-mono); font-size: 0.81rem; font-weight: 700; color: var(--ink-primary); text-align: right; font-variant-numeric: tabular-nums; }

        /* Cermin OLED 128x64 */
        .ns-hw-bezel {
            background: #0F172A;
            border-radius: 14px;
            padding: 14px 16px;
            color: #F8FAFC;
            margin-bottom: 8px;
            box-sizing: border-box;
        }
        .ns-oled-screen { background: #020617; border: 1px solid #1E3A8A; border-radius: 10px; overflow: hidden; font-family: var(--font-mono); margin-bottom: 12px; }
        .ns-oled-yellow {
            background: #0B1224;
            color: #FACC15 !important;
            font-size: 0.83rem;
            font-weight: 700;
            padding: 8px 12px;
            display: flex;
            justify-content: space-between;
            border-bottom: 1px dashed rgba(250, 204, 21, 0.35);
            letter-spacing: 0.03em;
        }
        .ns-oled-yellow span { color: #FACC15 !important; }
        .ns-oled-blue { color: #38BDF8 !important; font-size: 0.83rem; font-weight: 600; line-height: 1.65; padding: 10px 12px; font-variant-numeric: tabular-nums; }
        .ns-oled-blue div { color: #38BDF8 !important; }
        .ns-act-row { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px 12px; font-size: 0.81rem; font-weight: 600; color: #E2E8F0 !important; }
        .ns-leds { display: flex; align-items: center; gap: 14px; }
        .ns-led-item { display: inline-flex; align-items: center; gap: 6px; font-family: var(--font-mono); font-size: 0.79rem; color: #E2E8F0 !important; }
        .ns-led-lamp { width: 11px; height: 11px; border-radius: 50%; background: #334155; border: 1.5px solid #94A3B8; display: inline-block; }
        .ns-led-green-on { background: #22C55E; border-color: #BBF7D0; box-shadow: 0 0 8px rgba(34, 197, 94, 0.8); }
        .ns-led-yellow-on { background: #FACC15; border-color: #FEF08A; box-shadow: 0 0 8px rgba(250, 204, 21, 0.8); }
        .ns-led-red-on { background: #EF4444; border-color: #FECACA; box-shadow: 0 0 9px rgba(239, 68, 68, 0.9); }
        @keyframes ns-led-blink { 0%, 49% { opacity: 1; } 50%, 100% { opacity: 0.25; } }
        .ns-led-blink { animation: ns-led-blink 0.55s steps(1, end) infinite; }

        /* Tabel */
        .ns-table-wrap { width: 100%; overflow-x: auto; }
        .ns-table { width: 100%; border-collapse: collapse; font-size: 0.88rem; line-height: 1.55; font-variant-numeric: tabular-nums; }
        .ns-table th { text-align: left; font-weight: 700; color: #0F172A; background: #EFF6FF; padding: 10px 12px; border-bottom: 1.5px solid #BFDBFE; white-space: nowrap; }
        .ns-table td { padding: 10px 12px; color: var(--ink-primary); border-bottom: 1px solid #E2E8F0; vertical-align: top; }
        .ns-table tr:nth-child(even) td { background: #F8FAFC; }
        .ns-table tr:last-child td { border-bottom: none; }
        .ns-table td.ns-mono { font-family: var(--font-mono); font-size: 0.81rem; font-weight: 600; white-space: nowrap; color: #1D4ED8; }
        .ns-table td.ns-num { font-family: var(--font-mono); font-size: 0.83rem; font-weight: 600; text-align: right; white-space: nowrap; }

        /* Kotak Info / Empty State Jelas Kontras */
        .ns-empty-state {
            background: #EFF6FF;
            border: 1.5px solid #BFDBFE;
            border-radius: 12px;
            padding: 20px 20px;
            margin: 4px 0 8px 0;
            text-align: left;
            box-sizing: border-box;
        }
        .ns-empty-title { font-size: 1rem; font-weight: 700; color: #1E3A8A; margin-bottom: 6px; }
        .ns-empty-body { font-size: 0.9rem; color: #1E293B; line-height: 1.6; max-width: 66ch; }

        .ns-disclaimer {
            background: #DBEAFE;
            border: 1.5px solid #93C5FD;
            border-radius: 12px;
            padding: 12px 14px;
            font-size: 0.84rem;
            font-weight: 600;
            color: #1E3A8A;
            line-height: 1.5;
            margin-top: 8px;
        }

        .ns-side-box {
            background: #EFF6FF;
            border: 1.5px solid #BFDBFE;
            border-radius: 12px;
            padding: 11px 13px;
            font-size: 0.83rem;
            font-weight: 600;
            color: var(--ink-primary);
            margin-top: 10px;
            margin-bottom: 12px;
        }
        .ns-side-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 4px 0; }
        .ns-side-val { font-family: var(--font-mono); font-size: 0.77rem; font-weight: 700; color: #1E3A8A; font-variant-numeric: tabular-nums; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, pills_html: str = "", breadcrumb: str = "Navya Satya") -> None:
    render_html(
        f"""
        <div class="ns-page-header">
            <div>
                <div class="ns-breadcrumb">{breadcrumb} / {title}</div>
                <h1 class="ns-page-title">{title}</h1>
                <p class="ns-page-desc">{subtitle}</p>
            </div>
            <div class="ns-header-meta">{pills_html}</div>
        </div>
        """
    )


def status_pill(label: str, dot_color: Optional[str] = None, mono: bool = False) -> str:
    dot_html = f'<span class="ns-dot" style="background:{dot_color};"></span>' if dot_color else ""
    cls = "ns-pill ns-pill-mono" if mono else "ns-pill"
    return f'<span class="{cls}">{dot_html}{label}</span>'


def render_hardware_mirror_html(
    *,
    temperature_c: Optional[float],
    humidity_pct: Optional[float],
    gas_adc: Optional[float],
    class_id: Optional[int],
    confidence: Optional[float],
    is_waiting: bool,
) -> str:
    """Merender cermin OLED 128x64 kuning-biru + 3 LED + Buzzer."""
    if is_waiting or class_id is None or class_id not in ALERT_CLASSES:
        status_code = WAITING_STATUS["short_code"]
        pred_text = "TIMEOUT >10s"
        buzzer_label = "Buzzer: Mati"
        g_cls = "ns-led-lamp"
        y_cls = "ns-led-lamp"
        r_cls = "ns-led-lamp"
    else:
        spec = ALERT_CLASSES[class_id]
        status_code = spec.short_code
        conf_pct = f"{int(round((confidence or 0.0) * 100))}%"
        pred_text = f"{spec.pred_command}  CONF {conf_pct}"
        buzzer_label = f"Buzzer: {spec.buzzer_state}"
        g_cls = "ns-led-lamp ns-led-green-on" if class_id == 0 else "ns-led-lamp"
        y_cls = "ns-led-lamp ns-led-yellow-on" if class_id == 1 else "ns-led-lamp"
        if class_id == 2:
            r_cls = "ns-led-lamp ns-led-red-on"
        elif class_id == 3:
            r_cls = "ns-led-lamp ns-led-red-on ns-led-blink"
        else:
            r_cls = "ns-led-lamp"

    t_str = f"{temperature_c:.1f}C" if temperature_c is not None else "--.-C"
    h_str = f"{humidity_pct:.0f}%" if humidity_pct is not None else "--%"
    g_str = f"{int(round(gas_adc)):4d}" if gas_adc is not None else "----"

    return "".join(
        line.strip()
        for line in f"""
        <div class="ns-hw-bezel">
            <div class="ns-oled-screen">
                <div class="ns-oled-yellow">
                    <span>NAVYA SATYA</span>
                    <span>{status_code}</span>
                </div>
                <div class="ns-oled-blue">
                    <div>T: {t_str} &nbsp;&nbsp; H: {h_str}</div>
                    <div>GAS ADC: {g_str} / 4095</div>
                    <div>{pred_text}</div>
                </div>
            </div>
            <div class="ns-act-row">
                <div class="ns-leds">
                    <span class="ns-led-item"><span class="{g_cls}"></span>H G23</span>
                    <span class="ns-led-item"><span class="{y_cls}"></span>K G19</span>
                    <span class="ns-led-item"><span class="{r_cls}"></span>M G18</span>
                </div>
                <span style="font-family:var(--font-mono);font-size:0.78rem;color:#E2E8F0;">{buzzer_label}</span>
            </div>
        </div>
        """.splitlines()
        if line.strip()
    )


def plotly_base_layout(height: int = 340) -> Dict:
    return {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Plus Jakarta Sans, sans-serif", "color": "#0F172A", "size": 13},
        "margin": {"l": 52, "r": 52, "t": 22, "b": 42},
        "hovermode": "x unified",
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 13, "color": "#0F172A"},
        },
    }