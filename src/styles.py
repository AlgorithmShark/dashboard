"""Sistem desain visual Navya Satya — Warm Stone Forestry Instrument (tanpa AI slop)."""

from __future__ import annotations

from typing import Dict, Optional

import streamlit as st

from src.config import ALERT_CLASSES, WAITING_STATUS

# Ikon SVG garis tipis seragam (16x16, stroke 1.5, mewarisi warna teks)
ICONS: Dict[str, str] = {
    "activity": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "database": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3"/></svg>',
    "message": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "cpu": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "radio": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9"/><path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"/><circle cx="12" cy="12" r="2"/><path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"/><path d="M19.1 4.9C23 8.8 23 15.1 19.1 19"/></svg>',
    "shield": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
}

BRAND_MARK_SVG = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect x="1.5" y="1.5" width="21" height="21" rx="6" fill="#1F5A43"/>'
    '<path d="M7 16.5L12 6.5L17 16.5" stroke="#F6F5F1" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M9.5 16.5L12 11.5L14.5 16.5" stroke="#C3E1D0" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>'
)


def render_html(html: str) -> None:
    """Merender blok HTML di Streamlit dengan aman tanpa risiko indentasi dianggap blok kode Markdown."""
    compact = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_global_styles() -> None:
    """Menyuntikkan CSS sistem desain Warm Stone Forestry Instrument."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
            --bg-canvas: #F6F5F1;
            --bg-sidebar: #ECEAE3;
            --bg-surface: #FFFFFF;
            --bg-subtle: #F1EFE9;
            --ink-primary: #18181B;
            --ink-secondary: #52525B;
            --ink-muted: #71717A;
            --border-hairline: rgba(24, 24, 27, 0.09);
            --border-strong: rgba(24, 24, 27, 0.16);
            --accent: #1F5A43;
            --accent-hover: #184735;
            --accent-soft: #EAF4EE;
            --radius-sm: 6px;
            --radius-md: 8px;
            --radius-lg: 12px;
            --ease-ui: cubic-bezier(0.22, 1, 0.36, 1);
            --font-sans: 'Geist', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
        }

        ::selection {
            background: rgba(31, 90, 67, 0.16);
            color: var(--ink-primary);
        }

        html, body, [class*="css"], .stApp {
            font-family: var(--font-sans);
            color: var(--ink-primary);
            background-color: var(--bg-canvas);
            -webkit-font-smoothing: antialiased;
        }

        /* Sembunyikan dekorasi & tombol Deploy bawaan Streamlit, pertahankan kontrol sidebar */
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
        [data-testid="stDecoration"] {
            display: none;
        }

        /* Kontainer utama proporsional & adaptif */
        .block-container {
            padding-top: 1.15rem;
            padding-bottom: 2rem;
            padding-left: 1.75rem;
            padding-right: 1.75rem;
            max-width: 1440px;
        }
        @media (max-width: 900px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
        }

        /* Sidebar ramping tapi lega untuk form MQTT */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border-hairline);
            width: 264px !important;
            min-width: 264px !important;
        }
        section[data-testid="stSidebar"] > div {
            padding-top: 1rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
        section[data-testid="stSidebar"] div[data-baseweb="input"] input {
            font-family: var(--font-mono) !important;
            font-size: 0.78rem !important;
            background-color: var(--bg-surface) !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: var(--radius-md);
        }

        /* Tipografi terukur, tanpa bobot berlebihan */
        h1, h2, h3, h4 {
            font-family: var(--font-sans) !important;
            color: var(--ink-primary) !important;
            letter-spacing: -0.015em;
        }
        h1 {
            font-size: 1.75rem !important;
            font-weight: 500 !important;
            line-height: 1.2 !important;
            margin-bottom: 0.25rem !important;
        }
        h2 {
            font-size: 1.125rem !important;
            font-weight: 500 !important;
            line-height: 1.3 !important;
            margin-top: 1.25rem !important;
            margin-bottom: 0.5rem !important;
        }
        h3 {
            font-size: 0.95rem !important;
            font-weight: 500 !important;
            line-height: 1.35 !important;
        }

        /* Tombol konsisten, radius 8px, tanpa glow */
        .stButton > button {
            font-family: var(--font-sans);
            font-weight: 500;
            font-size: 0.875rem;
            border-radius: var(--radius-md);
            border: 1px solid var(--border-strong);
            background-color: var(--bg-surface);
            color: var(--ink-primary);
            padding: 0.45rem 0.9rem;
            min-height: 36px;
            box-shadow: 0 1px 2px rgba(24, 24, 27, 0.04);
            transition: background-color 150ms var(--ease-ui), border-color 150ms var(--ease-ui), color 150ms var(--ease-ui), transform 120ms var(--ease-ui);
        }
        .stButton > button:hover {
            background-color: var(--bg-subtle);
            border-color: rgba(24, 24, 27, 0.24);
            color: var(--ink-primary);
        }
        .stButton > button:active {
            transform: scale(0.985);
        }
        .stButton > button:focus-visible {
            outline: 2px solid var(--accent);
            outline-offset: 2px;
        }
        .stButton > button[kind="primary"] {
            background-color: var(--accent);
            border-color: var(--accent);
            color: #FFFFFF;
            box-shadow: 0 1px 2px rgba(24, 24, 27, 0.08);
        }
        .stButton > button[kind="primary"]:hover {
            background-color: var(--accent-hover);
            border-color: var(--accent-hover);
            color: #FFFFFF;
        }

        /* Input & Selectbox bersih */
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div,
        .stTextArea textarea {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: var(--radius-md) !important;
            color: var(--ink-primary) !important;
            font-size: 0.875rem !important;
        }
        div[data-baseweb="input"] > div:focus-within,
        div[data-baseweb="select"] > div:focus-within,
        .stTextArea textarea:focus {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 2px rgba(31, 90, 67, 0.14) !important;
        }

        /* Navigasi sidebar berbasis tombol full-width */
        section[data-testid="stSidebar"] .st-key-ns_nav {
            gap: 4px !important;
        }
        section[data-testid="stSidebar"] .st-key-ns_nav .stButton > button {
            justify-content: flex-start !important;
            text-align: left !important;
            background: transparent;
            border: 1px solid transparent;
            box-shadow: none;
            color: var(--ink-secondary);
            font-weight: 400;
            padding: 0 12px;
            min-height: 36px;
        }
        section[data-testid="stSidebar"] .st-key-ns_nav .stButton > button:hover {
            background: rgba(24, 24, 27, 0.05);
            color: var(--ink-primary);
            border-color: transparent;
        }
        section[data-testid="stSidebar"] .st-key-ns_nav .stButton > button[kind="primary"] {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            color: var(--accent);
            font-weight: 500;
            box-shadow: 0 1px 2px rgba(24, 24, 27, 0.05);
        }

        /* Tabs rapi */
        button[data-baseweb="tab"] {
            font-family: var(--font-sans) !important;
            font-size: 0.875rem !important;
            font-weight: 500 !important;
            color: var(--ink-secondary) !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: var(--accent) !important;
        }

        /* Kontainer border native Streamlit jadi kartu instrumen bersih */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: var(--radius-lg) !important;
            box-shadow: 0 1px 2px rgba(24, 24, 27, 0.04) !important;
            padding: 4px 6px !important;
        }

        /* Tabel & dataframe angka tabular */
        [data-testid="stDataFrame"], .stTable {
            font-variant-numeric: tabular-nums;
            border-radius: var(--radius-lg);
        }

        /* Scrollbar halus */
        ::-webkit-scrollbar {
            width: 7px;
            height: 7px;
        }
        ::-webkit-scrollbar-track {
            background: transparent;
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(24, 24, 27, 0.18);
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(24, 24, 27, 0.30);
        }

        /* ---------------- Komponen Khusus Navya Satya ---------------- */
        .ns-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 4px 2px 14px 2px;
            border-bottom: 1px solid var(--border-hairline);
            margin-bottom: 16px;
        }
        .ns-brand-title {
            font-size: 1rem;
            font-weight: 600;
            color: var(--ink-primary);
            line-height: 1.15;
        }
        .ns-brand-sub {
            font-size: 0.75rem;
            color: var(--ink-muted);
            line-height: 1.2;
            margin-top: 2px;
        }

        .ns-page-header {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 16px;
            padding-bottom: 16px;
            margin-bottom: 20px;
            border-bottom: 1px solid var(--border-hairline);
        }
        .ns-page-title {
            font-size: 1.65rem !important;
            font-weight: 500 !important;
            color: var(--ink-primary) !important;
            line-height: 1.15 !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        .ns-page-desc {
            font-size: 0.875rem;
            color: var(--ink-secondary);
            margin: 6px 0 0 0 !important;
            line-height: 1.4;
        }
        .ns-header-meta {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 8px;
            flex-wrap: nowrap;
            flex-shrink: 0;
        }
        @media (max-width: 1180px) {
            .ns-page-header {
                flex-direction: column;
                align-items: flex-start;
            }
            .ns-header-meta {
                flex-wrap: wrap;
                justify-content: flex-start;
            }
        }

        .ns-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: var(--radius-sm);
            font-size: 0.75rem;
            font-weight: 500;
            border: 1px solid var(--border-hairline);
            background: var(--bg-surface);
            color: var(--ink-secondary);
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }
        .ns-pill-mono {
            font-family: var(--font-mono);
            font-size: 0.72rem;
        }
        .ns-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }

        /* Kartu metrik sensor adaptif di segala ukuran layar */
        .ns-stat-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
            gap: 14px;
            margin-bottom: 18px;
        }
        .ns-stat-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: var(--radius-lg);
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(24, 24, 27, 0.04);
        }
        .ns-stat-label {
            font-size: 0.8125rem;
            color: var(--ink-secondary);
            font-weight: 400;
            margin-bottom: 10px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .ns-stat-pin {
            font-family: var(--font-mono);
            font-size: 0.72rem;
            color: var(--ink-muted);
        }
        .ns-stat-value-row {
            display: flex;
            align-items: baseline;
            gap: 6px;
        }
        .ns-stat-value {
            font-family: var(--font-mono);
            font-size: 1.9rem;
            font-weight: 500;
            line-height: 1.05;
            color: var(--ink-primary);
            font-variant-numeric: tabular-nums;
        }
        .ns-stat-unit {
            font-size: 0.85rem;
            color: var(--ink-muted);
            font-weight: 400;
        }
        .ns-stat-delta {
            font-size: 0.78rem;
            color: var(--ink-muted);
            margin-top: 8px;
            font-variant-numeric: tabular-nums;
        }

        /* Panel standar */
        .ns-panel {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: var(--radius-lg);
            padding: 20px;
            box-shadow: 0 1px 2px rgba(24, 24, 27, 0.04);
            margin-bottom: 16px;
        }
        .ns-panel-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 14px;
        }
        .ns-panel-title {
            font-size: 0.95rem;
            font-weight: 500;
            color: var(--ink-primary);
            margin: 0;
        }
        .ns-panel-meta {
            font-family: var(--font-mono);
            font-size: 0.75rem;
            color: var(--ink-muted);
            font-variant-numeric: tabular-nums;
        }

        /* Banner status prediksi ML */
        .ns-status-box {
            border-radius: var(--radius-md);
            padding: 14px 16px;
            border: 1px solid var(--border-hairline);
            margin-bottom: 16px;
        }
        .ns-status-top {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 4px 10px;
        }
        .ns-status-name {
            font-size: 1.05rem;
            font-weight: 600;
            line-height: 1.25;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }
        .ns-status-conf {
            font-family: var(--font-mono);
            font-size: 0.82rem;
            font-weight: 500;
            font-variant-numeric: tabular-nums;
        }
        .ns-status-desc {
            font-size: 0.8125rem;
            color: var(--ink-secondary);
            margin-top: 6px;
            line-height: 1.45;
        }

        /* Bar probabilitas 4 kelas */
        .ns-prob-list {
            display: flex;
            flex-direction: column;
            gap: 8px;
            margin-bottom: 18px;
        }
        .ns-prob-row {
            display: grid;
            grid-template-columns: 74px 1fr 46px;
            align-items: center;
            gap: 10px;
            font-size: 0.78rem;
        }
        .ns-prob-label {
            color: var(--ink-secondary);
        }
        .ns-prob-track {
            height: 6px;
            background: var(--bg-subtle);
            border-radius: 3px;
            overflow: hidden;
        }
        .ns-prob-fill {
            height: 100%;
            border-radius: 3px;
            transition: width 220ms var(--ease-ui);
        }
        .ns-prob-val {
            font-family: var(--font-mono);
            font-size: 0.74rem;
            color: var(--ink-muted);
            text-align: right;
            font-variant-numeric: tabular-nums;
        }

        /* Signature Element: Cermin OLED 128x64 Kuning-Biru + LED + Buzzer */
        .ns-hw-bezel {
            background: #17191E;
            border: 1px solid #2A2E37;
            border-radius: 10px;
            padding: 12px 14px;
            color: #E4E4E7;
        }
        .ns-oled-screen {
            background: #0D1014;
            border: 1px solid #2C333F;
            border-radius: 6px;
            overflow: hidden;
            font-family: var(--font-mono);
            margin-bottom: 12px;
        }
        .ns-oled-yellow {
            background: #101317;
            color: #F2C94C;
            font-size: 0.74rem;
            font-weight: 500;
            padding: 6px 10px;
            display: flex;
            justify-content: space-between;
            border-bottom: 1px dashed rgba(242, 201, 76, 0.22);
            letter-spacing: 0.02em;
        }
        .ns-oled-blue {
            color: #6CC7F8;
            font-size: 0.75rem;
            line-height: 1.55;
            padding: 8px 10px;
            font-variant-numeric: tabular-nums;
        }
        .ns-act-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px 10px;
            font-size: 0.75rem;
            color: #E4E4E7;
        }
        .ns-leds {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .ns-led-item {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            font-family: var(--font-mono);
            font-size: 0.72rem;
            color: #D4D4D8;
        }
        .ns-led-lamp {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: #3A3F4B;
            border: 1px solid #636B7D;
            display: inline-block;
        }

        /* Tabel referensi semantik dengan pembungkusan teks penuh (tanpa pemotongan) */
        .ns-table-wrap {
            width: 100%;
            overflow-x: auto;
        }
        .ns-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.8125rem;
            line-height: 1.45;
            font-variant-numeric: tabular-nums;
        }
        .ns-table th {
            text-align: left;
            font-weight: 500;
            color: var(--ink-secondary);
            background: var(--bg-canvas);
            padding: 8px 12px;
            border-bottom: 1px solid var(--border-strong);
            white-space: nowrap;
        }
        .ns-table td {
            padding: 9px 12px;
            color: var(--ink-primary);
            border-bottom: 1px solid var(--border-hairline);
            vertical-align: top;
        }
        .ns-table tr:last-child td {
            border-bottom: none;
        }
        .ns-table td.ns-mono {
            font-family: var(--font-mono);
            font-size: 0.76rem;
            white-space: nowrap;
            color: var(--ink-secondary);
        }
        .ns-table td.ns-num {
            font-family: var(--font-mono);
            font-size: 0.78rem;
            text-align: right;
            white-space: nowrap;
        }
        .ns-led-green-on {
            background: #22C55E;
            border-color: #86EFAC;
        }
        .ns-led-yellow-on {
            background: #EAB308;
            border-color: #FEF08A;
        }
        .ns-led-red-on {
            background: #EF4444;
            border-color: #FCA5A5;
        }
        @keyframes ns-led-blink {
            0%, 49% { opacity: 1; }
            50%, 100% { opacity: 0.25; }
        }
        .ns-led-blink {
            animation: ns-led-blink 0.55s steps(1, end) infinite;
        }

        .ns-empty-state {
            background: var(--bg-surface);
            border: 1px dashed var(--border-strong);
            border-radius: var(--radius-lg);
            padding: 28px 24px;
            text-align: left;
        }
        .ns-empty-title {
            font-size: 0.95rem;
            font-weight: 500;
            color: var(--ink-primary);
            margin-bottom: 6px;
        }
        .ns-empty-body {
            font-size: 0.84rem;
            color: var(--ink-secondary);
            line-height: 1.5;
            max-width: 62ch;
        }

        .ns-disclaimer {
            background: var(--bg-subtle);
            border: 1px solid var(--border-hairline);
            border-radius: var(--radius-md);
            padding: 10px 14px;
            font-size: 0.78rem;
            color: var(--ink-secondary);
            line-height: 1.45;
        }

        /* Sidebar status box */
        .ns-side-box {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: var(--radius-md);
            padding: 10px 12px;
            font-size: 0.78rem;
            color: var(--ink-secondary);
            margin-top: 8px;
            margin-bottom: 10px;
        }
        .ns-side-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            padding: 3px 0;
        }
        .ns-side-val {
            font-family: var(--font-mono);
            font-size: 0.73rem;
            color: var(--ink-primary);
            font-variant-numeric: tabular-nums;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, pills_html: str = "") -> None:
    render_html(
        f"""
        <div class="ns-page-header">
            <div>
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
    """Merender cermin OLED 128x64 kuning-biru + 3 LED + Buzzer sesuai spesifikasi Navya Satya."""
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
                <span style="font-family:var(--font-mono);font-size:0.7rem;">{buzzer_label}</span>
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
        "font": {"family": "Geist, -apple-system, sans-serif", "color": "#52525B", "size": 12},
        "margin": {"l": 46, "r": 46, "t": 18, "b": 38},
        "hovermode": "x unified",
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 12, "color": "#52525B"},
        },
    }
