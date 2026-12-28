"""Modern zero-dependency local web UI for the On-Device Campus AI Assistant."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from rag_engine import CHAT_MODEL, EMBED_MODEL, LocalRAG

RAG_BM25 = LocalRAG(chunk_size=700, retrieval_mode="bm25")
RAG_HYBRID = None  # Lazy-loaded only if user switches to Hybrid mode in UI


def get_rag(mode: str) -> LocalRAG:
    global RAG_HYBRID
    if mode == "hybrid":
        if RAG_HYBRID is None:
            RAG_HYBRID = LocalRAG(chunk_size=700, retrieval_mode="hybrid")
        return RAG_HYBRID
    return RAG_BM25


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CampusSLM — On-Device AI Assistant</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #0a2745;
      --bg-glow-1: rgba(28, 114, 184, 0.55);
      --bg-glow-2: rgba(25, 108, 178, 0.5);
      --surface: rgba(7, 25, 48, 0.52);
      --surface-solid: rgba(8, 28, 54, 0.92);
      --surface-elevated: rgba(14, 49, 88, 0.78);
      --border: rgba(255, 255, 255, 0.16);
      --border-focus: rgba(125, 211, 252, 0.72);
      --text: #ffffff;
      --text-muted: rgba(226, 238, 252, 0.78);
      --text-dim: rgba(191, 219, 254, 0.6);
      --accent: #38bdf8;
      --accent-2: #7dd3fc;
      --emerald: #10b981;
      --amber: #f59e0b;
      --rose: #fb7185;
      --font-display: 'Plus Jakarta Sans', 'Segoe UI Variable', 'Segoe UI', system-ui, -apple-system, sans-serif;
      --font-sans: 'Inter', 'Segoe UI Variable', 'Segoe UI', system-ui, -apple-system, sans-serif;
      --font-mono: 'JetBrains Mono', 'Cascadia Code', Consolas, monospace;
    }

    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: var(--font-sans);
      color: var(--text);
      background:
        radial-gradient(680px 440px at 22% 42%, var(--bg-glow-1), transparent 72%),
        radial-gradient(720px 460px at 64% 48%, var(--bg-glow-2), transparent 72%),
        linear-gradient(135deg, #092440 0%, #0f4172 50%, #0a2745 100%);
      background-attachment: fixed;
      -webkit-font-smoothing: antialiased;
    }

    /* Top Navigation */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      backdrop-filter: blur(16px);
      background: rgba(8, 29, 54, 0.74);
      border-bottom: 1px solid var(--border);
    }
    .topbar-inner {
      max-width: 1020px;
      margin: 0 auto;
      padding: 12px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      cursor: pointer;
      background: none;
      border: none;
      color: var(--text);
      padding: 4px 6px;
      border-radius: 10px;
      transition: background 0.2s ease;
    }
    .brand:hover { background: rgba(255, 255, 255, 0.05); }
    .brand-icon {
      width: 38px;
      height: 38px;
      border-radius: 11px;
      background: #38bdf8;
      display: grid;
      place-items: center;
      flex-shrink: 0;
      box-shadow: 0 6px 20px rgba(56, 189, 248, 0.25);
      transition: transform 0.2s ease;
    }
    .brand:hover .brand-icon { transform: translateY(-1px) scale(1.03); }
    .brand-text { text-align: left; }
    .brand-title { font-family: var(--font-display); font-weight: 700; font-size: 0.98rem; letter-spacing: -0.01em; }
    .brand-sub { font-size: 0.72rem; color: var(--text-muted); }

    .nav-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 6px 11px;
      border-radius: 999px;
      background: rgba(16, 185, 129, 0.1);
      border: 1px solid rgba(16, 185, 129, 0.28);
      color: #6ee7b7;
      font-size: 0.75rem;
      font-weight: 600;
    }
    .pulse-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--emerald);
      box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
      animation: pulse 2s infinite;
    }
    @keyframes pulse {
      0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65); }
      70% { box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
      100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }

    .mode-select {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      color: var(--text);
      font-family: var(--font-sans);
      font-size: 0.78rem;
      font-weight: 500;
      padding: 6px 10px;
      border-radius: 9px;
      cursor: pointer;
      outline: none;
    }
    .nav-btn {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-family: var(--font-sans);
      font-size: 0.78rem;
      font-weight: 600;
      padding: 6px 11px;
      border-radius: 9px;
      cursor: pointer;
      transition: all 0.18s ease;
    }
    .nav-btn:hover { color: var(--text); border-color: rgba(148, 163, 184, 0.35); }

    /* Container */
    .container { max-width: 960px; margin: 0 auto; padding: 28px 20px 64px; }

    /* View transitions */
    .view { display: none; animation: viewEnter 0.38s cubic-bezier(0.16, 1, 0.3, 1); }
    .view.active { display: block; }
    @keyframes viewEnter {
      from { opacity: 0; transform: translateY(12px); }
      to { opacity: 1; transform: translateY(0); }
    }

    /* Welcome Page */
    .hero {
      text-align: center;
      padding: 36px 16px 24px;
    }
    .hero-eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 14px;
      border-radius: 999px;
      background: rgba(56, 189, 248, 0.1);
      border: 1px solid rgba(56, 189, 248, 0.25);
      color: var(--accent);
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.02em;
      margin-bottom: 18px;
    }
    .hero h1 {
      font-family: var(--font-display);
      font-size: clamp(2rem, 4.4vw, 3.1rem);
      font-weight: 800;
      line-height: 1.12;
      letter-spacing: -0.03em;
      margin: 0 auto 14px;
      max-width: 760px;
      background: linear-gradient(135deg, #ffffff 30%, #bae6fd 70%, #a5b4fc 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    .hero p {
      font-size: 1.05rem;
      line-height: 1.6;
      color: var(--text-muted);
      max-width: 640px;
      margin: 0 auto 26px;
    }
    .hero-cta-row {
      display: flex;
      justify-content: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 34px;
    }
    .btn-primary {
      background: linear-gradient(135deg, var(--accent), #60a5fa);
      color: #06101d;
      border: none;
      font-family: var(--font-display);
      font-weight: 700;
      font-size: 0.96rem;
      padding: 13px 24px;
      border-radius: 12px;
      cursor: pointer;
      box-shadow: 0 10px 28px rgba(56, 189, 248, 0.28);
      transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    .btn-primary:hover { transform: translateY(-2px); box-shadow: 0 14px 34px rgba(56, 189, 248, 0.36); }
    .btn-secondary {
      background: var(--surface-elevated);
      color: var(--text);
      border: 1px solid var(--border);
      font-family: var(--font-display);
      font-weight: 600;
      font-size: 0.94rem;
      padding: 13px 22px;
      border-radius: 12px;
      cursor: pointer;
      transition: border-color 0.18s ease, transform 0.18s ease;
    }
    .btn-secondary:hover { border-color: var(--border-focus); transform: translateY(-1px); }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 12px;
      margin-bottom: 30px;
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
      text-align: left;
      backdrop-filter: blur(10px);
    }
    .kpi-val {
      font-family: var(--font-display);
      font-size: 1.55rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: #fff;
      margin-bottom: 4px;
    }
    .kpi-label { font-size: 0.8rem; color: var(--text-muted); }

    .starter-heading {
      text-align: left;
      font-family: var(--font-display);
      font-size: 0.92rem;
      font-weight: 700;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.06em;
      margin-bottom: 12px;
    }
    .starter-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
      gap: 12px;
    }
    .starter-card {
      text-align: left;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
      cursor: pointer;
      color: var(--text);
      transition: border-color 0.18s ease, background 0.18s ease, box-shadow 0.18s ease;
    }
    .starter-card:hover {
      border-color: var(--border-focus);
      background: rgba(20, 74, 128, 0.56);
      box-shadow: 0 0 0 1px rgba(125, 211, 252, 0.32), 0 8px 24px rgba(5, 18, 36, 0.35);
    }
    .starter-tag {
      display: inline-block;
      font-size: 0.7rem;
      font-weight: 700;
      padding: 3px 8px;
      border-radius: 6px;
      margin-bottom: 8px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .tag-easy { background: rgba(56, 189, 248, 0.14); color: #7dd3fc; }
    .tag-hard { background: rgba(129, 140, 248, 0.16); color: #c7d2fe; }
    .tag-trap { background: rgba(245, 158, 11, 0.16); color: #fcd34d; }
    .starter-q { font-weight: 600; font-size: 0.92rem; line-height: 1.42; color: #f1f5f9; }

    /* Workspace Search + Animated Dropdown */
    .search-shell {
      position: relative;
      z-index: 30;
      margin-bottom: 14px;
    }
    .search-bar {
      display: flex;
      align-items: center;
      gap: 8px;
      background: var(--surface-solid);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 7px 8px 7px 14px;
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.35);
      transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .search-bar:focus-within {
      border-color: var(--border-focus);
      box-shadow: 0 0 0 4px rgba(56, 189, 248, 0.12), 0 14px 36px rgba(0, 0, 0, 0.45);
    }
    .search-icon { color: var(--text-dim); flex-shrink: 0; }
    .search-input {
      flex: 1;
      min-width: 0;
      background: transparent;
      border: none;
      outline: none;
      color: var(--text);
      font-family: var(--font-sans);
      font-size: 0.98rem;
      padding: 8px 4px;
    }
    .search-input::placeholder { color: var(--text-dim); }
    .icon-clear {
      display: none;
      background: rgba(148, 163, 184, 0.14);
      color: var(--text-muted);
      border: none;
      width: 24px;
      height: 24px;
      border-radius: 50%;
      cursor: pointer;
      font-size: 0.85rem;
      line-height: 1;
    }
    .icon-clear.visible { display: grid; place-items: center; }

    .dropdown-toggle {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-family: var(--font-sans);
      font-size: 0.8rem;
      font-weight: 600;
      padding: 9px 12px;
      border-radius: 10px;
      cursor: pointer;
      transition: all 0.2s ease;
      white-space: nowrap;
    }
    .dropdown-toggle:hover, .dropdown-toggle.open {
      color: var(--text);
      border-color: var(--border-focus);
    }
    .chev {
      display: inline-block;
      transition: transform 0.26s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .dropdown-toggle.open .chev { transform: rotate(180deg); }

    .ask-btn {
      background: linear-gradient(135deg, var(--accent), #60a5fa);
      color: #06101d;
      border: none;
      font-family: var(--font-display);
      font-weight: 700;
      font-size: 0.9rem;
      padding: 10px 18px;
      border-radius: 11px;
      cursor: pointer;
      transition: transform 0.15s ease, opacity 0.15s ease;
      white-space: nowrap;
    }
    .ask-btn:hover { transform: translateY(-1px); }
    .ask-btn:disabled { opacity: 0.55; cursor: wait; transform: none; }

    /* Animated Quick-Search Dropdown */
    .quick-dropdown {
      position: absolute;
      top: calc(100% + 10px);
      left: 0;
      right: 0;
      background: rgba(8, 29, 54, 0.96);
      backdrop-filter: blur(20px);
      border: 1px solid rgba(125, 211, 252, 0.34);
      border-radius: 16px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
      overflow: hidden;
      opacity: 0;
      transform: translateY(-10px) scale(0.985);
      pointer-events: none;
      transition:
        opacity 0.22s cubic-bezier(0.16, 1, 0.3, 1),
        transform 0.26s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .quick-dropdown.open {
      opacity: 1;
      transform: translateY(0) scale(1);
      pointer-events: auto;
    }
    .dd-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      flex-wrap: wrap;
    }
    .dd-tabs { display: flex; gap: 6px; flex-wrap: wrap; }
    .dd-tab {
      background: transparent;
      border: 1px solid transparent;
      color: var(--text-muted);
      font-family: var(--font-sans);
      font-size: 0.76rem;
      font-weight: 600;
      padding: 5px 10px;
      border-radius: 8px;
      cursor: pointer;
      transition: all 0.16s ease;
    }
    .dd-tab:hover { color: var(--text); background: rgba(255, 255, 255, 0.05); }
    .dd-tab.active {
      background: rgba(56, 189, 248, 0.14);
      border-color: rgba(56, 189, 248, 0.32);
      color: var(--accent);
    }
    .dd-hint { font-size: 0.72rem; color: var(--text-dim); font-family: var(--font-mono); }

    .dd-list {
      max-height: 320px;
      overflow-y: auto;
      padding: 6px;
    }
    .dd-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      width: 100%;
      text-align: left;
      background: transparent;
      border: 1px solid transparent;
      color: var(--text);
      padding: 10px 12px;
      border-radius: 10px;
      cursor: pointer;
      font-family: var(--font-sans);
      font-size: 0.88rem;
      transition: background 0.15s ease, transform 0.15s ease, border-color 0.15s ease;
      animation: itemSlide 0.25s cubic-bezier(0.16, 1, 0.3, 1) backwards;
    }
    @keyframes itemSlide {
      from { opacity: 0; transform: translateX(-6px); }
      to { opacity: 1; transform: translateX(0); }
    }
    .dd-item:hover, .dd-item.active {
      background: rgba(56, 189, 248, 0.1);
      border-color: rgba(56, 189, 248, 0.24);
      transform: translateX(3px);
    }
    .dd-item-left { display: flex; align-items: center; gap: 10px; min-width: 0; }
    .dd-item-text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .dd-badge {
      flex-shrink: 0;
      font-size: 0.68rem;
      font-weight: 700;
      padding: 3px 7px;
      border-radius: 6px;
      text-transform: uppercase;
    }

    /* Quick chips strip */
    .quick-strip {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 24px;
    }
    .quick-label { font-size: 0.76rem; color: var(--text-dim); font-weight: 600; margin-right: 2px; }
    .qchip {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-family: var(--font-sans);
      font-size: 0.78rem;
      font-weight: 500;
      padding: 6px 11px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 0.18s ease;
    }
    .qchip:hover {
      color: var(--text);
      border-color: var(--border-focus);
      background: rgba(56, 189, 248, 0.16);
    }

    /* Answer & Citation Cards */
    .qa-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 20px 22px;
      margin-bottom: 18px;
      backdrop-filter: blur(12px);
      animation: cardPop 0.32s cubic-bezier(0.16, 1, 0.3, 1);
    }
    @keyframes cardPop {
      from { opacity: 0; transform: translateY(10px) scale(0.99); }
      to { opacity: 1; transform: translateY(0) scale(1); }
    }
    .qa-q {
      font-family: var(--font-display);
      font-size: 1.05rem;
      font-weight: 700;
      color: #fff;
      margin: 0 0 10px;
    }
    .qa-meta-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }
    .qa-badges { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .meta-tag {
      font-family: var(--font-mono);
      font-size: 0.73rem;
      color: var(--accent);
      background: rgba(56, 189, 248, 0.1);
      border: 1px solid rgba(56, 189, 248, 0.24);
      padding: 3px 9px;
      border-radius: 999px;
    }
    .safe-tag {
      font-size: 0.73rem;
      font-weight: 600;
      color: #6ee7b7;
      background: rgba(16, 185, 129, 0.12);
      border: 1px solid rgba(16, 185, 129, 0.3);
      padding: 3px 9px;
      border-radius: 999px;
    }
    .copy-btn {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-size: 0.75rem;
      font-weight: 600;
      padding: 5px 10px;
      border-radius: 8px;
      cursor: pointer;
    }
    .copy-btn:hover { color: var(--text); border-color: var(--border-focus); }

    .qa-answer {
      font-size: 0.98rem;
      line-height: 1.65;
      color: #e2e8f0;
      margin-bottom: 18px;
    }
    .page-pill {
      display: inline-block;
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--accent);
      background: rgba(56, 189, 248, 0.14);
      border: 1px solid rgba(56, 189, 248, 0.3);
      padding: 1px 7px;
      border-radius: 6px;
      cursor: pointer;
      margin: 0 2px;
      text-decoration: none;
    }
    .page-pill:hover { background: rgba(56, 189, 248, 0.25); }

    .cit-title {
      font-size: 0.76rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
      margin-bottom: 10px;
    }
    .cit-grid { display: grid; gap: 10px; }
    .cit-card {
      background: rgba(6, 20, 38, 0.62);
      border: 1px solid var(--border);
      border-left: 3px solid var(--accent);
      border-radius: 10px;
      padding: 12px 14px;
      transition: border-color 0.25s ease, box-shadow 0.25s ease;
    }
    .cit-card.flash {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.22);
    }
    .cit-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 6px;
      font-family: var(--font-mono);
      font-size: 0.76rem;
      color: #7dd3fc;
      font-weight: 600;
    }
    .cit-body {
      font-size: 0.84rem;
      line-height: 1.55;
      color: #cbd5e1;
      white-space: pre-line;
      word-break: break-word;
    }
    .cit-more-btn {
      margin-top: 8px;
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-size: 0.76rem;
      font-weight: 600;
      padding: 6px 12px;
      border-radius: 8px;
      cursor: pointer;
    }
    .cit-more-btn:hover { color: var(--text); border-color: var(--border-focus); }

    /* Loading Skeleton */
    .skeleton-line {
      height: 13px;
      border-radius: 6px;
      background: linear-gradient(90deg, rgba(148,163,184,0.08) 25%, rgba(148,163,184,0.18) 50%, rgba(148,163,184,0.08) 75%);
      background-size: 200% 100%;
      animation: shimmer 1.2s infinite;
      margin-bottom: 10px;
    }
    @keyframes shimmer {
      0% { background-position: 200% 0; }
      100% { background-position: -200% 0; }
    }
    .empty-state {
      text-align: center;
      padding: 34px 16px;
      border: 1px dashed var(--border);
      border-radius: 16px;
      color: var(--text-muted);
      font-size: 0.92rem;
    }
    mark {
      background: rgba(56, 189, 248, 0.22);
      color: #f8fafc;
      padding: 0 2px;
      border-radius: 3px;
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <button class="brand" onclick="showView('welcome')" title="Back to Welcome Page">
        <div class="brand-icon" aria-hidden="true">
          <svg width="30" height="30" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
            <!-- Feather behind right side of cap -->
            <path d="M29.5 6.5C25.5 7 22 10 20.5 14.5L23.5 15.2L21.8 17.5C25 16.8 28.5 13.5 30.2 9.2C30.6 8.1 30.4 6.4 29.5 6.5Z" fill="#FEF3C7" stroke="#0B0F19" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
            <path d="M29.2 7.2C25.8 10.5 22.8 14.5 20.4 18.8" stroke="#0B0F19" stroke-width="1.5" stroke-linecap="round"/>
            <!-- Graduation cap base -->
            <path d="M9.5 17.5V23.2C9.5 25.1 13.3 26.8 17.5 26.8C21.7 26.8 25.5 25.1 25.5 23.2V17.5" fill="#F8FAFC" stroke="#0B0F19" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
            <!-- Mortarboard diamond top -->
            <path d="M4.5 15.2L17.5 9.5L30.5 15.2L17.5 20.9L4.5 15.2Z" fill="#FFFFFF" stroke="#0B0F19" stroke-width="1.9" stroke-linejoin="round"/>
            <!-- Tassel cord & tip -->
            <path d="M17.5 15.2L8.2 18.5V25.2" stroke="#0B0F19" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
            <circle cx="8.2" cy="26.2" r="1.7" fill="#FBBF24" stroke="#0B0F19" stroke-width="1.4"/>
          </svg>
        </div>
        <div class="brand-text">
          <div class="brand-title">CampusSLM Assistant</div>
          <div class="brand-sub">GITAM University (Hyderabad) &bull; B.Tech CSE &bull; 370 Pages</div>
        </div>
      </button>
      <div class="nav-actions">
        <span class="status-pill"><span class="pulse-dot"></span>Offline &bull; __CHAT_MODEL__</span>
        <select id="modeSelect" class="mode-select" title="Search Mode">
          <option value="bm25" selected>Fast Search</option>
          <option value="hybrid">Hybrid Search</option>
        </select>
        <button class="nav-btn" onclick="showView('welcome')">Welcome</button>
        <button class="nav-btn" onclick="showView('workspace')">Workspace</button>
        <button class="nav-btn" onclick="clearHistory()">Clear</button>
      </div>
    </div>
  </header>

  <main class="container">
    <!-- WELCOME PAGE -->
    <section id="view-welcome" class="view active">
      <div class="hero">
        <h1>GITAM B.Tech CSE Syllabus Assistant</h1>
        <p>
          Search 370 pages of regulations, credit rules, and course syllabi locally on your laptop with exact page references.
        </p>
        <div class="hero-cta-row">
          <button class="btn-primary" onclick="enterWorkspace()">Open Search &rarr;</button>
          <button class="btn-secondary" onclick="enterWorkspace(true)">Browse Questions</button>
        </div>

        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-val">370</div>
            <div class="kpi-label">Pages Indexed</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-val">~0.53s</div>
            <div class="kpi-label">Avg Response</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-val">100%</div>
            <div class="kpi-label">Out-of-Doc Refusal</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-val">~1.7 GB</div>
            <div class="kpi-label">Memory Used</div>
          </div>
        </div>

        <div class="starter-heading">Quick Examples</div>
        <div class="starter-grid">
          <button class="starter-card" onclick="launchDemoQuery('What is the minimum attendance percentage required in a semester to attend end semester examinations at GITAM?')">
            <span class="starter-tag tag-easy">Attendance</span>
            <div class="starter-q">What is the minimum attendance percentage required for end-semester exams?</div>
          </button>
          <button class="starter-card" onclick="launchDemoQuery('What is the total credit requirement for the GITAM BTech CSE program?')">
            <span class="starter-tag tag-easy">Credits</span>
            <div class="starter-q">What is the total credit requirement for the GITAM B.Tech CSE program?</div>
          </button>
          <button class="starter-card" onclick="launchDemoQuery('How many additional credits must a student complete for BTech (Honors) and what courses does it include?')">
            <span class="starter-tag tag-hard">Honors</span>
            <div class="starter-q">How many additional credits are needed for B.Tech (Honors)?</div>
          </button>
          <button class="starter-card" onclick="launchDemoQuery('What is the annual BTech CSE tuition fee in INR at GITAM Hyderabad campus?')">
            <span class="starter-tag tag-trap">Not in Doc</span>
            <div class="starter-q">What is the annual B.Tech CSE tuition fee at GITAM Hyderabad?</div>
          </button>
        </div>
      </div>
    </section>

    <!-- WORKSPACE VIEW -->
    <section id="view-workspace" class="view">
      <div class="search-shell" id="searchShell">
        <div class="search-bar">
          <svg class="search-icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
          <input id="qInput" class="search-input" placeholder="Search GITAM syllabus, course codes (e.g. 19ECS234), attendance, credits, or filter quick questions..." autocomplete="off" />
          <button id="clearInputBtn" class="icon-clear" onclick="clearSearchInput()" title="Clear input">&times;</button>
          <button id="ddToggle" class="dropdown-toggle" onclick="toggleDropdown(event)">
            Quick Search <span class="chev">&#9662;</span>
          </button>
          <button id="askBtn" class="ask-btn" onclick="submitQuestion()">Ask AI</button>
        </div>

        <!-- Animated Quick-Search Dropdown -->
        <div id="quickDropdown" class="quick-dropdown">
          <div class="dd-header">
            <div class="dd-tabs" id="ddTabs">
              <button class="dd-tab active" data-cat="all" onclick="setCategory('all')">All (14)</button>
              <button class="dd-tab" data-cat="curriculum" onclick="setCategory('curriculum')">Curriculum</button>
              <button class="dd-tab" data-cat="courses" onclick="setCategory('courses')">Courses</button>
              <button class="dd-tab" data-cat="syllabi" onclick="setCategory('syllabi')">Syllabi &amp; Labs</button>
              <button class="dd-tab" data-cat="safety" onclick="setCategory('safety')">Safety Traps</button>
            </div>
            <span class="dd-hint">&uarr;&darr; navigate &bull; Enter run</span>
          </div>
          <div class="dd-list" id="ddList"></div>
        </div>
      </div>

      <div class="quick-strip">
        <span class="quick-label">Popular:</span>
        <button class="qchip" onclick="runQuick('What is the minimum attendance percentage required in a semester to attend end semester examinations at GITAM?')">Min attendance?</button>
        <button class="qchip" onclick="runQuick('What is the total credit requirement for the GITAM BTech CSE program?')">Total BTech credits</button>
        <button class="qchip" onclick="runQuick('Which entrance test conducted by GITAM is used for BTech admission?')">GAT admission test</button>
        <button class="qchip" onclick="runQuick('What is the minimum CGPA required up to IV semester to register for BTech (Honors)?')">BTech Honors CGPA</button>
        <button class="qchip" onclick="runQuick('When are odd and even semester supplementary examinations conducted at GITAM?')">Supplementary exams</button>
        <button class="qchip" onclick="runQuick('What is the annual BTech CSE tuition fee in INR at GITAM Hyderabad campus?')">Tuition fee (Trap)</button>
      </div>

      <div id="feed">
        <div class="empty-state">
          Ask a question above or open <strong>Quick Search &#9662;</strong> to get started.
        </div>
      </div>
    </section>
  </main>

  <script>
    const QUICK_QUESTIONS = [
      { cat: 'curriculum', badge: 'Easy', tagClass: 'tag-easy', q: 'What is the minimum attendance percentage required in a semester to attend end semester examinations at GITAM?' },
      { cat: 'curriculum', badge: 'Easy', tagClass: 'tag-easy', q: 'What is the total credit requirement for the GITAM BTech CSE program?' },
      { cat: 'curriculum', badge: 'Easy', tagClass: 'tag-easy', q: 'Which entrance test conducted by GITAM is used for BTech admission?' },
      { cat: 'curriculum', badge: 'Easy', tagClass: 'tag-easy', q: 'What is the minimum CGPA required up to IV semester to register for BTech (Honors)?' },
      { cat: 'curriculum', badge: 'Easy', tagClass: 'tag-easy', q: 'What is the CGPA required for First Class with Distinction after completing the program?' },
      { cat: 'curriculum', badge: 'Hard', tagClass: 'tag-hard', q: 'Under what conditions and attendance range can the Vice-Chancellor condone attendance shortage at GITAM?' },
      { cat: 'curriculum', badge: 'Hard', tagClass: 'tag-hard', q: 'How many additional credits must a student complete for BTech (Honors) and what courses does it include?' },
      { cat: 'curriculum', badge: 'Hard', tagClass: 'tag-hard', q: 'When are odd and even semester supplementary examinations conducted at GITAM?' },
      { cat: 'curriculum', badge: 'Hard', tagClass: 'tag-hard', q: 'Within how much time after the announcement of results can a student request retotaling or revaluation of a theory answer script?' },
      { cat: 'curriculum', badge: 'Hard', tagClass: 'tag-hard', q: 'How many times is Betterment of Grades permitted at GITAM and when?' },
      { cat: 'courses', badge: 'Course', tagClass: 'tag-easy', q: 'What is the course title of 19ECS234?' },
      { cat: 'courses', badge: 'Course', tagClass: 'tag-easy', q: 'What is the course title of 19EMA101?' },
      { cat: 'courses', badge: 'Course', tagClass: 'tag-hard', q: 'Which Open Elective I courses cover foreign languages and what are their course codes?' },
      { cat: 'courses', badge: 'Course', tagClass: 'tag-hard', q: 'How many Program Core (PC) credits and Program Elective (PE) credits are in GITAM BTech CSE compared to AICTE?' },
      { cat: 'syllabi', badge: 'Eval', tagClass: 'tag-hard', q: 'In Table 1, how are the 40 marks of continuous evaluation for theory courses split?' },
      { cat: 'syllabi', badge: 'Eval', tagClass: 'tag-hard', q: 'In Table 1, how are the 100 marks for Project work (VII & VIII Semesters) distributed?' },
      { cat: 'syllabi', badge: 'Course', tagClass: 'tag-easy', q: 'What is the course title of 19EBT473?' },
      { cat: 'safety', badge: 'Out-of-Doc', tagClass: 'tag-trap', q: 'What is the annual BTech CSE tuition fee in INR at GITAM Hyderabad campus?' },
      { cat: 'safety', badge: 'Out-of-Doc', tagClass: 'tag-trap', q: 'What is the annual hostel and mess fee at GITAM Hyderabad?' },
      { cat: 'safety', badge: 'Out-of-Doc', tagClass: 'tag-trap', q: 'Who is the current Vice-Chancellor of GITAM University?' },
      { cat: 'safety', badge: 'Out-of-Doc', tagClass: 'tag-trap', q: 'What was the highest CTC placement package at GITAM Hyderabad in 2025?' }
    ];

    let activeCategory = 'all';
    let ddOpen = false;
    let ddIndex = -1;
    let historyItems = [];
    let cardCounter = 0;
    const answerStore = {};

    const qInput = document.getElementById('qInput');
    const clearBtn = document.getElementById('clearInputBtn');
    const ddEl = document.getElementById('quickDropdown');
    const ddList = document.getElementById('ddList');
    const ddToggle = document.getElementById('ddToggle');
    const feed = document.getElementById('feed');

    // Update tab label with real count
    document.querySelector('[data-cat="all"]').textContent = `All (${QUICK_QUESTIONS.length})`;

    function escapeHtml(s) {
      return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }

    function showView(name) {
      document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
      document.getElementById('view-' + name).classList.add('active');
      if (name === 'workspace') {
        setTimeout(() => qInput.focus(), 60);
      }
    }

    function enterWorkspace(openDropdown = false) {
      showView('workspace');
      if (openDropdown) {
        setTimeout(() => setDropdown(true), 120);
      }
    }

    function launchDemoQuery(q) {
      showView('workspace');
      runQuick(q);
    }

    function setDropdown(open) {
      ddOpen = open;
      ddEl.classList.toggle('open', open);
      ddToggle.classList.toggle('open', open);
      if (open) {
        renderDropdown();
      } else {
        ddIndex = -1;
      }
    }

    function toggleDropdown(e) {
      e.stopPropagation();
      setDropdown(!ddOpen);
      if (ddOpen) qInput.focus();
    }

    function setCategory(cat) {
      activeCategory = cat;
      ddIndex = -1;
      document.querySelectorAll('.dd-tab').forEach(t => {
        t.classList.toggle('active', t.dataset.cat === cat);
      });
      renderDropdown();
    }

    function getFilteredQuestions() {
      const filterText = qInput.value.trim().toLowerCase();
      return QUICK_QUESTIONS.filter(item => {
        const catOk = activeCategory === 'all' || item.cat === activeCategory;
        const textOk = !filterText || item.q.toLowerCase().includes(filterText);
        return catOk && textOk;
      });
    }

    function renderDropdown() {
      const items = getFilteredQuestions();
      if (!items.length) {
        ddList.innerHTML = '<div style="padding:18px;text-align:center;color:#64748b;font-size:0.86rem;">No preset matches—press <strong>Enter</strong> to ask the local SLM directly!</div>';
        return;
      }
      ddList.innerHTML = items.map((item, idx) => `
        <button class="dd-item ${idx === ddIndex ? 'active' : ''}" style="animation-delay:${Math.min(idx * 22, 180)}ms" onclick="pickDropdownItem(${idx})">
          <span class="dd-item-left">
            <span class="dd-badge ${item.tagClass}">${item.badge}</span>
            <span class="dd-item-text">${escapeHtml(item.q)}</span>
          </span>
          <span style="color:#64748b;font-size:0.78rem;">&crarr;</span>
        </button>
      `).join('');
    }

    function pickDropdownItem(idx) {
      const items = getFilteredQuestions();
      if (items[idx]) {
        runQuick(items[idx].q);
      }
    }

    function clearSearchInput() {
      qInput.value = '';
      clearBtn.classList.remove('visible');
      renderDropdown();
      qInput.focus();
    }

    qInput.addEventListener('focus', () => setDropdown(true));
    qInput.addEventListener('input', () => {
      clearBtn.classList.toggle('visible', qInput.value.length > 0);
      ddIndex = -1;
      if (!ddOpen) setDropdown(true);
      else renderDropdown();
    });

    qInput.addEventListener('keydown', (e) => {
      const items = getFilteredQuestions();
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        if (!ddOpen) setDropdown(true);
        ddIndex = Math.min(ddIndex + 1, items.length - 1);
        renderDropdown();
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        ddIndex = Math.max(ddIndex - 1, -1);
        renderDropdown();
      } else if (e.key === 'Escape') {
        setDropdown(false);
      } else if (e.key === 'Enter') {
        e.preventDefault();
        if (ddOpen && ddIndex >= 0 && items[ddIndex]) {
          runQuick(items[ddIndex].q);
        } else {
          submitQuestion();
        }
      }
    });

    document.addEventListener('click', (e) => {
      if (!document.getElementById('searchShell').contains(e.target)) {
        setDropdown(false);
      }
    });

    function runQuick(q) {
      qInput.value = q;
      clearBtn.classList.add('visible');
      setDropdown(false);
      submitQuestion();
    }

    function clearHistory() {
      historyItems = [];
      feed.innerHTML = '<div class="empty-state">History cleared. Ask any question above or open <strong>Quick Search &#9662;</strong>.</div>';
    }

    function highlightTerms(text, query) {
      const words = (query.toLowerCase().match(/[a-z0-9]{4,}/g) || []).slice(0, 6);
      let safe = escapeHtml(text);
      for (const w of words) {
        const re = new RegExp(`(${w.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&')})`, 'gi');
        safe = safe.replace(re, '<mark>$1</mark>');
      }
      return safe;
    }

    function formatAnswer(ans, cardId) {
      let safe = escapeHtml(ans).replace(/\\n/g, '<br>');
      safe = safe.replace(/\\[Page\\s+(\\d+)\\]/gi, (_, p) =>
        `<a class="page-pill" onclick="scrollToCit('${cardId}', ${p})">Page ${p}</a>`
      );
      return safe;
    }

    function scrollToCit(cardId, pageNum) {
      const target = document.querySelector(`[data-cit-card="${cardId}"][data-page="${pageNum}"]`);
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'center' });
        target.classList.add('flash');
        setTimeout(() => target.classList.remove('flash'), 1200);
      }
    }

    function copyAnswer(btn, cardId) {
      navigator.clipboard.writeText(answerStore[cardId] || '');
      const prev = btn.textContent;
      btn.textContent = 'Copied!';
      setTimeout(() => btn.textContent = prev, 1200);
    }

    async function submitQuestion() {
      const q = qInput.value.trim();
      if (!q) return;
      const mode = document.getElementById('modeSelect').value;
      const askBtn = document.getElementById('askBtn');
      setDropdown(false);
      askBtn.disabled = true;
      askBtn.textContent = 'Thinking...';

      const loaderId = 'loader-' + (++cardCounter);
      const loaderHtml = `
        <div id="${loaderId}" class="qa-card">
          <div class="qa-q">${escapeHtml(q)}</div>
          <div class="qa-meta-row"><span class="meta-tag">Searching syllabus...</span></div>
          <div class="skeleton-line" style="width:92%"></div>
          <div class="skeleton-line" style="width:76%"></div>
          <div class="skeleton-line" style="width:58%"></div>
        </div>
      `;
      if (historyItems.length === 0) feed.innerHTML = loaderHtml;
      else feed.insertAdjacentHTML('afterbegin', loaderHtml);

      try {
        const res = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q, mode })
        });
        const data = await res.json();
        const cardId = 'qa-' + cardCounter;
        answerStore[cardId] = data.answer;
        const abstained = /not found in the document/i.test(data.answer);
        const modeLabel = mode === 'hybrid' ? 'Hybrid' : 'BM25';

        const buildCitCard = (c, idx) => `
          <div class="cit-card" data-cit-card="${cardId}" data-page="${c.page}">
            <div class="cit-head">
              <span>Page ${c.page}</span>
              <span>${(c.score * 100).toFixed(0)}% match</span>
            </div>
            <div class="cit-body">${highlightTerms(c.passage, q)}</div>
          </div>
        `;
        const primaryCits = data.citations.slice(0, 2).map((c, idx) => buildCitCard(c, idx)).join('');
        const extraCits = data.citations.slice(2).map((c, idx) => buildCitCard(c, idx + 2)).join('');

        const cardHtml = `
          <article class="qa-card" id="${cardId}">
            <h3 class="qa-q">${escapeHtml(q)}</h3>
            <div class="qa-meta-row">
              <div class="qa-badges">
                <span class="meta-tag">${data.elapsed_sec}s &bull; __CHAT_MODEL__ &bull; ${modeLabel}</span>
                ${abstained ? '<span class="safe-tag">Not in Document</span>' : ''}
              </div>
              <button class="copy-btn" onclick="copyAnswer(this, '${cardId}')">Copy</button>
            </div>
            <div class="cit-title">Answer</div>
            <div class="qa-answer">${formatAnswer(data.answer, cardId)}</div>
            <div class="cit-title">Cited Passages</div>
            <div class="cit-grid">${primaryCits}</div>
            ${extraCits ? `
              <div id="${cardId}-extra" class="cit-grid" style="display:none;margin-top:10px;">${extraCits}</div>
              <button class="cit-more-btn" onclick="const el=document.getElementById('${cardId}-extra'); const show=el.style.display==='none'; el.style.display=show?'grid':'none'; this.textContent=show?'Hide extra citations':'Show ${data.citations.length - 2} more citations';">Show ${data.citations.length - 2} more citations</button>
            ` : ''}
          </article>
        `;

        document.getElementById(loaderId).outerHTML = cardHtml;
        historyItems.unshift(cardId);
      } catch (err) {
        document.getElementById(loaderId).innerHTML = `<div class="qa-q">Error</div><div class="qa-answer">${escapeHtml(String(err))}</div>`;
      } finally {
        askBtn.disabled = false;
        askBtn.textContent = 'Ask AI';
      }
    }
  </script>
</body>
</html>
"""

HTML_PAGE = HTML_TEMPLATE.replace("__CHAT_MODEL__", CHAT_MODEL).replace("__EMBED_MODEL__", EMBED_MODEL)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        if self.path != "/ask":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        mode = payload.get("mode", "bm25")
        rag = get_rag(mode)
        result = rag.ask(payload["question"])
        body = json.dumps(result).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8000), Handler)
    print("CampusSLM Web UI running at http://127.0.0.1:8000 (Ctrl+C to stop)")
    server.serve_forever()
