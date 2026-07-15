"""
styles.py
---------
Custom CSS injected into the Streamlit app to move it away from the default
Streamlit look toward a premium, dark-mode-friendly SaaS aesthetic.
"""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --gc-bg: #0b0e14;
    --gc-surface: #12161f;
    --gc-surface-2: #171c28;
    --gc-border: #232a3a;
    --gc-text: #e6e9f0;
    --gc-text-dim: #8992a8;
    --gc-accent-1: #6366f1;
    --gc-accent-2: #22d3ee;
    --gc-gradient: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #22d3ee 100%);
    --gc-success: #34d399;
    --gc-warning: #fbbf24;
    --gc-error: #f87171;
    --gc-radius: 16px;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 15% 0%, rgba(99, 102, 241, 0.10), transparent 40%),
        radial-gradient(circle at 85% 15%, rgba(34, 211, 238, 0.08), transparent 45%),
        var(--gc-bg);
}

#MainMenu, footer, header {visibility: hidden;}

/* ---------- Hero / Landing ---------- */
.gc-hero {
    padding: 28px 32px;
    border-radius: var(--gc-radius);
    background: linear-gradient(120deg, rgba(99,102,241,0.16), rgba(34,211,238,0.10));
    border: 1px solid var(--gc-border);
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.gc-hero::before {
    content: "";
    position: absolute;
    top: -40%; right: -10%;
    width: 260px; height: 260px;
    background: var(--gc-gradient);
    filter: blur(90px);
    opacity: 0.25;
    border-radius: 50%;
}
.gc-hero h1 {
    font-size: 28px;
    font-weight: 800;
    margin: 0 0 6px 0;
    background: var(--gc-gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.gc-hero p {
    color: var(--gc-text-dim);
    font-size: 14.5px;
    margin: 0;
    max-width: 640px;
    line-height: 1.5;
}
.gc-badge-row {
    display: flex;
    gap: 8px;
    margin-top: 14px;
    flex-wrap: wrap;
}
.gc-badge {
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 999px;
    background: var(--gc-surface-2);
    border: 1px solid var(--gc-border);
    color: var(--gc-text-dim);
    letter-spacing: 0.2px;
}

/* ---------- Cards ---------- */
.gc-card {
    background: var(--gc-surface);
    border: 1px solid var(--gc-border);
    border-radius: var(--gc-radius);
    padding: 18px 20px;
    margin-bottom: 14px;
}
.gc-card h4 {
    margin: 0 0 10px 0;
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--gc-text-dim);
}

/* ---------- Status rows ---------- */
.gc-status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 7px 0;
    font-size: 13.5px;
    border-bottom: 1px solid var(--gc-border);
}
.gc-status-row:last-child { border-bottom: none; }
.gc-status-label { color: var(--gc-text-dim); }
.gc-status-value { display: flex; align-items: center; gap: 6px; font-weight: 600; }
.gc-dot {
    width: 8px; height: 8px; border-radius: 50%;
    display: inline-block;
    box-shadow: 0 0 8px currentColor;
}
.gc-dot.ok { background: var(--gc-success); color: var(--gc-success); }
.gc-dot.warn { background: var(--gc-warning); color: var(--gc-warning); }
.gc-dot.err { background: var(--gc-error); color: var(--gc-error); }

/* ---------- Chat bubbles ---------- */
.gc-bubble-user {
    background: var(--gc-gradient);
    color: white;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    max-width: 78%;
    margin: 6px 0 6px auto;
    font-size: 14.5px;
    line-height: 1.55;
    box-shadow: 0 4px 18px rgba(99,102,241,0.25);
}
.gc-bubble-assistant {
    background: var(--gc-surface-2);
    border: 1px solid var(--gc-border);
    color: var(--gc-text);
    padding: 12px 16px;
    border-radius: 18px 18px 18px 4px;
    max-width: 82%;
    margin: 6px auto 6px 0;
    font-size: 14.5px;
    line-height: 1.6;
}
.gc-bubble-row { display: flex; width: 100%; }
.gc-bubble-row.user { justify-content: flex-end; }
.gc-bubble-row.assistant { justify-content: flex-start; }

.gc-citation-chip {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    background: rgba(34, 211, 238, 0.12);
    color: var(--gc-accent-2);
    border: 1px solid rgba(34, 211, 238, 0.3);
    border-radius: 6px;
    padding: 2px 7px;
    margin: 6px 4px 0 0;
}

/* ---------- Typing indicator ---------- */
.gc-typing {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 12px 16px;
    background: var(--gc-surface-2);
    border: 1px solid var(--gc-border);
    border-radius: 18px 18px 18px 4px;
}
.gc-typing span {
    width: 6px; height: 6px;
    background: var(--gc-accent-2);
    border-radius: 50%;
    animation: gc-bounce 1.2s infinite ease-in-out;
}
.gc-typing span:nth-child(2) { animation-delay: 0.15s; }
.gc-typing span:nth-child(3) { animation-delay: 0.3s; }
@keyframes gc-bounce {
    0%, 60%, 100% { transform: translateY(0); opacity: 0.5; }
    30% { transform: translateY(-5px); opacity: 1; }
}

/* ---------- Metric tiles ---------- */
.gc-metric-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
}
.gc-metric {
    background: var(--gc-surface-2);
    border: 1px solid var(--gc-border);
    border-radius: 12px;
    padding: 12px;
    text-align: center;
}
.gc-metric .val {
    font-size: 19px;
    font-weight: 800;
    background: var(--gc-gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.gc-metric .lbl {
    font-size: 10.5px;
    color: var(--gc-text-dim);
    text-transform: uppercase;
    letter-spacing: 0.4px;
    margin-top: 2px;
}

/* ---------- Buttons ---------- */
.stButton > button {
    border-radius: 10px !important;
    border: 1px solid var(--gc-border) !important;
    background: var(--gc-surface-2) !important;
    color: var(--gc-text) !important;
    font-weight: 600 !important;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    border-color: var(--gc-accent-1) !important;
    box-shadow: 0 0 0 1px var(--gc-accent-1);
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: var(--gc-surface);
    border-right: 1px solid var(--gc-border);
}

/* ---------- Alerts ---------- */
.gc-alert {
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 13.5px;
    margin-bottom: 12px;
    border: 1px solid;
}
.gc-alert.error {
    background: rgba(248, 113, 113, 0.08);
    border-color: rgba(248, 113, 113, 0.35);
    color: #fca5a5;
}
.gc-alert.warning {
    background: rgba(251, 191, 36, 0.08);
    border-color: rgba(251, 191, 36, 0.35);
    color: #fcd34d;
}
.gc-alert.info {
    background: rgba(99, 102, 241, 0.08);
    border-color: rgba(99, 102, 241, 0.35);
    color: #a5b4fc;
}

hr.gc-divider {
    border: none;
    border-top: 1px solid var(--gc-border);
    margin: 16px 0;
}
</style>
"""
