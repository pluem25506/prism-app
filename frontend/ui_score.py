import math

import streamlit as st

LAYER_INFO = {
    "S1": ("L1", "Quality Screen", 0.20),
    "S2": ("L2", "Value Creation", 0.15),
    "S3": ("L3", "Valuation", 0.20),
    "S4": ("L4", "Risk & Leverage", 0.15),
    "S5": ("L5", "Monte Carlo", 0.10),
    "S6": ("L6", "Time-Series", 0.05),
    "S7": ("L7", "Portfolio Fit", 0.05),
    "S8": ("L8", "Op./Fin. Leverage", 0.05),
    "S9": ("L9", "Contextual Intel", 0.05),
}

_GREEN = "#00C896"
_YELLOW = "#FFA502"
_RED = "#FF4757"
_BORDER = "#1E3A5F"
_BG = "#0A1628"
_TEXT_SECONDARY = "#8899AA"
_GOLD = "#D4A017"
_MUTED = "#3A4A5E"


def _score_color(score: float) -> str:
    # Color logic -- MUST match v2.1 spec (>=70 GREEN, >=45 YELLOW, <45 RED)
    if score >= 70:
        return _GREEN
    if score >= 45:
        return _YELLOW
    return _RED


def render_score_gauge(score: float, signal: str):
    """Render a filled-donut-segment speedometer gauge for PRISM Score 0-100.

    Labels are a classification of the score (STRONG/NEUTRAL/WEAK/MIXED),
    not a buy/sell recommendation -- PRISM is a quantitative research tool,
    not a licensed investment adviser."""
    if signal == "STRONG":
        color = "#00C896"
        label = "STRONG"
    elif signal == "NEUTRAL":
        color = "#D4A017"
        label = "NEUTRAL"
    elif signal == "MIXED":
        # Valuation models disagree, so give it its own neutral color
        # rather than falsely painting it red.
        color = "#8899AA"
        label = "MIXED"
    else:
        color = "#FF4757"
        label = "WEAK"

    CX, CY = 170, 170
    R_OUTER, R_INNER = 130, 95

    def to_rad(deg):
        return deg * math.pi / 180

    def score_to_angle(s):
        # score 0 -> 180deg, score 100 -> 0deg
        return 180 - (s / 100) * 180

    def polar(angle_deg, r):
        a = to_rad(angle_deg)
        return CX + r * math.cos(a), CY - r * math.sin(a)

    def segment_path(start_s, end_s):
        a1 = score_to_angle(start_s)
        a2 = score_to_angle(end_s)
        o1x, o1y = polar(a1, R_OUTER)
        o2x, o2y = polar(a2, R_OUTER)
        i1x, i1y = polar(a1, R_INNER)
        i2x, i2y = polar(a2, R_INNER)
        large = 1 if (end_s - start_s) > 50 else 0
        return (
            f"M {o1x:.2f} {o1y:.2f} "
            f"A {R_OUTER} {R_OUTER} 0 {large} 1 {o2x:.2f} {o2y:.2f} "
            f"L {i2x:.2f} {i2y:.2f} "
            f"A {R_INNER} {R_INNER} 0 {large} 0 {i1x:.2f} {i1y:.2f} Z"
        )

    # Segment paths
    segs = [
        (segment_path(0, 45), "#FF4757"),
        (segment_path(45, 65), "#D4A017"),
        (segment_path(65, 100), "#00C896"),
    ]
    seg_svg = "".join(f'<path d="{d}" fill="{c}" opacity="0.92"/>' for d, c in segs)

    # Divider lines at boundaries
    dividers = ""
    for boundary in [45, 65]:
        a = score_to_angle(boundary)
        x1, y1 = polar(a, R_INNER)
        x2, y2 = polar(a, R_OUTER)
        dividers += (
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" '
            f'x2="{x2:.2f}" y2="{y2:.2f}" '
            'stroke="#0A1628" stroke-width="3"/>'
        )

    # Labels centered in each segment (outside arc)
    label_r = R_OUTER + 20
    label_items = [
        (22, "WEAK", "#FF4757"),
        (55, "NEUTRAL", "#D4A017"),
        (82, "STRONG", "#00C896"),
    ]
    labels_svg = ""
    for s, txt, c in label_items:
        a = score_to_angle(s)
        lx, ly = polar(a, label_r)
        labels_svg += (
            f'<text x="{lx:.1f}" y="{ly + 5:.1f}" text-anchor="middle" '
            f'font-size="13" font-weight="800" fill="{c}" '
            f'font-family="sans-serif">{txt}</text>'
        )

    # Needle (triangle)
    R_MID = (R_OUTER + R_INNER) / 2
    needle_angle = score_to_angle(score)
    tip_x, tip_y = polar(needle_angle, R_MID + 10)
    base1_x, base1_y = polar(needle_angle + 90, 8)
    base2_x, base2_y = polar(needle_angle - 90, 8)
    needle_svg = (
        f'<polygon points="{tip_x:.1f},{tip_y:.1f} '
        f'{base1_x:.1f},{base1_y:.1f} {base2_x:.1f},{base2_y:.1f}" '
        'fill="white" opacity="0.95"/>'
        f'<circle cx="{CX}" cy="{CY}" r="8" fill="white"/>'
    )

    # Built as a single-line string on purpose: a multi-line, Python-indented
    # f-string here gets read by Streamlit's markdown parser as an indented
    # code block, rendering the raw "<svg...>" text instead of the chart.
    gauge_svg = (
        '<svg width="340" height="180" viewBox="0 0 340 200" '
        'xmlns="http://www.w3.org/2000/svg">'
        f"{seg_svg}{dividers}{labels_svg}{needle_svg}"
        "</svg>"
    )

    st.markdown(f"""
    <div style="text-align:center; padding: 1.5rem 0 0.5rem;">
        {gauge_svg}
        <div style="font-size:3.5rem; font-weight:900; color:white;
                    line-height:1; margin-top:0.3rem;">{score:.0f}</div>
        <div style="font-size:0.7rem; letter-spacing:0.2em; color:#556;
                    text-transform:uppercase; margin-top:4px;">PRISM SCORE</div>
        <div style="font-size:1.5rem; font-weight:800; color:{color};
                    margin-top:0.6rem; letter-spacing:0.05em;">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def _top_drivers(sub_scores: dict, n: int = 2) -> tuple[list, list]:
    """The layers pulling the score up and down the most, for a one-line
    explanation of *why* the score is what it is (an "explainable score"
    instead of a bare label)."""
    available = [(k, v) for k, v in sub_scores.items() if v is not None]
    ranked = sorted(available, key=lambda kv: kv[1], reverse=True)
    up = ranked[:n]
    down = list(reversed(ranked[-n:])) if len(ranked) > n else []
    return up, down


def _fmt(v, pct: bool = False, decimals: int = 2, suffix: str = "") -> str:
    if v is None:
        return "N/A"
    if pct:
        return f"{v*100:.{decimals}f}%"
    return f"{v:.{decimals}f}{suffix}"


def render_layer_detail(key: str, d: dict):
    """The raw numbers behind a layer's score (e.g. the actual Altman Z or
    FCF Yield value, not just the 0-100 sub-score) -- shown inside each
    layer's expander so a user who wants to check the math can."""
    if not d:
        st.caption("No data available for this layer.")
        return
    if d.get("error"):
        st.caption(f"This layer failed to compute: {d['error']}")
        return

    if key == "S1":
        rows = [
            ("Altman Z''-Score", _fmt(d.get("altman_z"))),
            ("Piotroski F-Score", f"{d['piotroski_f']}/9" if d.get("piotroski_f") is not None else "N/A"),
            ("Beneish M-Score", _fmt(d.get("beneish_m"))),
            ("DPS Growth (sub-score)", _fmt(d.get("dps_growth_score"), decimals=0)),
        ]
    elif key == "S2":
        rows = [
            ("ROIC", _fmt(d.get("roic"), pct=True)),
            ("WACC", _fmt(d.get("wacc"), pct=True)),
            ("ROIC − WACC Spread", _fmt(d.get("spread"), pct=True)),
            ("FCF Yield", _fmt(d.get("fcf_yield"), pct=True)),
            ("ROCE", _fmt(d.get("roce"), pct=True)),
            ("Gross Margin", _fmt(d.get("gross_margin"), pct=True)),
            ("Revenue CAGR/YoY", _fmt(d.get("revenue_cagr"), pct=True)),
            ("Receivables Days", _fmt(d.get("receivables_days"), decimals=1, suffix=" days")),
        ]
    elif key == "S3":
        votes = d.get("votes", {})
        det = d.get("details", {})
        rows = [
            (f"P/E ({votes.get('PE', '—')})", _fmt(det.get("PE", {}).get("pe"))),
            (f"EV/EBITDA ({votes.get('EV_EBITDA', '—')})", _fmt(det.get("EV_EBITDA", {}).get("ev_ebitda"))),
            (f"P/FCF ({votes.get('P_FCF', '—')})", _fmt(det.get("P_FCF", {}).get("p_fcf"))),
            (f"PEG ({votes.get('PEG', '—')})", _fmt(det.get("PEG", {}).get("peg"))),
            (f"Reverse DCF implied growth ({votes.get('Reverse_DCF', '—')})",
             _fmt(det.get("Reverse_DCF", {}).get("implied_g"), pct=True)),
            ("Reverse DCF vs. historical growth", _fmt(det.get("Reverse_DCF", {}).get("historical_g"), pct=True)),
            (f"Graham Number ({votes.get('Graham', '—')})", _fmt(det.get("Graham", {}).get("graham"))),
            (f"DDM intrinsic value ({votes.get('DDM', '—')})", _fmt(det.get("DDM", {}).get("intrinsic"))),
            (f"P/B ({votes.get('P_BV', '—')})", _fmt(det.get("P_BV", {}).get("pb"))),
            (f"P/S ({votes.get('P_S', '—')})", _fmt(det.get("P_S", {}).get("ps"))),
        ]
    elif key == "S4":
        rows = [
            ("Sharpe Ratio", _fmt(d.get("sharpe"))),
            ("Beta", _fmt(d.get("beta"))),
            ("Historical VaR 95%", _fmt(d.get("VaR_95"), pct=True)),
            ("Historical VaR 99%", _fmt(d.get("VaR_99"), pct=True)),
            ("CVaR 95%", _fmt(d.get("CVaR_95"), pct=True)),
            ("GARCH(1,1) Volatility (annualized)", _fmt(d.get("garch_vol_annualized"), pct=True)),
        ]
    elif key == "S5":
        rows = [
            ("Current Price", _fmt(d.get("current_price"))),
            ("P10 (1yr simulated)", _fmt(d.get("P10"))),
            ("P50 / Median (1yr simulated)", _fmt(d.get("P50"))),
            ("P90 (1yr simulated)", _fmt(d.get("P90"))),
            ("Probability of Loss", _fmt(d.get("prob_loss"), pct=True)),
            ("Median Upside", _fmt(d.get("upside_P50"), pct=True)),
        ]
    else:
        # L6/L7/L8/L9 already return a human-readable "details" list.
        for line in (d.get("details") or []):
            st.markdown(f"- {line}")
        if not d.get("details"):
            st.caption("No details available for this layer.")
        return

    for label, value in rows:
        st.markdown(f"**{label}:** {value}")


def render_score_card(result: dict):
    score = result["prism_score"]
    signal = result["signal"]
    confidence = result["confidence"]

    render_score_gauge(score, signal)

    st.caption(
        "Quantitative research tool only -- not investment advice, and not a "
        "recommendation to buy, sell, or hold any security. Nothing here "
        "constitutes a regulated investment recommendation."
    )

    up, down = _top_drivers(result["sub_scores"])
    if up and down:
        up_str = " · ".join(f"{LAYER_INFO[k][0]} {LAYER_INFO[k][1]} ({v:.0f})" for k, v in up)
        down_str = " · ".join(f"{LAYER_INFO[k][0]} {LAYER_INFO[k][1]} ({v:.0f})" for k, v in down)
        st.markdown(
            f"""
            <div style="font-size:12px; color:{_TEXT_SECONDARY}; margin:4px 0 12px;">
              <span style="color:{_GREEN};">&#9650; Driving up:</span> {up_str} &nbsp;&nbsp;
              <span style="color:{_RED};">&#9660; Driving down:</span> {down_str}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Sub-scores -- weights MUST match v2.1 spec exactly. Each row looks
    # exactly like the original static bar (no arrow icon, no extra label)
    # but is itself clickable. Streamlit's button can't be sized via normal
    # CSS here -- its wrapper collapses to the content's min-content size
    # inside Streamlit's own internal flex layout no matter what width/height
    # (even `!important`, even forced inline) is applied to it, confirmed by
    # inspecting the live DOM -- so instead of fighting that, the (invisible)
    # button is rendered in normal document flow right after the row, then
    # pulled up over it with a negative top margin exactly equal to the
    # row's own fixed height (every row uses identical padding/line-height,
    # so this pixel figure is constant, not a guess per-row).
    _ROW_H = 32
    st.markdown(
        f"""
        <style>
        /* Tight row spacing: Streamlit puts its own ~1rem flex gap between
           every element (markdown row, button, detail container), which on
           top of each row's own padding made the list look far looser than
           the original compact design -- collapsed here to just the row's
           own small padding. Scoped to this block only (by key) so it
           doesn't loosen/tighten spacing anywhere else on the page. */
        div[class*="st-key-prism_layers_block"][data-testid="stVerticalBlock"],
        div[class*="st-key-prism_layers_block"] div[data-testid="stVerticalBlock"] {{
            gap: 0 !important; min-height: 0 !important;
        }}
        div[class*="st-key-prism_layers_block"] div[data-testid="stElementContainer"] {{
            margin: 0 !important; min-height: 0 !important;
        }}
        div[class*="st-key-prism_layer_btn_"] {{
            margin-top: -{_ROW_H}px !important; min-height: 0 !important;
        }}
        div[class*="st-key-prism_layer_btn_"] button {{
            width: 100% !important; height: {_ROW_H}px !important;
            min-height: 0 !important; min-width: 0 !important;
            opacity: 0 !important; margin: 0 !important; padding: 0 !important;
            border: none !important; background: transparent !important;
            cursor: pointer !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    layer_details = result.get("layer_details", {})
    with st.container(key="prism_layers_block"):
        for key, (layer, name, weight) in LAYER_INFO.items():
            sub = result["sub_scores"].get(key)
            if sub is not None:
                row_color = _score_color(sub)
                score_label = f"{sub:.0f}"
                bar_width = max(0.0, min(100.0, sub))
            else:
                row_color = _MUTED
                score_label = "N/A"
                bar_width = 0.0

            show_key = f"prism_layer_open_{key}"
            if show_key not in st.session_state:
                st.session_state[show_key] = False

            st.markdown(
                f"""
                <div style="display:flex; align-items:center;
                            padding:4px 0;">
                  <span style="color:{_TEXT_SECONDARY}; width:30px; font-size:12px">{layer}</span>
                  <span style="color:#FFFFFF; flex:1; font-size:13px">{name}</span>
                  <div style="width:100px; background:{_BG};
                              border-radius:4px; height:6px; margin-right:12px;">
                    <div style="width:{bar_width:.0f}%; background:{row_color};
                                height:6px; border-radius:4px;"></div>
                  </div>
                  <span style="color:{row_color}; width:35px;
                               text-align:right; font-size:14px; font-weight:600">
                    {score_label}
                  </span>
                  <span style="color:{_TEXT_SECONDARY}; width:40px;
                               text-align:right; font-size:12px">{weight*100:.0f}%</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            # width="stretch": without it Streamlit shrinks the button (and
            # its wrapper div) down to the content's own size -- here just a
            # single space -- so the CSS override above has nothing wide to
            # cover.
            if st.button(" ", key=f"prism_layer_btn_{key}", width="stretch"):
                st.session_state[show_key] = not st.session_state[show_key]

            if st.session_state[show_key]:
                with st.container(border=True):
                    render_layer_detail(key, layer_details.get(layer))

    # Confidence meter
    st.markdown(
        f"""
        <div style="margin:16px 0;">
          <div style="display:flex; justify-content:space-between;
                      margin-bottom:6px;">
            <span style="color:{_TEXT_SECONDARY}; font-size:12px">DATA CONFIDENCE</span>
            <span style="color:{_GOLD}; font-size:12px;
                         font-weight:600">{confidence:.0f}%</span>
          </div>
          <div style="background:{_BG}; border-radius:4px; height:6px;">
            <div style="width:{confidence:.0f}%; background:linear-gradient(
                        90deg, {_GOLD}, #FFD700);
                        height:6px; border-radius:4px;"></div>
          </div>
          <div style="color:{_TEXT_SECONDARY}; font-size:11px; margin-top:4px">
            {result['available_layers']}/9 layers computed
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Mixed signal warning
    if signal == "MIXED":
        st.warning("Valuation models disagree — exercise additional due diligence before deciding.")
