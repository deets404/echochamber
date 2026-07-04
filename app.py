"""
EchoChamber - Block 3: The Dashboard (Newspaper theme, v5)
------------------------------------------------------------
"""

import streamlit as st
import pandas as pd
import altair as alt
from transformers import pipeline
from sentence_transformers import SentenceTransformer

from collector import scrape_article
from analyzer import analyze_sentiment, analyze_emotion, calculate_divergence


st.set_page_config(page_title="The EchoChamber", layout="wide")

CREAM = "#f2ede1"
INK = "#2b2620"
MUTED = "#8a7f6c"
RULE = "#c9bfa8"
ERROR_RED = "#a13d3d"

st.markdown(f"""
    <style>
    .stApp {{
        background-color: {CREAM};
        border: 8px solid {INK};
        padding: 24px 48px;
    }}
    .masthead {{
        text-align: center;
        border-top: 4px solid {INK};
        border-bottom: 4px solid {INK};
        padding: 18px 0;
        margin-bottom: 6px;
    }}
    .masthead h1 {{
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 58px;
        font-weight: 700;
        color: {INK};
        letter-spacing: 2px;
        margin: 0;
    }}
    .masthead .subtitle {{
        font-size: 15px;
        color: {INK};
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin: 8px 0 0;
    }}
    .masthead .mini-subtitle {{
        font-size: 12px;
        color: {MUTED};
        letter-spacing: 0.5px;
        margin: 3px 0 0;
    }}
    .edition-line {{
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        color: {MUTED};
        border-bottom: 0.5px solid {RULE};
        padding-bottom: 8px;
        margin-bottom: 20px;
    }}
    .infobox {{
        border-top: 2px solid {INK};
        border-bottom: 2px solid {INK};
        padding: 12px 0;
        margin-bottom: 24px;
        text-align: center;
    }}
    .infobox-label {{
        font-size: 10px;
        color: {MUTED};
        text-transform: uppercase;
        letter-spacing: 1px;
        margin: 0;
    }}
    .infobox-value {{
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 24px;
        color: {INK};
        margin: 2px 0 0;
    }}
    .headline {{
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 20px;
        font-weight: 600;
        color: {INK};
        line-height: 1.3;
        margin: 0 0 8px;
    }}
    .byline {{
        font-size: 11px;
        color: {MUTED};
        text-transform: uppercase;
        letter-spacing: 1px;
        margin: 0 0 4px;
        text-align: center;
    }}
    .article-body {{
        font-size: 14px;
        line-height: 1.7;
        color: {INK};
    }}
    .howitworks {{
        font-size: 15px;
        line-height: 1.8;
        color: {INK};
    }}
    .howitworks h3 {{
        font-family: Georgia, serif;
        font-size: 20px;
        margin-bottom: 6px;
    }}
    .field-hint {{
        color: {INK};
        font-size: 12px;
        font-style: italic;
        margin: 2px 0 10px;
        text-align: center;
    }}
    .status-text {{
        text-align: center;
        font-size: 14px;
        color: {INK};
        margin-top: 14px;
    }}
    .error-text {{
        text-align: center;
        color: {ERROR_RED};
        font-size: 13px;
        margin-top: 14px;
    }}
    .divider {{
        border-left: 1px solid {RULE};
        height: 520px;
        margin: 0 auto;
    }}
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )
    emotion_pipeline = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None
    )
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return sentiment_pipeline, emotion_pipeline, embedding_model


def make_emotion_chart(emotions1, emotions2):
    """Builds a bar chart styled to match the cream newspaper background."""
    rows = []
    for emotion, score in emotions1.items():
        rows.append({"Emotion": emotion, "Score": score, "Source": "Source 1"})
    for emotion, score in emotions2.items():
        rows.append({"Emotion": emotion, "Score": score, "Source": "Source 2"})
    df = pd.DataFrame(rows)

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Score:Q", title=None),
            y=alt.Y("Emotion:N", title=None, sort="-x"),
            color=alt.Color(
                "Source:N",
                scale=alt.Scale(range=[INK, RULE]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            yOffset="Source:N",
        )
        .properties(background=CREAM, height=380)
        .configure_axis(labelColor=INK, gridColor=RULE, domainColor=INK, labelFontSize=13)
        .configure_view(strokeWidth=0)
        .configure_legend(labelColor=INK, labelFontSize=13)
    )
    return chart


# --- Masthead (always visible) ---
st.markdown("""
    <div class="masthead">
        <h1>The EchoChamber</h1>
        <p class="subtitle">Media narrative divergence, tracked</p>
        <p class="mini-subtitle">AI-powered analysis of tone, emotion, and framing across news sources</p>
    </div>
""", unsafe_allow_html=True)

if "results" not in st.session_state:
    st.session_state.results = None
if "show_hints" not in st.session_state:
    st.session_state.show_hints = False


# =========================================================
# STATE 1: No results yet — left: why/how, right: url inputs
# =========================================================
if not st.session_state.results:

    st.markdown("""
        <div class="edition-line">
            <span>Edition: awaiting input</span>
            <span>0 sources compared</span>
        </div>
    """, unsafe_allow_html=True)

    left_col, mid_col, right_col = st.columns([1.3, 0.06, 1])

    with left_col:
        st.markdown("""
            <div class="howitworks">
                <h3>Why EchoChamber?</h3>
                <p>
                The same story, told two ways — measured, not just noticed.
                </p>
                <p>
                Two outlets can cover the exact same event and leave readers
                with completely different impressions — different word
                choices, different emphasis, different emotional undertones.
                EchoChamber pulls back the curtain on that gap, using real AI
                models to measure sentiment, emotion, and meaning-level
                similarity between two articles, instead of relying on gut
                feeling or spotting bias by eye.
                </p>
                <h3 style="margin-top:20px;">How this works</h3>
                <p>
                Paste two news article links on the right — ideally two
                different outlets covering the <em>same</em> story.
                EchoChamber scrapes both articles, then measures:
                </p>
                <p>
                <b>Tone</b> — whether each article reads as positive or negative overall.<br>
                <b>Emotion</b> — the mix of fear, anger, joy, sadness, and surprise in the writing.<br>
                <b>Divergence score</b> — how differently the two articles frame
                the same event, based on meaning, not just shared keywords.
                </p>
                <p style="color:{MUTED}; font-size:13px;">
                Note: some sites (paywalled or JavaScript-heavy pages) can't
                be scraped — you'll get a clear message if that happens.
                </p>
            </div>
        """.replace("{MUTED}", MUTED), unsafe_allow_html=True)

    with mid_col:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    with right_col:
        st.markdown('<p class="byline">Source 1 URL</p>', unsafe_allow_html=True)
        url1 = st.text_input("Source 1 URL", label_visibility="collapsed", key="url1")
        if st.session_state.show_hints and not url1:
            st.markdown('<p class="field-hint">*Please enter to apply</p>', unsafe_allow_html=True)

        st.markdown('<p class="byline">Source 2 URL</p>', unsafe_allow_html=True)
        url2 = st.text_input("Source 2 URL", label_visibility="collapsed", key="url2")
        if st.session_state.show_hints and not url2:
            st.markdown('<p class="field-hint">*Please enter to apply</p>', unsafe_allow_html=True)

        run_button = st.button("Run analysis", use_container_width=True)
        status_slot = st.empty()

    if run_button:
        if not url1 or not url2:
            st.session_state.show_hints = True
            st.rerun()

        st.session_state.show_hints = False
        error_msg = None
        title1 = text1 = title2 = text2 = None

        status_slot.markdown('<p class="status-text">Scraping source 1...</p>', unsafe_allow_html=True)
        try:
            title1, text1 = scrape_article(url1, save_as="source1.txt")
        except Exception:
            error_msg = "Couldn't extract this article — the site may be blocking automated access or is paywalled. Try a different source."
        if not error_msg and not text1.strip():
            error_msg = "This page didn't return readable text — it may load content dynamically."

        if not error_msg:
            status_slot.markdown('<p class="status-text">Scraping source 2...</p>', unsafe_allow_html=True)
            try:
                title2, text2 = scrape_article(url2, save_as="source2.txt")
            except Exception:
                error_msg = "Couldn't extract this article — the site may be blocking automated access or is paywalled. Try a different source."
            if not error_msg and not text2.strip():
                error_msg = "This page didn't return readable text — it may load content dynamically."

        if error_msg:
            status_slot.markdown(f'<p class="error-text">{error_msg}</p>', unsafe_allow_html=True)
            st.stop()

        status_slot.markdown('<p class="status-text">Running analysis...</p>', unsafe_allow_html=True)
        sentiment_pipeline, emotion_pipeline, embedding_model = load_models()
        label1, score1 = analyze_sentiment(text1, sentiment_pipeline)
        label2, score2 = analyze_sentiment(text2, sentiment_pipeline)
        emotions1 = analyze_emotion(text1, emotion_pipeline)
        emotions2 = analyze_emotion(text2, emotion_pipeline)
        similarity, divergence = calculate_divergence(text1, text2, embedding_model)

        status_slot.empty()

        st.session_state.results = {
            "title1": title1, "text1": text1, "label1": label1, "emotions1": emotions1,
            "title2": title2, "text2": text2, "label2": label2, "emotions2": emotions2,
            "divergence": divergence,
        }
        st.rerun()


# =========================================================
# STATE 2: Results exist — infobox on top, news left, chart right
# =========================================================
else:
    r = st.session_state.results

    col_edition, col_reset = st.columns([4, 1])
    with col_edition:
        st.markdown("""
            <div class="edition-line" style="border-bottom:none;">
                <span>Edition: comparison ready</span>
                <span>2 sources compared</span>
            </div>
        """, unsafe_allow_html=True)
    with col_reset:
        if st.button("New search", use_container_width=True):
            st.session_state.results = None
            st.session_state.show_hints = False
            st.rerun()

    st.markdown(f"""
        <div class="infobox">
            <div style="display:grid; grid-template-columns:repeat(3,1fr);">
                <div>
                    <p class="infobox-label">Divergence</p>
                    <p class="infobox-value">{r['divergence']}%</p>
                </div>
                <div style="border-left:0.5px solid {RULE}; border-right:0.5px solid {RULE};">
                    <p class="infobox-label">Source 1 tone</p>
                    <p class="infobox-value">{r['label1'].title()}</p>
                </div>
                <div>
                    <p class="infobox-label">Source 2 tone</p>
                    <p class="infobox-value">{r['label2'].title()}</p>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    left_col, mid_col, right_col = st.columns([1, 0.06, 1.3])

    with left_col:
        st.markdown(f"""
            <p class="byline">{r['title1'][:40]}</p>
            <p class="headline">Source 1 coverage</p>
            <p class="article-body">{r['text1'][:500]}...</p>
            <hr style="border-top: 0.5px solid {RULE}; margin: 16px 0;">
            <p class="byline">{r['title2'][:40]}</p>
            <p class="headline">Source 2 coverage</p>
            <p class="article-body">{r['text2'][:500]}...</p>
        """, unsafe_allow_html=True)

    with mid_col:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    with right_col:
        st.markdown('<p class="headline" style="font-size:16px; text-align:center;">Emotion breakdown</p>', unsafe_allow_html=True)
        st.altair_chart(make_emotion_chart(r["emotions1"], r["emotions2"]), use_container_width=True)