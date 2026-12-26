"""
CineMetrics AI — Çıkmamış Filmler İçin Sızıntısız IMDb Puanı Tahmin Arayüzü.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PIPELINE_PATH = ARTIFACTS_DIR / "cinemetrics_pipeline.pkl"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
LOGO_PATH = BASE_DIR / "logo.png"

CUSTOM_ENTRY_OPTION = "✨ Farklı Bir İsim Gireceğim"

# Koyu overlay altında atmosferik sinema salonu arka planı
CINEMA_BG_URL = (
    "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba"
    "?auto=format&fit=crop&w=1920&q=80"
)

st.set_page_config(
    page_title="CineMetrics AI | IMDb Projeksiyon Motoru",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def load_pipeline():
    if not PIPELINE_PATH.exists():
        return None
    return joblib.load(PIPELINE_PATH)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict | None:
    if not METADATA_PATH.exists():
        return None
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_logo_base64() -> str | None:
    """logo.png dosyasını (TIFF/PNG fark etmeksizin) güvenli PNG base64 olarak döndürür."""
    if not LOGO_PATH.exists():
        return None
    try:
        with Image.open(LOGO_PATH) as img:
            buf = io.BytesIO()
            img.convert("RGBA").save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        return None


def inject_futuristic_theme() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

        :root {{
            --sidebar-bg: #101415;
            --input-bg: #121212;
            --accent-cyan: #a8e8ff;
            --accent-purple: #dfb7ff;
            --text-primary: #eef6fa;
            --text-muted: #9eb0ba;
            --card-bg: rgba(16, 20, 24, 0.78);
            --card-border: rgba(168, 232, 255, 0.22);
        }}

        /* Ana uygulama arka planı — koyu overlay'li sinema salonu */
        .stApp {{
            background-color: #090c0e;
            background-image:
                radial-gradient(circle at 18% 20%, rgba(168, 232, 255, 0.10), transparent 42%),
                radial-gradient(circle at 82% 16%, rgba(223, 183, 255, 0.11), transparent 44%),
                linear-gradient(160deg, rgba(8, 11, 14, 0.89) 0%, rgba(11, 14, 18, 0.93) 55%, rgba(12, 10, 18, 0.95) 100%),
                url("{CINEMA_BG_URL}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            color: var(--text-primary);
            font-family: 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        header[data-testid="stHeader"] {{
            background: rgba(10, 14, 16, 0.55);
            backdrop-filter: blur(8px);
        }}

        /* Sidebar tasarımı */
        section[data-testid="stSidebar"] {{
            background-color: #101415 !important;
            border-right: 1px solid rgba(168, 232, 255, 0.16);
        }}

        section[data-testid="stSidebar"] > div {{
            background-color: #101415 !important;
        }}

        /* Başlıklar */
        h1, h2, h3, .cm-title {{
            font-family: 'Orbitron', 'Space Grotesk', sans-serif !important;
            letter-spacing: 0.04em;
        }}

        /* Input bileşenleri (#121212) */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"],
        .stNumberInput input,
        .stTextInput input {{
            background-color: #121212 !important;
            color: #eef6fa !important;
            border-color: rgba(168, 232, 255, 0.24) !important;
            border-radius: 10px !important;
        }}

        div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="input"] > div:focus-within,
        .stNumberInput input:focus,
        .stTextInput input:focus {{
            border-color: #a8e8ff !important;
            box-shadow: 0 0 0 1px rgba(168, 232, 255, 0.45), 0 0 16px rgba(168, 232, 255, 0.18) !important;
        }}

        ul[data-baseweb="menu"] {{
            background-color: #121212 !important;
            border: 1px solid rgba(168, 232, 255, 0.25) !important;
        }}

        /* Etiketler */
        label[data-testid="stWidgetLabel"] p {{
            color: #d6eaf2 !important;
            font-weight: 500 !important;
            font-size: 0.94rem !important;
        }}

        /* Neon aksiyon butonu */
        div.stButton > button {{
            background: linear-gradient(135deg, rgba(168, 232, 255, 0.18) 0%, rgba(223, 183, 255, 0.22) 100%) !important;
            color: #f4fbff !important;
            border: 1px solid #a8e8ff !important;
            border-radius: 12px !important;
            padding: 0.85rem 1.25rem !important;
            font-family: 'Orbitron', 'Space Grotesk', sans-serif !important;
            font-weight: 700 !important;
            font-size: 0.96rem !important;
            letter-spacing: 0.06em !important;
            box-shadow: 0 0 22px rgba(168, 232, 255, 0.18), inset 0 0 14px rgba(223, 183, 255, 0.10) !important;
            transition: all 0.22s ease !important;
        }}

        div.stButton > button:hover {{
            border-color: #dfb7ff !important;
            background: linear-gradient(135deg, rgba(168, 232, 255, 0.30) 0%, rgba(223, 183, 255, 0.34) 100%) !important;
            box-shadow: 0 0 28px rgba(223, 183, 255, 0.36), 0 0 18px rgba(168, 232, 255, 0.28) !important;
            transform: translateY(-1px);
        }}

        /* Metric kartı */
        div[data-testid="stMetric"] {{
            background: linear-gradient(145deg, rgba(18, 22, 26, 0.88), rgba(22, 18, 30, 0.85));
            border: 1px solid rgba(168, 232, 255, 0.32);
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.42), 0 0 24px rgba(168, 232, 255, 0.08);
        }}

        div[data-testid="stMetricLabel"] p {{
            color: #a8e8ff !important;
            font-family: 'Orbitron', sans-serif !important;
            font-size: 0.82rem !important;
            letter-spacing: 0.08em !important;
            text-transform: uppercase;
        }}

        div[data-testid="stMetricValue"] {{
            color: #ffffff !important;
            font-family: 'Orbitron', sans-serif !important;
            font-size: 2.75rem !important;
            text-shadow: 0 0 20px rgba(168, 232, 255, 0.40);
        }}

        div[data-testid="stMetricDelta"] {{
            color: #dfb7ff !important;
            font-weight: 600 !important;
            font-size: 1rem !important;
        }}

        /* Expander */
        div[data-testid="stExpander"] {{
            background-color: rgba(16, 20, 24, 0.82) !important;
            border: 1px solid rgba(223, 183, 255, 0.28) !important;
            border-radius: 14px !important;
        }}

        /* Özel kart sınıfları */
        .cm-hero {{
            background: linear-gradient(135deg, rgba(16, 22, 26, 0.86) 0%, rgba(22, 18, 32, 0.82) 100%);
            border: 1px solid rgba(168, 232, 255, 0.24);
            border-radius: 18px;
            padding: 1.4rem 1.75rem;
            margin-bottom: 1.4rem;
            backdrop-filter: blur(12px);
            box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
        }}

        .cm-hero-badge {{
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #a8e8ff;
            background: rgba(168, 232, 255, 0.10);
            border: 1px solid rgba(168, 232, 255, 0.34);
            border-radius: 999px;
            padding: 0.26rem 0.78rem;
            margin-bottom: 0.65rem;
        }}

        .cm-hero h1 {{
            margin: 0;
            font-size: 2.05rem;
            background: linear-gradient(90deg, #a8e8ff 0%, #eef6fa 48%, #dfb7ff 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        .cm-hero p {{
            margin: 0.45rem 0 0 0;
            color: #b4c6d0;
            font-size: 0.98rem;
        }}

        .cm-panel-header {{
            font-family: 'Orbitron', sans-serif;
            font-size: 0.96rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #a8e8ff;
            border-bottom: 1px solid rgba(168, 232, 255, 0.20);
            padding-bottom: 0.55rem;
            margin-bottom: 1rem;
        }}

        .cm-panel-header.purple {{
            color: #dfb7ff;
            border-bottom-color: rgba(223, 183, 255, 0.24);
        }}

        .cm-placeholder-card {{
            background: linear-gradient(155deg, rgba(16, 20, 24, 0.82), rgba(20, 17, 28, 0.80));
            border: 1px dashed rgba(168, 232, 255, 0.34);
            border-radius: 16px;
            padding: 1.5rem;
            margin-bottom: 1rem;
            backdrop-filter: blur(10px);
        }}

        .cm-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            color: #a8e8ff;
            background: rgba(168, 232, 255, 0.10);
            border: 1px solid rgba(168, 232, 255, 0.30);
            border-radius: 999px;
            padding: 0.24rem 0.75rem;
        }}

        .cm-status-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #a8e8ff;
            box-shadow: 0 0 10px #a8e8ff;
            display: inline-block;
        }}

        .cm-sidebar-card {{
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(168, 232, 255, 0.15);
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            margin-top: 0.75rem;
            font-size: 0.86rem;
            line-height: 1.55;
            color: #cfe0e8;
        }}

        .cm-sidebar-label {{
            font-family: 'Orbitron', sans-serif;
            font-size: 0.72rem;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #dfb7ff;
            margin-bottom: 0.35rem;
        }}

        .cm-score-bar-track {{
            width: 100%;
            height: 10px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.09);
            overflow: hidden;
            margin: 0.65rem 0 0.35rem 0;
        }}

        .cm-score-bar-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #a8e8ff 0%, #dfb7ff 100%);
            box-shadow: 0 0 14px rgba(168, 232, 255, 0.55);
        }}

        .cm-tier-badge {{
            display: inline-block;
            margin-top: 0.55rem;
            padding: 0.32rem 0.82rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            color: #101415;
            background: linear-gradient(90deg, #a8e8ff 0%, #dfb7ff 100%);
        }}

        .cm-factor-box {{
            background: rgba(18, 18, 18, 0.88);
            border-left: 3px solid #a8e8ff;
            border-radius: 8px;
            padding: 0.75rem 0.95rem;
            margin-bottom: 0.65rem;
            font-size: 0.90rem;
            line-height: 1.5;
        }}

        .cm-factor-box.purple {{
            border-left-color: #dfb7ff;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_score_tier(score: float) -> str:
    if score >= 7.5:
        return "🌟 Başyapıt / Ödül Adayı Bandı"
    if score >= 6.8:
        return "🎬 Yüksek İzleyici Beğenisi Bandı"
    if score >= 6.0:
        return "⚡ Ortalama Üstü / Sağlam Yapım Bandı"
    if score >= 5.2:
        return "🎞️ Orta Segment Bandı"
    return "⚠️ Yüksek Riskli / Düşük Puan Bandı"


def render_sidebar(metadata: dict) -> None:
    with st.sidebar:
        logo_b64 = load_logo_base64()
        if logo_b64:
            st.markdown(
                f"""
                <div style="text-align:center; padding: 0.35rem 0 0.65rem 0;">
                    <img src="data:image/png;base64,{logo_b64}"
                         alt="CineMetrics AI Logo"
                         style="width: 148px; filter: drop-shadow(0 0 14px rgba(168,232,255,0.28));" />
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div style="text-align:center; margin-bottom: 0.8rem;">
                <div class="cm-title" style="font-size:1.38rem; font-weight:800;
                    background: linear-gradient(90deg, #a8e8ff, #dfb7ff);
                    -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                    CineMetrics AI
                </div>
                <div style="margin-top:0.45rem;">
                    <span class="cm-status-pill">
                        <span class="cm-status-dot"></span>
                        SİSTEM AKTİF • LEAKAGE-FREE
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        rf_test = metadata["metrics"]["random_forest"]["test"]
        summary = metadata["dataset_summary"]
        date_str = (
            f"{summary['train_date_range'][0][:4]}–{summary['train_date_range'][1][:4]} (Eğitim) · "
            f"{summary['test_date_range'][0][:4]}–{summary['test_date_range'][1][:4]} (Test)"
            if summary.get("train_date_range") and summary.get("test_date_range")
            else "Rastgele %80 / %20 Bölme"
        )

        st.markdown(
            f"""
            <div class="cm-sidebar-card">
                <div class="cm-sidebar-label">Algoritma Mimarisi</div>
                <div><strong>Model:</strong> {metadata['model_name']}</div>
                <div><strong>Ön İşleme:</strong> SimpleImputer · OneHotEncoder · TargetEncoder (smooth=auto)</div>
                <div><strong>Test MAE / RMSE:</strong> <span style="color:#a8e8ff;">±{rf_test['mae']:.2f}</span> / {rf_test['rmse']:.2f}</div>
                <div><strong>Test R²:</strong> <span style="color:#dfb7ff;">{rf_test['r2']:.4f}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="cm-sidebar-card">
                <div class="cm-sidebar-label">Veri Kümesi Özeti</div>
                <div><strong>Toplam Temiz Film:</strong> {summary['total_clean_rows']:,}</div>
                <div><strong>Eğitim / Test:</strong> {summary['train_rows_after_iqr']:,} / {summary['test_rows']:,}</div>
                <div><strong>Bölme:</strong> {date_str}</div>
                <div><strong>Yönetmen (Eğitim):</strong> {summary['unique_directors_train']:,}</div>
                <div><strong>Başrol (Eğitim):</strong> {summary['unique_actors_train']:,}</div>
                <div><strong>Tür Sayısı:</strong> {summary['unique_genres']}</div>
                <div><strong>Global Taban Puan:</strong> <span style="color:#a8e8ff;">{metadata['global_mean_score']:.2f}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="cm-sidebar-card" style="border-color: rgba(223, 183, 255, 0.22);">
                <div class="cm-sidebar-label">Veri Sızıntısı Koruması</div>
                <div style="color:#9eb0ba; font-size:0.82rem;">
                    <code>revenue</code>, <code>vote_count</code> ve <code>popularity</code> gibi
                    vizyon sonrası metrikler modele kesinlikle dahil edilmemiştir.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_futuristic_theme()

    pipeline = load_pipeline()
    metadata = load_metadata()

    if pipeline is None or metadata is None:
        st.error(
            "⚠️ Model artifact dosyaları (`artifacts/cinemetrics_pipeline.pkl` ve "
            "`artifacts/metadata.json`) bulunamadı. Lütfen önce `python3 train.py` komutunu çalıştırın."
        )
        st.stop()

    render_sidebar(metadata)

    # Hero başlık
    st.markdown(
        """
        <div class="cm-hero">
            <div class="cm-hero-badge">Pre-Release Projection Engine • v2.0</div>
            <h1>CineMetrics AI</h1>
            <p>
                Henüz vizyona girmemiş filmler için yalnızca yapım öncesi parametrelerle
                veri sızıntısız (leakage-free) IMDb puanı projeksiyonu.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    directors_map: dict = metadata["directors"]
    actors_map: dict = metadata["actors"]
    genres_list: list[str] = metadata["genres"]
    global_mean: float = float(metadata["global_mean_score"])
    test_mae: float = float(metadata["metrics"]["random_forest"]["test"]["mae"])
    defaults: dict = metadata.get("defaults", {})
    default_budget = int(defaults.get("median_budget", 25_000_000))
    default_runtime = int(defaults.get("median_runtime", 105))

    director_options = [CUSTOM_ENTRY_OPTION] + list(directors_map.keys())
    actor_options = [CUSTOM_ENTRY_OPTION] + list(actors_map.keys())

    # Varsayılan olarak tanınmış ilk isim seçili gelsin (index 1 varsa)
    default_dir_idx = 1 if len(director_options) > 1 else 0
    default_act_idx = 1 if len(actor_options) > 1 else 0
    default_genre_idx = genres_list.index("Drama") if "Drama" in genres_list else 0

    col_left, col_right = st.columns([1.1, 1.0], gap="large")

    # SOL SÜTUN: GİRDİLER
    with col_left:
        st.markdown('<div class="cm-panel-header">01 // Yapım Parametreleri</div>', unsafe_allow_html=True)

        selected_director_opt = st.selectbox(
            "🎬 Yönetmen",
            options=director_options,
            index=default_dir_idx,
            help="Eğitim setindeki yönetmenlerden seçebilir veya manuel yeni bir isim girebilirsiniz.",
        )
        if selected_director_opt == CUSTOM_ENTRY_OPTION:
            director_input = st.text_input(
                "Yeni Yönetmen Adı",
                placeholder="Örn: Denis Villeneuve",
                key="custom_director_input",
            ).strip()
            director_name = director_input if director_input else "Bilinmeyen Yönetmen"
        else:
            director_name = selected_director_opt

        selected_actor_opt = st.selectbox(
            "⭐ Başrol Oyuncusu",
            options=actor_options,
            index=default_act_idx,
            help="Eğitim setindeki oyunculardan seçebilir veya manuel yeni bir isim girebilirsiniz.",
        )
        if selected_actor_opt == CUSTOM_ENTRY_OPTION:
            actor_input = st.text_input(
                "Yeni Başrol Oyuncusu Adı",
                placeholder="Örn: Timothée Chalamet",
                key="custom_actor_input",
            ).strip()
            actor_name = actor_input if actor_input else "Bilinmeyen Oyuncu"
        else:
            actor_name = selected_actor_opt

        selected_genre = st.selectbox(
            "🎭 Ana Tür",
            options=genres_list,
            index=default_genre_idx,
            help="Veri setindeki gerçek film türlerinden dinamik olarak yüklenir.",
        )

        input_c1, input_c2 = st.columns(2, gap="medium")
        with input_c1:
            budget = st.number_input(
                "💰 Bütçe ($)",
                min_value=0,
                max_value=600_000_000,
                value=default_budget,
                step=1_000_000,
                help="0 girilirse pipeline içinde eğitim seti medyanı (SimpleImputer) kullanılır.",
            )
        with input_c2:
            runtime = st.number_input(
                "⏱️ Süre (Dakika)",
                min_value=0,
                max_value=360,
                value=default_runtime,
                step=5,
                help="0 girilirse pipeline içinde eğitim seti medyanı (SimpleImputer) kullanılır.",
            )

        budget_display = f"${budget:,.0f}" if budget > 0 else f"Bilinmiyor → Medyan (${default_budget:,.0f})"
        runtime_display = f"{runtime} dk" if runtime > 0 else f"Bilinmiyor → Medyan ({default_runtime} dk)"

        st.caption(f"Aktif konfigürasyon: {selected_genre} • {budget_display} • {runtime_display}")

    # SAĞ SÜTUN: PROJEKSİYON
    with col_right:
        st.markdown(
            '<div class="cm-panel-header purple">02 // IMDb Projeksiyon Konsolu</div>',
            unsafe_allow_html=True,
        )

        projection_placeholder = st.empty()
        launch_clicked = st.button("🚀 TAHMİN PROTOKOLÜNÜ BAŞLAT", use_container_width=True)

        if launch_clicked:
            # Ham DataFrame'i doğrudan pipeline.predict(df) içine ver
            raw_input_df = pd.DataFrame(
                [
                    {
                        "budget": float(budget) if budget > 0 else np.nan,
                        "runtime": float(runtime) if runtime > 0 else np.nan,
                        "main_genre": selected_genre,
                        "director": director_name,
                        "lead_actor": actor_name,
                    }
                ]
            )
            predicted_score = float(np.clip(pipeline.predict(raw_input_df)[0], 0.0, 10.0))
            st.session_state["last_prediction"] = {
                "score": predicted_score,
                "director": director_name,
                "actor": actor_name,
                "genre": selected_genre,
                "budget": budget,
                "runtime": runtime,
            }

        last_pred = st.session_state.get("last_prediction")

        if last_pred is None:
            with projection_placeholder.container():
                st.markdown(
                    f"""
                    <div class="cm-placeholder-card">
                        <div style="font-family:'Orbitron',sans-serif; color:#a8e8ff; font-size:0.84rem;
                                    letter-spacing:0.1em; text-transform:uppercase; margin-bottom:0.65rem;">
                            Bekleme Modu // Parametre Özeti
                        </div>
                        <div style="color:#d6e7f0; font-size:0.95rem; line-height:1.75;">
                            <div><strong>Yönetmen:</strong> {html.escape(director_name)}</div>
                            <div><strong>Başrol:</strong> {html.escape(actor_name)}</div>
                            <div><strong>Ana Tür:</strong> {html.escape(selected_genre)}</div>
                            <div><strong>Bütçe / Süre:</strong> {html.escape(budget_display)} · {html.escape(runtime_display)}</div>
                        </div>
                        <div style="margin-top:0.95rem; color:#9eb0ba; font-size:0.86rem;">
                            Projeksiyonu hesaplamak için aşağıdaki <strong>Tahmin Protokolünü Başlat</strong>
                            butonuna tıklayın.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            pred_score = last_pred["score"]
            low_band = max(0.0, pred_score - test_mae)
            high_band = min(10.0, pred_score + test_mae)
            pct = min(max(pred_score * 10.0, 0.0), 100.0)
            tier_label = get_score_tier(pred_score)

            with projection_placeholder.container():
                st.metric(
                    label="Tahmini IMDb Puanı",
                    value=f"{pred_score:.2f} / 10",
                    delta=f"±{test_mae:.2f} MAE",
                    delta_color="off",
                )
                st.markdown(
                    f"""
                    <div style="margin: 0.45rem 0 1.05rem 0;">
                        <div class="cm-score-bar-track">
                            <div class="cm-score-bar-fill" style="width: {pct:.1f}%;"></div>
                        </div>
                        <div style="display:flex; justify-content:space-between; font-size:0.83rem; color:#9eb0ba;">
                            <span>Beklenen Aralık: <strong style="color:#a8e8ff;">{low_band:.2f} – {high_band:.2f}</strong></span>
                            <span>Global Ortalama: <strong style="color:#dfb7ff;">{global_mean:.2f}</strong></span>
                        </div>
                        <div class="cm-tier-badge">{tier_label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Analitik Rapor Expander
            p_director = last_pred["director"]
            p_actor = last_pred["actor"]
            p_genre = last_pred["genre"]
            p_budget = last_pred["budget"]
            p_runtime = last_pred["runtime"]
            safe_director = html.escape(p_director)
            safe_actor = html.escape(p_actor)
            safe_genre = html.escape(p_genre)

            with st.expander("⚙️ Sistem Analitik Raporu (Faktör Etkileri)", expanded=True):
                dir_info = directors_map.get(p_director)
                if dir_info:
                    st.markdown(
                        f"""
                        <div class="cm-factor-box">
                            <strong>🎬 Yönetmen ({safe_director}):</strong> Eğitim setinde kayıtlı.<br/>
                            Kariyer Ortalaması: <span style="color:#a8e8ff;"><strong>{dir_info['mean_score']:.2f}</strong></span>
                            &nbsp;•&nbsp; Eğitim Film Sayısı: <strong>{dir_info['count']}</strong>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="cm-factor-box">
                            <strong>🎬 Yönetmen ({safe_director}):</strong> Eğitim setinde kayıt bulunamadı.<br/>
                            <code>TargetEncoder</code> bu bilinmeyen kategori için eğitim seti taban puanı olan
                            <span style="color:#a8e8ff;"><strong>{global_mean:.2f}</strong></span>
                            (<code>global_mean_score</code>) değerini kullanır.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                act_info = actors_map.get(p_actor)
                if act_info:
                    st.markdown(
                        f"""
                        <div class="cm-factor-box purple">
                            <strong>⭐ Başrol Oyuncusu ({safe_actor}):</strong> Eğitim setinde kayıtlı.<br/>
                            Kariyer Ortalaması: <span style="color:#dfb7ff;"><strong>{act_info['mean_score']:.2f}</strong></span>
                            &nbsp;•&nbsp; Eğitim Film Sayısı: <strong>{act_info['count']}</strong>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="cm-factor-box purple">
                            <strong>⭐ Başrol Oyuncusu ({safe_actor}):</strong> Eğitim setinde kayıt bulunamadı.<br/>
                            <code>TargetEncoder</code> bu bilinmeyen kategori için eğitim seti taban puanı olan
                            <span style="color:#dfb7ff;"><strong>{global_mean:.2f}</strong></span>
                            (<code>global_mean_score</code>) değerini kullanır.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                budget_note = (
                    f"${p_budget:,.0f} (doğrudan sayısal girdi)"
                    if p_budget > 0
                    else f"0 girildi → SimpleImputer medyanı (${default_budget:,.0f})"
                )
                runtime_note = (
                    f"{p_runtime} dakika (doğrudan sayısal girdi)"
                    if p_runtime > 0
                    else f"0 girildi → SimpleImputer medyanı ({default_runtime} dk)"
                )
                st.markdown(
                    f"""
                    <div class="cm-factor-box" style="border-left-color: rgba(168,232,255,0.55);">
                        <strong>📊 Diğer Yapım Faktörleri:</strong><br/>
                        • <strong>Ana Tür:</strong> <code>{safe_genre}</code> (<code>OneHotEncoder</code> ile kodlandı)<br/>
                        • <strong>Bütçe:</strong> {budget_note}<br/>
                        • <strong>Süre:</strong> {runtime_note}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
