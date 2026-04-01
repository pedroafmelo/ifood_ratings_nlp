# -*- coding: UTF-8 -*-
"""Dashboard Page — Análise de Reviews com NLP"""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image


STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500&display=swap');

* { font-family: 'Inter', sans-serif; }
h1, h2, h3, h4 { font-family: 'Syne', sans-serif !important; }

div[data-testid="stMetric"] {
    background: #12151c;
    border: 1px solid #1e2330;
    padding: 1em 1.5em;
    border-radius: 12px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.2);
}

div[data-testid="stVerticalBlock"]:has(> div > .stHtml > .dash_card) {
    background: #12151c;
    border: 1px solid #1e2330;
    border-radius: 16px;
    padding: 1.5em 2em;
    margin-bottom: 1em;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}

div[data-testid="stVerticalBlock"]:has(> div > .stHtml > .dash_card_accent) {
    background: #12151c;
    border: 1px solid #1e2330;
    border-left: 4px solid #fba725;
    border-radius: 16px;
    padding: 1.5em 2em;
    margin-bottom: 1em;
    box-shadow: 0 4px 24px rgba(251,167,37,0.08);
}

div[data-testid="stHorizontalBlock"] { padding-right: 10px !important; }

.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #fba725;
    margin-bottom: 8px;
}
</style>
"""

PLOTLY_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#a0a8c0", family="Inter"),
    colorway=["#fba725", "#52b788", "#e07a5f", "#3d405b", "#81b29a"],
)


class DashboardPage:
    """Página de dashboard de análise de reviews"""

    def __init__(self, data_path: Path, models_path: Path):
        self.data_path   = data_path
        self.models_path = models_path

    def __call__(self):
        st.markdown(STYLE, unsafe_allow_html=True)
        self.render_page()

    # ── Data ──────────────────────────────────────────────────────────────────

    @st.cache_data(show_spinner=False)
    def load_data(_self) -> pd.DataFrame:
        path = _self.data_path / "reviews_spacy.csv"
        if not path.exists():
            st.warning("Dataset não encontrado. Execute o pipeline primeiro.")
            return pd.DataFrame()
        return pd.read_csv(path)

    def apply_filters(self, df: pd.DataFrame, source: str, sentiments: list, ratings: list) -> pd.DataFrame:
        prefix = "order" if source == "Pedido" else "logistics"
        sentiment_col = f"{prefix}_sentiment"
        rating_col    = f"rating_{prefix}"

        if sentiment_col in df.columns:
            df = df[df[sentiment_col].isin(sentiments)]
        if rating_col in df.columns and ratings:
            df = df[df[rating_col].isin(ratings)]
        return df, prefix

    # ── Helpers de Parsing ────────────────────────────────────────────────────

    def explode_col(self, df: pd.DataFrame, col: str, top_k: int = 15) -> pd.DataFrame:
        if col not in df.columns:
            return pd.DataFrame(columns=["item", "count"])
        series = (
            df[col].dropna()
            .astype(str)           # <- garante string antes do .str
            .str.split(", ")
            .explode()
            .str.strip()
            .loc[lambda s: (s != "") & (s != "nan")]
        )
        counts = series.value_counts().head(top_k).reset_index()
        counts.columns = ["item", "count"]
        return counts

    # ── Charts ────────────────────────────────────────────────────────────────

    def bar_chart(self, data: pd.DataFrame, x: str, y: str, title: str, color: str = "#fba725") -> go.Figure:
        fig = px.bar(
            data, x=x, y=y, title=title,
            color_discrete_sequence=[color],
            template="plotly_dark"
        )
        fig.update_layout(**PLOTLY_THEME, title_font=dict(family="Syne", size=16))
        fig.update_traces(marker_line_width=0)
        return fig

    def rating_dist_chart(self, df: pd.DataFrame, rating_col: str, title: str) -> go.Figure:
        counts = df[rating_col].value_counts().sort_index().reset_index()
        counts.columns = ["rating", "count"]
        colors = {1: "#e07a5f", 2: "#f2cc8f", 3: "#f4e04d", 4: "#81b29a", 5: "#52b788"}
        fig = px.bar(
            counts, x="rating", y="count", title=title,
            color="rating", color_discrete_map=colors,
            template="plotly_dark"
        )
        fig.update_layout(**PLOTLY_THEME, title_font=dict(family="Syne", size=16), showlegend=False)
        return fig

    def sentiment_pie(self, df: pd.DataFrame, col: str, title: str) -> go.Figure:
        counts = df[col].value_counts().reset_index()
        counts.columns = ["sentiment", "count"]
        fig = px.pie(
            counts, names="sentiment", values="count", title=title,
            color="sentiment",
            color_discrete_map={"positive": "#52b788", "negative": "#e07a5f", "neutral": "#f4e04d"},
            template="plotly_dark",
            hole=0.45
        )
        fig.update_layout(**PLOTLY_THEME, title_font=dict(family="Syne", size=16))
        return fig

    def timeline_chart(self, df: pd.DataFrame, rating_col: str) -> go.Figure:
        if "createdAt" not in df.columns:
            return go.Figure()
        temp = df[["createdAt", rating_col]].copy()
        temp["createdAt"] = pd.to_datetime(temp["createdAt"], errors="coerce")
        temp = temp.dropna()
        temp["month"] = temp["createdAt"].dt.to_period("M").astype(str)
        agg = temp.groupby("month")[rating_col].mean().reset_index()
        fig = px.line(
            agg, x="month", y=rating_col,
            title="Evolução do Rating Médio ao Longo do Tempo",
            template="plotly_dark",
            markers=True
        )
        fig.update_traces(line_color="#fba725", marker_color="#fba725")
        fig.update_layout(**PLOTLY_THEME, title_font=dict(family="Syne", size=16))
        return fig

    def heatmap_hour(self, df: pd.DataFrame, rating_col: str) -> go.Figure:
        if "createdAt" not in df.columns:
            return go.Figure()
        temp = df[["createdAt", rating_col]].copy()
        temp["createdAt"] = pd.to_datetime(temp["createdAt"], errors="coerce")
        temp = temp.dropna()
        temp["hour"]    = temp["createdAt"].dt.hour
        temp["weekday"] = temp["createdAt"].dt.day_name()
        pivot = temp.pivot_table(index="weekday", columns="hour", values=rating_col, aggfunc="mean")
        order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        pivot = pivot.reindex([d for d in order if d in pivot.index])
        fig = px.imshow(
            pivot, title="Rating Médio por Dia e Hora",
            color_continuous_scale=["#e07a5f", "#f4e04d", "#52b788"],
            template="plotly_dark", aspect="auto"
        )
        fig.update_layout(**PLOTLY_THEME, title_font=dict(family="Syne", size=16))
        return fig

    # ── Tabs ──────────────────────────────────────────────────────────────────

    def tab_nlp(self, df: pd.DataFrame, prefix: str):
        """Aba de análise NLP — noun chunks, POS, entidades"""

        noun_col = f"{prefix}_top_noun_chunks"
        pos_col  = f"{prefix}_top_pos"
        ent_col  = f"{prefix}_other_ents"

        c1, c2 = st.columns(2)

        with c1:
            with st.container():
                st.html("<span class='dash_card_accent'></span>")
                st.markdown('<p class="section-label">Top Noun Chunks</p>', unsafe_allow_html=True)
                chunks = self.explode_col(df, noun_col, top_k=12)
                if not chunks.empty:
                    fig = self.bar_chart(chunks, "count", "item", "Expressões mais mencionadas")
                    fig.update_layout(height=420)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Sem dados de noun chunks.")

        with c2:
            with st.container():
                st.html("<span class='dash_card'></span>")
                st.markdown('<p class="section-label">Distribuição POS Tags</p>', unsafe_allow_html=True)
                pos = self.explode_col(df, pos_col, top_k=10)
                if not pos.empty:
                    fig = px.pie(pos, names="item", values="count",
                                 title="Classes Gramaticais",
                                 color_discrete_sequence=["#fba725","#52b788","#e07a5f","#3d405b","#81b29a","#f4e04d"],
                                 template="plotly_dark", hole=0.3)
                    fig.update_layout(**PLOTLY_THEME, title_font=dict(family="Syne", size=16), height=420)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Sem dados de POS tags.")

        with st.container():
            st.html("<span class='dash_card'></span>")
            st.markdown('<p class="section-label">Entidades Reconhecidas</p>', unsafe_allow_html=True)
            ents = self.explode_col(df, ent_col, top_k=15)
            if not ents.empty:
                fig = self.bar_chart(ents, "count", "item", "Entidades mais citadas", color="#52b788")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Nenhuma entidade encontrada nos textos filtrados.")

    def tab_overview(self, df: pd.DataFrame, prefix: str):
        """Aba de visão geral — distribuição de ratings e sentimentos"""

        rating_col    = f"rating_{prefix}"
        sentiment_col = f"{prefix}_sentiment"

        total    = len(df)
        avg_rate = df[rating_col].mean() if rating_col in df.columns else 0
        pct_pos  = (df[sentiment_col] == "positive").mean() * 100 if sentiment_col in df.columns else 0
        pct_neg  = (df[sentiment_col] == "negative").mean() * 100 if sentiment_col in df.columns else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total de Reviews", f"{total:,}".replace(",", "."))
        c2.metric("Rating Médio", f"{avg_rate:.2f} ⭐")
        c3.metric("% Positivas", f"{pct_pos:.1f}%")
        c4.metric("% Negativas", f"{pct_neg:.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)

        c1, c2 = st.columns(2)

        with c1:
            with st.container():
                st.html("<span class='dash_card_accent'></span>")
                if rating_col in df.columns:
                    fig = self.rating_dist_chart(df, rating_col, "Distribuição de Ratings")
                    st.plotly_chart(fig, use_container_width=True)

        with c2:
            with st.container():
                st.html("<span class='dash_card'></span>")
                if sentiment_col in df.columns:
                    fig = self.sentiment_pie(df, sentiment_col, "Distribuição de Sentimentos")
                    st.plotly_chart(fig, use_container_width=True)

        with st.container():
            st.html("<span class='dash_card'></span>")
            fig = self.timeline_chart(df, rating_col)
            st.plotly_chart(fig, use_container_width=True)

        with st.container():
            st.html("<span class='dash_card'></span>")
            fig = self.heatmap_hour(df, rating_col)
            st.plotly_chart(fig, use_container_width=True)

    def tab_model(self):
        """Aba de performance dos modelos"""

        st.markdown("### 🤖 Performance dos Modelos de Sentimentos")
        st.markdown("Comparação entre **TF-IDF + Logística** e **BERTimbau + Logística**")
        st.markdown("---")

        for prefix in ["order", "logistics"]:
            st.markdown(f"#### {'📦 Pedido' if prefix == 'order' else '🛵 Entrega'}")
            c1, c2 = st.columns(2)

            for col, model_type, label in [
                (c1, "tfidf", "TF-IDF + Logística"),
                (c2, "bert",  "BERTimbau + Logística"),
            ]:
                with col:
                    with st.container():
                        st.html("<span class='dash_card'></span>")
                        st.markdown(f'<p class="section-label">{label}</p>', unsafe_allow_html=True)

                        # Métricas JSON
                        metrics_path = self.models_path / f"{prefix}_{model_type}_metrics.json"
                        if metrics_path.exists():
                            with open(metrics_path, encoding="utf-8") as f:
                                metrics = json.load(f)

                            acc = metrics.get("accuracy", 0)
                            pos = metrics.get("positive", {})
                            neg = metrics.get("negative", {})

                            m1, m2, m3 = st.columns(3)
                            m1.metric("Acurácia",  f"{acc:.2%}")
                            m2.metric("F1 Positivo", f"{pos.get('f1-score', 0):.2%}")
                            m3.metric("F1 Negativo", f"{neg.get('f1-score', 0):.2%}")
                        else:
                            st.info("Métricas não encontradas. Execute o treino.")

                        # Matriz de confusão
                        img_path = self.models_path / f"{prefix}_{model_type}_confusion_matrix.png"
                        if img_path.exists():
                            img = Image.open(img_path)
                            st.image(img, use_container_width=True)
                        else:
                            st.info("Matriz de confusão não encontrada.")

            st.markdown("---")

    # ── Render ────────────────────────────────────────────────────────────────

    def render_page(self):

        st.markdown("## 📊 Dashboard de Avaliações")

        df = self.load_data()
        if df.empty:
            return

        # ── Filtros globais ──────────────────────────────────────────────────
        with st.container():
            st.html("<span class='dash_card'></span>")
            st.markdown('<p class="section-label">Filtros</p>', unsafe_allow_html=True)

            fc1, fc2, fc3 = st.columns(3)

            source = fc1.selectbox("Tipo de Avaliação", ["Pedido", "Entrega"], key="dash_source")

            all_sentiments = ["positive", "negative"]
            sentiments = fc2.multiselect("Sentimento", all_sentiments, default=all_sentiments, key="dash_sent")

            prefix_tmp = "order" if source == "Pedido" else "logistics"
            rating_col_tmp = f"rating_{prefix_tmp}"
            all_ratings = sorted(df[rating_col_tmp].dropna().unique().tolist()) if rating_col_tmp in df.columns else [1,2,3,4,5]
            ratings = fc3.multiselect("Rating (estrelas)", all_ratings, default=all_ratings, key="dash_rating")

        df_filtered, prefix = self.apply_filters(df, source, sentiments, ratings)

        st.markdown(f"**{len(df_filtered):,}** reviews após filtros".replace(",", "."))
        st.markdown("<br>", unsafe_allow_html=True)

        # ── Tabs ─────────────────────────────────────────────────────────────
        tab1, tab2, tab3 = st.tabs(["📈 Visão Geral", "🔤 Análise NLP", "🤖 Modelos"])

        with tab1:
            self.tab_overview(df_filtered, prefix)

        with tab2:
            self.tab_nlp(df_filtered, prefix)

        with tab3:
            self.tab_model()