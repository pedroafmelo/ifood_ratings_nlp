# -*- coding: UTF-8 -*-
"""Simulation Page — Simula uma avaliação de cliente no iFood"""

import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st


STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500&display=swap');

* { font-family: 'Inter', sans-serif; }
h1, h2, h3, h4 { font-family: 'Syne', sans-serif !important; }

div[data-testid="stVerticalBlock"]:has(> div > .stHtml > .sim_card) {
    background: #12151c;
    border: 1px solid #1e2330;
    border-radius: 16px;
    padding: 1.5em 2em;
    margin-bottom: 1em;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}

div[data-testid="stVerticalBlock"]:has(> div > .stHtml > .sim_card_accent) {
    background: linear-gradient(135deg, #12151c 0%, #1a1f2e 100%);
    border: 1px solid #fba725;
    border-left: 4px solid #fba725;
    border-radius: 16px;
    padding: 1.5em 2em;
    margin-bottom: 1em;
    box-shadow: 0 4px 24px rgba(251,167,37,0.1);
}

div[data-testid="stMetric"] {
    background: #12151c;
    border: 1px solid #1e2330;
    padding: 1em 1.5em;
    border-radius: 12px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.2);
}

.tag-pill {
    display: inline-block;
    background: #1e2330;
    border: 1px solid #2a3045;
    color: #a0a8c0;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 13px;
    margin: 4px;
    cursor: pointer;
    transition: all 0.2s;
}

.tag-pill.selected {
    background: #fba725;
    border-color: #fba725;
    color: #0E1117;
    font-weight: 600;
}

.star-display {
    font-size: 2rem;
    letter-spacing: 4px;
}

.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #fba725;
    margin-bottom: 8px;
}

.success-banner {
    background: linear-gradient(135deg, #0d2818, #1a3a28);
    border: 1px solid #2d6a4f;
    border-left: 4px solid #52b788;
    border-radius: 12px;
    padding: 1.2em 1.8em;
    margin: 1em 0;
    color: #b7e4c7;
}

div[data-testid="stHorizontalBlock"] {
    padding-right: 10px !important;
}
</style>
"""

ORDER_TAGS = [
    "Comida Saborosa", "Boa aparência", "Boa embalagem",
    "Porção generosa", "Bem temperado", "Chegou quente",
    "Pedido incorreto", "Comida fria", "Má aparência",
    "Embalagem ruim", "Porção pequena", "Sem tempero"
]

LOGISTICS_TAGS = [
    "Entrega rápida", "Entregador educado", "Bem embalado para entrega",
    "Entrega atrasou", "Entregador grosseiro", "Pedido errado entregue",
    "Rastreamento preciso", "Comunicação boa"
]


class SimulationPage:
    """Página de simulação de avaliação de cliente"""

    def __init__(self, data_path: Path):
        self.data_path = data_path

    def __call__(self):
        self.render_style()
        self.render_page()

    def render_style(self):
        st.markdown(STYLE, unsafe_allow_html=True)

    def load_reviews(self) -> pd.DataFrame:
        path = self.data_path / "df_reviews.csv"
        if path.exists():
            return pd.read_csv(path)
        return pd.DataFrame(columns=[
            "order_id", "order_review_id", "logistics_review_id",
            "createdAt", "rating_order", "rating_logistics",
            "comment", "order_tags", "logistics_tags",
            "order_sentiment", "logistics_sentiment",
            "logistics_comment", "texto_final_order", "texto_final_logistics"
        ])

    def save_review(self, review: dict):
        df = self.load_reviews()
        new_row = pd.DataFrame([review])
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(self.data_path / "df_reviews.csv", index=False, encoding="utf-8")

    def build_sentiment(self, rating: int) -> str:
        return "positive" if rating == 5 else "negative"

    def build_texto_final(self, comment: str, tags: list) -> str:
        if comment and comment.strip():
            return comment.strip()
        if tags:
            return ", ".join(tags)
        return ""

    def render_star_selector(self, key: str, label: str) -> int:
        st.markdown(f'<p class="section-label">{label}</p>', unsafe_allow_html=True)
        rating = st.select_slider(
            " ",
            options=[1, 2, 3, 4, 5],
            value=5,
            key=key,
            format_func=lambda x: "⭐" * x
        )
        return rating

    def render_tag_selector(self, tags: list, key: str) -> list:
        selected = st.multiselect(
            "Selecione as tags",
            options=tags,
            key=key,
            label_visibility="collapsed"
        )
        return selected

    def render_page(self):

        st.markdown("## 🍔 Simulador de Avaliação")
        st.markdown("Simule como um cliente avaliaria um pedido na sua hamburgueria.")
        st.markdown("---")

        col1, col2 = st.columns([6, 4])

        with col1:

            # ── Avaliação do Pedido ──────────────────────────────────────
            with st.container():
                st.html("<span class='sim_card_accent'></span>")
                st.markdown("### 🧾 Avaliação do Pedido")

                rating_order = self.render_star_selector("rating_order", "Quantas estrelas para o pedido?")

                st.markdown('<p class="section-label">Comentário (opcional)</p>', unsafe_allow_html=True)
                comment = st.text_area(
                    " ",
                    placeholder="Ex: O hambúrguer estava incrível, mas a batata chegou fria...",
                    key="comment",
                    height=100,
                    label_visibility="collapsed"
                )

                st.markdown('<p class="section-label">Tags do Pedido</p>', unsafe_allow_html=True)
                order_tags = self.render_tag_selector(ORDER_TAGS, "order_tags")

            # ── Avaliação da Entrega ─────────────────────────────────────
            with st.container():
                st.html("<span class='sim_card'></span>")
                st.markdown("### 🛵 Avaliação da Entrega")

                rating_logistics = self.render_star_selector("rating_logistics", "Quantas estrelas para a entrega?")

                st.markdown('<p class="section-label">Tags da Entrega</p>', unsafe_allow_html=True)
                logistics_tags = self.render_tag_selector(LOGISTICS_TAGS, "logistics_tags")

        with col2:

            # ── Preview ──────────────────────────────────────────────────
            with st.container():
                st.html("<span class='sim_card'></span>")
                st.markdown("### 👁️ Preview")

                st.markdown(f'<p class="section-label">Pedido</p>', unsafe_allow_html=True)
                st.markdown(f'<span class="star-display">{"⭐" * rating_order}</span>', unsafe_allow_html=True)

                if comment:
                    st.caption(f'"{comment}"')

                if order_tags:
                    st.markdown(" ".join([f"`{t}`" for t in order_tags]))

                st.markdown("---")

                st.markdown(f'<p class="section-label">Entrega</p>', unsafe_allow_html=True)
                st.markdown(f'<span class="star-display">{"⭐" * rating_logistics}</span>', unsafe_allow_html=True)

                if logistics_tags:
                    st.markdown(" ".join([f"`{t}`" for t in logistics_tags]))

                st.markdown("---")

                order_sentiment   = self.build_sentiment(rating_order)
                logistics_sentiment = self.build_sentiment(rating_logistics)

                c1, c2 = st.columns(2)
                c1.metric("Sentimento Pedido",   "😊 Positivo" if order_sentiment == "positive" else "😞 Negativo")
                c2.metric("Sentimento Entrega",  "😊 Positivo" if logistics_sentiment == "positive" else "😞 Negativo")

            # ── Botão de Envio ────────────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("📨 Enviar Avaliação", use_container_width=True, type="primary"):

                review = {
                    "order_id"             : str(uuid.uuid4()),
                    "order_review_id"      : str(uuid.uuid4()),
                    "logistics_review_id"  : str(uuid.uuid4()),
                    "createdAt"            : datetime.now().isoformat(),
                    "rating_order"         : rating_order,
                    "rating_logistics"     : rating_logistics,
                    "comment"              : comment,
                    "order_tags"           : ", ".join(order_tags),
                    "logistics_tags"       : ", ".join(logistics_tags),
                    "order_sentiment"      : order_sentiment,
                    "logistics_sentiment"  : logistics_sentiment,
                    "logistics_comment"    : "",
                    "texto_final_order"    : self.build_texto_final(comment, order_tags),
                    "texto_final_logistics": self.build_texto_final("", logistics_tags),
                }

                self.save_review(review)

                # Dispara gancho para o chatbot se review negativa
                is_negative = order_sentiment == "negative" or logistics_sentiment == "negative"

                if is_negative:
                    st.session_state["pending_alert"] = review
                    st.markdown("""
                    <div class="success-banner">
                        ⚠️ <strong>Avaliação negativa registrada!</strong><br>
                        O dono será notificado via WhatsApp.
                    </div>
                    """, unsafe_allow_html=True)
                    from whatsapp import alert_negative_review
                    alert_negative_review(review)
                else:
                    st.markdown("""
                    <div class="success-banner">
                        ✅ <strong>Avaliação enviada com sucesso!</strong><br>
                        Obrigado pelo feedback.
                    </div>
                    """, unsafe_allow_html=True)

                st.balloons()