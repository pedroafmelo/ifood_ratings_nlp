# -*- coding: UTF-8 -*-
"""WhatsApp alerting via Twilio + Gemini response drafting"""

import os
from dotenv import load_dotenv
import google.generativeai as genai
from twilio.rest import Client

load_dotenv()

TWILIO_SID   = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_FROM  = os.getenv("TWILIO_WHATSAPP_FROM")
OWNER_NUMBER = os.getenv("OWNER_WHATSAPP")
GEMINI_KEY   = os.getenv("GEMINI_API_KEY")

genai.configure(api_key=GEMINI_KEY)
gemini = genai.GenerativeModel("gemini-2.0-flash")
twilio = Client(TWILIO_SID, TWILIO_TOKEN)


def send_whatsapp(to: str, body: str):
    """Envia mensagem WhatsApp via Twilio"""
    twilio.messages.create(from_=TWILIO_FROM, to=to, body=body)


def alert_negative_review(review: dict):
    """
    Envia alerta ao dono quando review negativa chega.
    Salva o review em session para uso posterior.
    """
    rating    = review.get("rating_order", "?")
    comment   = review.get("comment", "")
    tags      = review.get("order_tags", "")
    review_id = review.get("order_review_id", "")

    texto_cliente = comment if comment else tags if tags else "Sem comentário"

    msg = (
        f"⚠️ *Review Negativa Recebida!*\n\n"
        f"⭐ Rating: {rating}/5\n"
        f"💬 Cliente disse: _{texto_cliente}_\n\n"
        f"Quer que eu redija uma resposta? Responda *sim* ou *não*.\n"
        f"_(ID: {review_id[:8]}...)_"
    )

    send_whatsapp(OWNER_NUMBER, msg)
    return review_id


def draft_response(review: dict) -> str:
    """Usa Gemini para redigir resposta personalizada à review"""

    rating  = review.get("rating_order", "?")
    comment = review.get("comment", "")
    tags    = review.get("order_tags", "")

    texto_cliente = comment if comment else tags if tags else "Sem comentário"

    prompt = (
        f"Você é o dono de uma hamburgueria chamada e recebeu a seguinte avaliação negativa no iFood:\n\n"
        f"Nota: {rating}/5\n"
        f"Comentário: {texto_cliente}\n\n"
        f"Redija uma resposta curta, empática e profissional para o cliente. "
        f"Peça desculpas se necessário, mostre que você se importa e convide o cliente a voltar. "
        f"Máximo 3 frases. Escreva em português brasileiro informal mas respeitoso."
    )

    response = gemini.generate_content(prompt)
    return response.text


def handle_owner_reply(incoming_msg: str, pending_review: dict) -> str:
    """
    Processa resposta do dono ao alerta.
    Retorna a resposta redigida ou mensagem de cancelamento.
    """
    msg = incoming_msg.strip().lower()

    if msg == "sim":
        draft = draft_response(pending_review)
        reply = (
            f"✍️ *Resposta sugerida:*\n\n"
            f"_{draft}_\n\n"
            f"Responda *aprovar* para usar essa resposta ou escreva sua versão."
        )
        return reply

    elif msg == "não" or msg == "nao":
        return "Ok! Review ignorada. Você será avisado na próxima avaliação negativa. 👍"

    elif msg == "aprovar":
        return "✅ Resposta aprovada! _(Em produção, seria postada automaticamente no iFood)_"

    else:
        # Dono escreveu sua própria resposta
        return f"✅ Sua resposta foi registrada:\n\n_{incoming_msg}_"