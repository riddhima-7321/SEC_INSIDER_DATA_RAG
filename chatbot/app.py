"""
chatbot/app.py
──────────────
Gradio 6.x compatible chatbot with RAG and pygwalker chart support.
"""

from __future__ import annotations

import re
from typing import Any

import gradio as gr
from rich.console import Console

from charts.chart_builder import build_chart_html
from rag.retriever import Retriever

console = Console()

_CHART_PATTERNS = re.compile(
    r"\b(chart|graph|plot|visuali|show me|display|bar|pie|histogram)\b",
    re.IGNORECASE,
)

_CHART_TYPE_MAP = {
    "sentiment": "sentiment",
    "tweet":     "tweets",
    "twitter":   "tweets",
    "sec":       "sec",
    "insider":   "sec",
    "trade":     "sec",
    "dollar":    "sec",
    "combined":  "combined",
}


def _detect_chart_type(message: str) -> str:
    lower = message.lower()
    for keyword, ctype in _CHART_TYPE_MAP.items():
        if keyword in lower:
            return ctype
    return "sec"


def _wants_chart(message: str) -> bool:
    return bool(_CHART_PATTERNS.search(message))


def launch_chatbot(
    retriever: Retriever,
    transactions: list[dict[str, Any]],
    tweets_by_ticker: dict[str, list[dict[str, Any]]],
    sentiment_result: dict[str, Any],
    share: bool = False,
) -> None:

    def respond(
        message: str,
        history: list[dict],        # Gradio 6 uses list of {"role":..,"content":..}
        state_history: list[dict],
    ) -> tuple[list[dict], str, list[dict]]:

        chart_html = ""

        if _wants_chart(message):
            chart_type = _detect_chart_type(message)
            console.log(f"Chart requested: [bold]{chart_type}[/bold]")
            chart_html = build_chart_html(
                chart_type, transactions, tweets_by_ticker, sentiment_result
            )
            answer = (
                f"Here is the **{chart_type}** chart. "
                "You can interact with it in the panel on the right — "
                "drag fields, switch chart types, and filter directly in the widget."
            )
        else:
            answer, _ = retriever.answer(
                query=message,
                chat_history=state_history,
            )

        # Gradio 6 messages format: list of {"role": "user"|"assistant", "content": str}
        history = history + [
            {"role": "user",      "content": message},
            {"role": "assistant", "content": answer},
        ]
        state_history = state_history + [
            {"role": "user",      "content": message},
            {"role": "assistant", "content": answer},
        ]

        return history, chart_html, state_history

    def clear_all() -> tuple[list, str, list]:
        return [], "", []

    with gr.Blocks(title="Hermes Insider Trading Intelligence") as demo:
        gr.Markdown(
            """
            # 📈 Hermes Insider Trading Intelligence Chatbot
            Ask questions about **SEC insider trades** and **X/Twitter sentiment**
            from the dataset fetched today. Ask for a *chart* to get an interactive visualisation.

            > Answers are strictly limited to the fetched dataset.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 💬 Chat")
                chatbot = gr.Chatbot(
                    height=480,
                    label="Conversation",
                    type="messages",   # Gradio 6 requires this
                )
                msg_input = gr.Textbox(
                    placeholder="Ask about insider trades, sentiments, or type 'show me a chart'…",
                    label="Your question",
                    lines=2,
                )
                with gr.Row():
                    submit_btn = gr.Button("Send", variant="primary")
                    clear_btn  = gr.Button("Clear", variant="secondary")

            with gr.Column(scale=1):
                gr.Markdown("### 📊 Chart (pygwalker)")
                chart_panel = gr.HTML(label="Interactive Chart")

        gr.Examples(
            examples=[
                "What were the biggest insider trades in the last 24 hours?",
                "Who sold the most shares and in which company?",
                "What is the sentiment on the top tickers from Twitter?",
                "Which ticker has the most positive sentiment?",
                "Show me a chart of insider trade dollar values",
                "Show me a sentiment chart by ticker",
                "Display the tweet engagement chart",
            ],
            inputs=msg_input,
        )

        state = gr.State([])

        submit_btn.click(
            fn=respond,
            inputs=[msg_input, chatbot, state],
            outputs=[chatbot, chart_panel, state],
        ).then(fn=lambda: "", inputs=None, outputs=msg_input)

        msg_input.submit(
            fn=respond,
            inputs=[msg_input, chatbot, state],
            outputs=[chatbot, chart_panel, state],
        ).then(fn=lambda: "", inputs=None, outputs=msg_input)

        clear_btn.click(
            fn=clear_all,
            inputs=None,
            outputs=[chatbot, chart_panel, state],
        )

    console.rule("[bold green]Launching Gradio Chatbot[/bold green]")
    demo.launch(
        share=share,
        show_error=True,
        theme=gr.themes.Soft(),   # moved here from Blocks() for Gradio 6
    )