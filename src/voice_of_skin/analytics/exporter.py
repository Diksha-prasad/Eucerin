"""
Utility exporters for CSV + PDF artifacts.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from voice_of_skin.analytics.concept_cards import ConceptCard


def export_concept_cards_csv(cards: Iterable[ConceptCard], path: Path) -> Path:
    df = pd.DataFrame(
        [
            {
                "topic_id": card.topic_id,
                "headline": card.headline,
                "innovation_score": card.innovation_score,
                "need": card.need,
                "insight": card.insight,
                "proto_formula": card.proto_formula,
                "comms_angles": "; ".join(card.comms_angles),
                "quotes": "; ".join(card.representative_quotes),
            }
            for card in cards
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def export_concept_cards_pdf(cards: Iterable[ConceptCard], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(path), pagesize=letter)
    width, height = letter
    for card in cards:
        pdf.setFont("Helvetica-Bold", 14)
        pdf.drawString(40, height - 60, f"{card.headline} - Score {card.innovation_score}")
        pdf.setFont("Helvetica", 10)
        y = height - 90
        for label, value in [
            ("Need", card.need),
            ("Insight", card.insight),
            ("Proto Formula", card.proto_formula),
            ("Comms Angles", "; ".join(card.comms_angles)),
        ]:
            pdf.drawString(40, y, f"{label}: {value}")
            y -= 20
        pdf.drawString(40, y, "Quotes:")
        y -= 16
        for quote in card.representative_quotes:
            pdf.drawString(50, y, f"- {quote[:100]}{'...' if len(quote) > 100 else ''}")
            y -= 14
            if y < 80:
                pdf.showPage()
                y = height - 80
        pdf.showPage()
    pdf.save()
    return path
