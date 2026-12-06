from io import BytesIO
from uuid import UUID

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

from backgrounder.citations import source_numbers_for_claims
from backgrounder.models import ResearchRun


def build_docx(run: ResearchRun) -> bytes:
    if run.backgrounder is None:
        raise ValueError("A completed backgrounder is required for document generation.")

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)

    title = document.add_heading(run.backgrounder.title, level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    metadata = document.add_paragraph()
    metadata.add_run(f"Subject: {run.backgrounder.subject}\n").bold = True
    metadata.add_run(f"Format: {run.output_format.value}\n")
    metadata.add_run(f"Research cutoff: {run.backgrounder.research_cutoff.isoformat()}")
    document.add_paragraph(
        "AI-assisted research draft — independent human editorial review required."
    )

    uncovered = [item for item in run.question_coverage if item.status != "covered"]
    if uncovered:
        document.add_paragraph(
            "Coverage warning: important assignment questions remain incomplete."
        ).runs[0].bold = True
        document.add_heading("Unanswered or partially answered assignment questions", level=1)
        for item in uncovered:
            document.add_paragraph(
                f"{item.status}: {item.question} {item.note}", style="List Bullet"
            )

    document.add_heading("Executive summary", level=1)

    def add_text(text: str, claim_ids: list[UUID]) -> None:
        document.add_paragraph(text)
        numbers = source_numbers_for_claims(claim_ids, run.claims, run.sources)
        if numbers:
            document.add_paragraph("Sources: " + ", ".join(f"[{number}]" for number in numbers))

    if run.backgrounder.summary_paragraphs:
        for paragraph in run.backgrounder.summary_paragraphs:
            add_text(paragraph.text, paragraph.claim_ids)
    else:
        add_text(run.backgrounder.executive_summary, run.backgrounder.executive_summary_claim_ids)

    for item in run.backgrounder.sections:
        document.add_heading(item.heading, level=1)
        if item.paragraphs:
            for paragraph in item.paragraphs:
                add_text(paragraph.text, paragraph.claim_ids)
        else:
            add_text(item.body, item.claim_ids)

    if run.backgrounder.limitations:
        document.add_heading("Research limitations", level=1)
        for limitation in run.backgrounder.limitations:
            document.add_paragraph(limitation, style="List Bullet")

    if run.question_coverage:
        document.add_heading("Assignment coverage (model assessment)", level=1)
        for item in run.question_coverage:
            document.add_paragraph(
                f"{item.status}: {item.question} {item.note}", style="List Bullet"
            )

    for heading, items in (
        ("Unanswered questions", run.research_gaps),
        ("Checks for the editor", run.review_notes),
    ):
        if items:
            document.add_heading(heading, level=1)
            for item in items:
                document.add_paragraph(item, style="List Bullet")

    if run.potential_conflicts:
        document.add_heading("Potential conflicts to investigate", level=1)
        for conflict in run.potential_conflicts:
            numbers = source_numbers_for_claims(conflict.claim_ids, run.claims, run.sources)
            document.add_paragraph(
                f"{conflict.description} Sources: "
                f"{', '.join(f'[{number}]' for number in numbers)}. "
                f"Follow-up: {conflict.follow_up}",
                style="List Bullet",
            )

    if run.corroboration_suggestions:
        document.add_heading("Possible corroboration to verify", level=1)
        document.add_paragraph("These are model suggestions, not proof of independent reporting.")
        for item in run.corroboration_suggestions:
            numbers = source_numbers_for_claims(item.claim_ids, run.claims, run.sources)
            document.add_paragraph(
                f"{item.note} Sources: {', '.join(f'[{number}]' for number in numbers)}.",
                style="List Bullet",
            )

    document.add_heading("Sources", level=1)
    for number, source in enumerate(run.sources, start=1):
        source_paragraph = document.add_paragraph()
        source_paragraph.add_run(f"[{number}] {source.result.title}. ").bold = True
        published = (
            source.result.published_at.isoformat()
            if source.result.published_at
            else "date unavailable"
        )
        source_paragraph.add_run(
            f"{source.result.publisher or 'Publisher unavailable'}; "
            f"published {published}; "
            f"retrieved {source.result.retrieved_at.date().isoformat()}."
        )
        source_paragraph.add_run(f"\n{source.result.canonical_url or source.result.url}")
        source_paragraph.paragraph_format.space_after = Pt(8)

    output = BytesIO()
    document.save(output)
    return output.getvalue()
