from datetime import date
from uuid import uuid4

import pytest
from pydantic import ValidationError

from backgrounder.models import Backgrounder, BackgrounderSection, Claim


def test_claim_rejects_unknown_verification_status() -> None:
    with pytest.raises(ValidationError):
        Claim(
            statement="An assertion",
            claim_type="fact",
            verification_status="probably true",
        )


def test_backgrounder_requires_evidence_linked_sections() -> None:
    claim_id = uuid4()
    section = BackgrounderSection(
        heading="History",
        body="Supported statement.",
        claim_ids=[claim_id],
    )
    document = Backgrounder(
        title="Example",
        subject="Example subject",
        research_cutoff=date(2026, 1, 1),
        executive_summary="Summary.",
        sections=[section],
    )

    assert document.sections[0].claim_ids == [claim_id]
    with pytest.raises(ValidationError):
        Backgrounder(
            title="Empty",
            subject="Example",
            research_cutoff=date(2026, 1, 1),
            executive_summary="Summary.",
            sections=[],
        )
