from uuid import UUID

from backgrounder.models import Backgrounder, Claim, Passage, SourceDocument


def evidence_for_claim(
    claim: Claim, sources: list[SourceDocument]
) -> list[tuple[int, SourceDocument, list[Passage]]]:
    wanted = set(claim.evidence_passage_ids)
    if not wanted:
        raise ValueError(f"Claim {claim.id} has no retrieved supporting passage.")
    seen: set[UUID] = set()
    evidence = []
    for number, source in enumerate(sources, start=1):
        passages = [passage for passage in source.passages if passage.id in wanted]
        for passage in passages:
            if passage.source_id != source.id or passage.id in seen:
                raise ValueError(f"Claim {claim.id} has ambiguous or invalid passage ownership.")
            seen.add(passage.id)
        if passages:
            evidence.append((number, source, passages))
    if seen != wanted:
        raise ValueError(f"Claim {claim.id} has no retrieved supporting passage for every link.")
    passages_by_id = {passage.id: passage for _, _, passages in evidence for passage in passages}
    for quote in claim.evidence_quotes:
        passage = passages_by_id.get(quote.passage_id)
        if passage is None or quote.text not in passage.text:
            raise ValueError(f"Claim {claim.id} has an invalid source quotation.")
    if claim.evidence_quotes and {quote.passage_id for quote in claim.evidence_quotes} != wanted:
        raise ValueError(f"Claim {claim.id} has a passage without a source quotation.")
    return evidence


def source_numbers_for_claims(
    claim_ids: list[UUID], claims: list[Claim], sources: list[SourceDocument]
) -> list[int]:
    claims_by_id = {claim.id: claim for claim in claims}
    numbers: set[int] = set()
    for claim_id in claim_ids:
        claim = claims_by_id.get(claim_id)
        if claim is None:
            raise ValueError(f"Unknown claim ID: {claim_id}")
        numbers.update(number for number, _, _ in evidence_for_claim(claim, sources))
    return sorted(numbers)


def cited_source_numbers(
    backgrounder: Backgrounder, claims: list[Claim], sources: list[SourceDocument]
) -> list[int]:
    claim_ids = (
        [
            claim_id
            for paragraph in backgrounder.summary_paragraphs
            for claim_id in paragraph.claim_ids
        ]
        if backgrounder.summary_paragraphs
        else list(backgrounder.executive_summary_claim_ids)
    )
    for section in backgrounder.sections:
        if section.paragraphs:
            claim_ids.extend(
                claim_id for paragraph in section.paragraphs for claim_id in paragraph.claim_ids
            )
        else:
            claim_ids.extend(section.claim_ids)
    return source_numbers_for_claims(claim_ids, claims, sources)
