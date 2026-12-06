import ast
import asyncio
import json
from io import BytesIO
from threading import Barrier, Event
from uuid import uuid4

import pytest
from docx import Document
from pydantic import HttpUrl

from backgrounder.citations import source_numbers_for_claims
from backgrounder.config import Settings
from backgrounder.documents import build_docx
from backgrounder.models import (
    BackgrounderFormat,
    Claim,
    ConversationMemory,
    EvidenceParagraph,
    EvidenceQuote,
    Passage,
    QuestionCoverage,
    ResearchPlan,
    ResearchSpecification,
    RetrievalIssue,
    SearchResult,
    SourceDocument,
)
from backgrounder.source_policy import source_host_category
from backgrounder.workflow import (
    ClaimExtraction,
    ClaimExtractionResult,
    ClarificationCheck,
    ConflictAssessment,
    ConflictAssessmentResult,
    CorroborationCandidate,
    CorroborationReview,
    CoverageAssessment,
    CoverageReview,
    CrossSourceConflict,
    CrossSourceReview,
    DraftParagraph,
    DraftSection,
    DraftSummary,
    EditorialOutline,
    EditorialReview,
    IdentifiedSubject,
    NarrativeAssessment,
    NarrativeParagraph,
    NarrativeReview,
    NarrativeRewrite,
    OutlineSection,
    QuoteSelection,
    ResearchDraftError,
    ResearchGaps,
    ResearchWorkflow,
    SourceAudit,
    SourceClassification,
    VerificationAssessment,
    VerificationAssessmentResult,
    clarification_question,
    diverse_sources,
    event_period_key,
    identify_research_subject,
    numeric_evidence_issues,
    paragraph_event_key,
    select_question_passages,
    source_quote_segments,
)


def make_source(number):
    source_id = uuid4()
    result = SearchResult(
        title=f"Source {number}",
        url=f"https://example{number}.com/report",
        provider="test",
        query="test",
    )
    return SourceDocument(
        id=source_id,
        result=result,
        passages=[Passage(source_id=source_id, text=f"Event {number}.", content_hash=str(number))],
        authority_status="eligible",
        authority_reason="Approved fixture source.",
    )


class FakeLLM:
    def __init__(
        self,
        sources,
        *,
        flag_review=False,
        missing_summary=False,
        fix_on_revision=False,
        coverage_needs_revision=False,
    ):
        self.sources = sources
        self.flag_review = flag_review
        self.missing_summary = missing_summary
        self.fix_on_revision = fix_on_revision
        self.review_calls = 0
        self.coverage_calls = 0
        self.coverage_needs_revision = coverage_needs_revision
        self.claim_count = 0
        self.gap_calls = 0
        self.prompts = {}

    def structured(self, instructions, prompt, model_type):
        self.prompts.setdefault(model_type, []).append(prompt)
        if model_type is ResearchSpecification:
            return ResearchSpecification(
                subject="Example",
                subject_category="event",
                entity_identity="Example",
                objectives=["Context"],
                research_domains=["History"],
            )
        if model_type is ResearchPlan:
            return ResearchPlan(
                research_questions=["When?"],
                question_queries=[
                    {"question_number": 1, "query": "Example When? primary official record"}
                ],
            )
        if model_type is ClaimExtractionResult:
            source = next(source for source in self.sources if source.result.title in prompt)
            return ClaimExtractionResult(
                claims=[
                    ClaimExtraction(
                        statement=source.passages[0].text,
                        claim_type="fact",
                        attribution="Example" if "\nSource type: official\n" in prompt else None,
                        question_number=0 if "Assignment questions: []" in prompt else 1,
                        evidence_passage_numbers=[1],
                        evidence_quotes=[QuoteSelection(passage_number=1, segment_numbers=[1])],
                    )
                ]
            )
        if model_type is VerificationAssessmentResult:
            claims = ast.literal_eval(prompt)
            numbers = [claim["number"] for claim in claims]
            self.claim_count += len(numbers)
            return VerificationAssessmentResult(
                assessments=[
                    VerificationAssessment(
                        claim_number=number,
                        verification_status="supported",
                        note="The source states this.",
                    )
                    for number in numbers
                ]
            )
        if model_type is SourceAudit:
            source_count = len(ast.literal_eval(prompt.split("Sources: ", 1)[1]))
            return SourceAudit(
                sources=[
                    SourceClassification(
                        source_number=number,
                        source_type="official" if number == 1 else "independent_reporting",
                        note="Classified from publisher and host metadata.",
                        eligible=True,
                        authority_reason="Identifiable publisher and relevant evidence.",
                    )
                    for number in range(1, source_count + 1)
                ]
            )
        if model_type is ResearchGaps:
            self.gap_calls += 1
            return ResearchGaps(
                unanswered_questions=["Need independent confirmation"],
                targeted_queries=["follow-up"] if self.gap_calls == 1 else [],
            )
        if model_type is EditorialOutline:
            return EditorialOutline(
                sections=[
                    OutlineSection(
                        heading="Events",
                        purpose="History",
                        claim_numbers=list(range(1, self.claim_count + 1)),
                    )
                ]
            )
        if model_type is CrossSourceReview:
            return CrossSourceReview(
                potential_conflicts=[
                    CrossSourceConflict(
                        description="Accounts differ.",
                        claim_numbers=list(range(1, self.claim_count + 1)),
                        follow_up="Check the original records.",
                    )
                ]
            )
        if model_type is ConflictAssessmentResult:
            return ConflictAssessmentResult(
                assessments=[
                    ConflictAssessment(
                        conflict_number=candidate["number"],
                        incompatible_as_stated=True,
                        description_supported=True,
                        note="Claims require further review.",
                    )
                    for candidate in ast.literal_eval(prompt)
                ]
            )
        if model_type is CorroborationReview:
            return CorroborationReview(candidates=[])
        if model_type is DraftSection:
            return DraftSection(
                heading="Events",
                paragraphs=[DraftParagraph(claim_numbers=[2])],
            )
        if model_type is DraftSummary:
            return DraftSummary(
                paragraphs=[DraftParagraph(claim_numbers=[999] if self.missing_summary else [2])],
                limitations=[],
            )
        if model_type is NarrativeRewrite:
            return NarrativeRewrite(
                paragraphs=[
                    NarrativeParagraph(paragraph_number=item["number"], text=item["original_text"])
                    for item in ast.literal_eval(prompt)
                ]
            )
        if model_type is NarrativeReview:
            return NarrativeReview(
                assessments=[
                    NarrativeAssessment(
                        paragraph_number=item["number"],
                        supported_and_complete=True,
                        note="Compared with the linked evidence.",
                    )
                    for item in ast.literal_eval(prompt)
                ]
            )
        if model_type is EditorialReview:
            self.review_calls += 1
            return EditorialReview(
                unsupported_or_misrepresented=(
                    ["Unsupported date"]
                    if self.flag_review and (not self.fix_on_revision or self.review_calls == 1)
                    else []
                ),
                notes_for_editor=["Check dates"],
            )
        if model_type is CoverageReview:
            self.coverage_calls += 1
            return CoverageReview(
                assessments=[
                    CoverageAssessment(
                        question_number=1,
                        status=(
                            "partial"
                            if self.coverage_needs_revision and self.coverage_calls == 1
                            else "covered"
                        ),
                        note="Check additional detail.",
                        paragraph_numbers=[1],
                    )
                ]
            )
        if model_type is ConversationMemory:
            return ConversationMemory(summary="Example")
        raise AssertionError(f"Unexpected model: {model_type}")


class FakeProviders:
    def __init__(self, sources):
        self.sources = sources
        self.queries = []

    def search(self, queries, max_results_per_provider, domains=None):
        self.queries.append(queries)
        if queries[0].endswith("When? primary official record"):
            return [self.sources[0].result], {"provider: initial": "unavailable"}
        return [
            source.result.model_copy(update={"query": "follow-up"}) for source in self.sources
        ], {}


class FakeRetriever:
    def __init__(self, sources):
        self.sources = sources

    def retrieve(self, result):
        return next(source for source in self.sources if source.result.id == result.id)


def setup_workflow(monkeypatch, **llm_options):
    sources = [make_source(1), make_source(2)]
    llm = FakeLLM(sources, **llm_options)
    monkeypatch.setattr("backgrounder.workflow.GPT4oMini", lambda settings: llm)
    monkeypatch.setattr("backgrounder.workflow.enabled_providers", lambda settings, llm: [])
    workflow = ResearchWorkflow(
        Settings(
            _env_file=None,
            max_additional_sources=1,
            trusted_source_domains=[f"example{number}.com" for number in range(1, 51)],
        )
    )
    workflow._providers = FakeProviders(sources)
    workflow._retriever = FakeRetriever(sources)
    return workflow, llm


def test_clarification_check_retries_empty_questions(monkeypatch):
    prompts = []

    class Clarifier:
        def structured(self, instructions, prompt, model_type):
            assert model_type is ClarificationCheck
            prompts.append(prompt)
            return ClarificationCheck(question="  " if len(prompts) == 1 else "Which McCain?")

    monkeypatch.setattr("backgrounder.workflow.GPT4oMini", lambda settings: Clarifier())
    question = clarification_question(
        Settings(_env_file=None), "McCain", "details", conversation_memory="Earlier context"
    )
    assert question == "Which McCain?"
    assert "Earlier context" in prompts[0]
    assert "non-empty" in prompts[1]


def test_subject_identification_uses_request_and_answers_and_retries_empty(monkeypatch):
    prompts = []

    class Identifier:
        def structured(self, instructions, prompt, model_type):
            assert model_type is IdentifiedSubject
            prompts.append(prompt)
            return IdentifiedSubject(subject="  " if len(prompts) == 1 else "  Nike  ")

    monkeypatch.setattr("backgrounder.workflow.GPT4oMini", lambda settings: Identifier())
    subject = identify_research_subject(Settings(_env_file=None), "Create a backgrounder", ["Nike"])
    assert subject == "Nike"
    assert "Create a backgrounder" in prompts[0]
    assert "- Nike" in prompts[0]
    assert "non-empty" in prompts[1]


def test_subject_identification_does_not_guess_when_the_subject_is_missing(monkeypatch):
    class Identifier:
        def structured(self, instructions, prompt, model_type):
            return IdentifiedSubject(subject=None)

    monkeypatch.setattr("backgrounder.workflow.GPT4oMini", lambda settings: Identifier())
    assert identify_research_subject(Settings(_env_file=None), "Create a backgrounder", []) is None


def test_subject_identification_surfaces_repeated_empty_response(monkeypatch):
    class Identifier:
        def structured(self, instructions, prompt, model_type):
            return IdentifiedSubject(subject=" ")

    monkeypatch.setattr("backgrounder.workflow.GPT4oMini", lambda settings: Identifier())
    with pytest.raises(ValueError, match="empty subject"):
        identify_research_subject(Settings(_env_file=None), "Create a backgrounder", [])


def test_workflow_researches_gaps_and_exports_evidence(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    stages = []
    run = workflow.run(
        "Example",
        "Explain the events",
        output_format=BackgrounderFormat.TIMELINE,
        on_stage=stages.append,
    )
    assert stages == [
        "understand_assignment",
        "build_research_plan",
        "discover_sources",
        "retrieve_sources",
        "extract_claims",
        "verify_claims",
        "identify_gaps",
        "fill_gaps",
        "reassess_gaps",
        "compare_sources",
        "identify_corroboration",
        "create_outline",
        "write_backgrounder",
        "review_backgrounder",
        "assess_coverage",
    ]
    assert workflow._providers.queries == [
        ["Example When? primary official record"],
        ["follow-up"],
        ["Example Need independent confirmation"],
    ]
    assert len(run.sources) == 2
    assert len(run.claims) == 2
    assert run.output_format == BackgrounderFormat.TIMELINE
    assert "Timeline" in llm.prompts[EditorialOutline][0]
    assert "Timeline" in llm.prompts[DraftSection][0]
    assert run.research_gaps == ["Need independent confirmation"]
    assert any("search requests failed" in item for item in run.backgrounder.limitations)
    assert source_numbers_for_claims(
        run.backgrounder.sections[0].claim_ids, run.claims, run.sources
    ) == [2]
    document = Document(BytesIO(build_docx(run)))
    content = [paragraph.text for paragraph in document.paragraphs]
    assert "Event 1. [1]" not in content
    assert "Event 2. [2]" in content
    assert "Source register" in content
    rendered = "\n".join(content)
    assert "Need independent confirmation" not in rendered
    assert "Check dates" not in rendered
    assert "Check additional detail." not in rendered
    assert "Accounts differ." not in rendered
    assert "Check the original records." not in rendered


def test_invalid_summary_uses_reviewed_section_openings(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch, missing_summary=True)
    run = workflow.run("Example", "Explain")
    assert run.backgrounder is not None
    assert run.backgrounder.executive_summary == run.backgrounder.sections[0].paragraphs[0].text
    assert run.backgrounder.executive_summary_claim_ids == run.backgrounder.sections[0].claim_ids
    assert any("section openings" in item for item in run.backgrounder.limitations)
    assert llm.review_calls == 1
    assert source_numbers_for_claims(
        run.backgrounder.executive_summary_claim_ids, run.claims, run.sources
    )


def test_citation_requires_real_passage():
    source = make_source(1)
    claim = Claim(statement="Unsupported", claim_type="fact", evidence_passage_ids=[uuid4()])
    with pytest.raises(ValueError, match="no retrieved supporting passage"):
        source_numbers_for_claims([claim.id], [claim], [source])


def test_editor_feedback_revises_draft_once(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch, flag_review=True, fix_on_revision=True)
    stages = []
    run = workflow.run("Example", "Explain", on_stage=stages.append)
    assert run.backgrounder is not None
    assert stages.count("write_backgrounder") == 2
    assert stages.count("review_backgrounder") == 2
    assert "Unsupported date" in llm.prompts[DraftSection][1]


def test_editor_allows_two_revisions_then_stops_on_persistent_issues(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch, flag_review=True)
    run = workflow.run("Example", "Explain", conversation_memory="Existing memory")
    assert run.backgrounder is None
    assert "after two revisions" in run.draft_failure
    assert run.review_issues == ["Unsupported date"]
    assert run.sources and run.claims and run.research_gaps
    assert run.memory_summary == "Existing memory"
    assert ConversationMemory not in llm.prompts
    assert llm.review_calls == 3
    assert len(llm.prompts[DraftSection]) == 3


def test_coverage_feedback_requests_one_evidence_based_revision(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch, coverage_needs_revision=True)
    stages = []
    run = workflow.run("Example", "Explain", on_stage=stages.append)
    assert stages.count("write_backgrounder") == 2
    assert stages.count("assess_coverage") == 2
    assert "Check additional detail" in llm.prompts[DraftSection][1]
    assert run.question_coverage[0].status == "covered"


def test_missing_coverage_triggers_bounded_search_before_revision(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch, coverage_needs_revision=True)
    third = make_source(3)
    llm.sources.append(third)
    workflow._settings.max_gap_search_queries = 1
    stages = []

    run = workflow.run("Example", "Explain", on_stage=stages.append)

    assert "research_coverage_gaps" in stages
    assert workflow._providers.queries[-1] == ["Example When? Check additional detail."]
    assert third.id in [source.id for source in run.sources]
    assert "Event 3." in llm.prompts[EditorialOutline][-1]
    assert run.question_coverage[0].status == "covered"


@pytest.mark.parametrize("question_count", [6, 20])
def test_coverage_repairs_advance_through_unanswered_questions(monkeypatch, question_count):
    workflow, _ = setup_workflow(monkeypatch)
    workflow._settings.max_gap_search_queries = 4
    monkeypatch.setattr(workflow, "_identify_gaps", lambda _state: {})
    questions = [f"Question {number}?" for number in range(1, question_count + 1)]
    state = {
        "question_coverage": [
            QuestionCoverage(question=question, status="missing", note="Need detail.")
            for question in questions
        ],
        "specification": ResearchSpecification(
            subject="Example",
            subject_category="event",
            entity_identity="Example",
            objectives=["Context"],
            research_domains=["History"],
        ),
        "plan": ResearchPlan(research_questions=questions),
        "gaps": ResearchGaps(unanswered_questions=[], targeted_queries=[]),
        "sources": [],
        "claims": [],
        "search_results": [],
    }

    updates = workflow._research_coverage_gaps(state)
    remaining = [
        item.model_copy(update={"status": "covered"}) if index < 4 else item
        for index, item in enumerate(state["question_coverage"])
    ]
    workflow._research_coverage_gaps(
        {
            **state,
            **updates,
            "question_coverage": remaining,
            "coverage_revision_count": 1,
        }
    )

    searches = [queries[0] for queries in workflow._providers.queries]
    assert all(questions[index] in searches[index] for index in range(4))
    assert questions[4] in searches[4]
    assert questions[5] in searches[5]
    assert [step.question for step in updates["research_steps"][:4]] == questions[:4]


def test_unresolved_coverage_fails_closed_after_bounded_research(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is CoverageReview:
            return CoverageReview(
                assessments=[
                    CoverageAssessment(question_number=1, status="missing", note="No date.")
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    stages = []

    run = workflow.run("Example", "Explain", on_stage=stages.append)

    assert run.backgrounder is None
    assert run.question_coverage[0].status == "missing"
    assert "after 2 targeted research revisions" in run.draft_failure
    assert stages.count("research_coverage_gaps") == 2
    assert stages.count("assess_coverage") == 3
    with pytest.raises(ValueError, match="completed backgrounder is required"):
        build_docx(run)


def test_covered_question_requires_supported_claim_in_body(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is CoverageReview:
            return CoverageReview(
                assessments=[
                    CoverageAssessment(
                        question_number=1,
                        status="covered",
                        note="Claims coverage without a valid paragraph.",
                        paragraph_numbers=[999],
                    )
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    run = workflow.run("Example", "Explain")

    assert run.backgrounder is None
    assert run.question_coverage[0].status == "missing"
    assert "no supported" in run.question_coverage[0].note.lower()


def test_coverage_can_use_cited_body_evidence_without_an_extraction_question_tag(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is CoverageReview:
            return CoverageReview(
                assessments=[
                    CoverageAssessment(
                        question_number=1,
                        status="covered",
                        note="Answered in the body.",
                        paragraph_numbers=[1],
                    )
                ]
            )
        response = original(instructions, prompt, model_type)
        if model_type is ClaimExtractionResult:
            return response.model_copy(
                update={
                    "claims": [
                        claim.model_copy(update={"question_number": 0}) for claim in response.claims
                    ]
                }
            )
        return response

    monkeypatch.setattr(llm, "structured", structured)
    run = workflow.run("Example", "Explain")

    assert run.backgrounder is not None
    assert run.question_coverage[0].status == "covered"


def test_workflow_handles_gap_search_with_no_queries(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    workflow._settings.max_gap_search_queries = 0
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is CrossSourceReview:
            return CrossSourceReview(potential_conflicts=[])
        if model_type is DraftSection:
            return DraftSection(heading="Events", paragraphs=[DraftParagraph(claim_numbers=[1])])
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    stages = []
    run = workflow.run("Example", "Explain", on_stage=stages.append)
    assert "fill_gaps" in stages
    assert run.backgrounder is not None
    assert len(run.sources) == 1


def test_specialist_writers_receive_assigned_evidence_and_coordinate(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured
    barrier = Barrier(2, timeout=5)

    def structured(instructions, prompt, model_type):
        if model_type is EditorialOutline:
            llm.prompts.setdefault(model_type, []).append(prompt)
            return EditorialOutline(
                sections=[
                    OutlineSection(heading="First", purpose="First event", claim_numbers=[1]),
                    OutlineSection(heading="Second", purpose="Second event", claim_numbers=[2]),
                ]
            )
        if model_type is DraftSection:
            llm.prompts.setdefault(model_type, []).append(prompt)
            assignment = json.loads(prompt.split("Your assigned section: ", 1)[1].split("\n", 1)[0])
            number = 1 if assignment["heading"] == "First" else 2
            barrier.wait()
            return DraftSection(
                heading="ignored",
                paragraphs=[DraftParagraph(claim_numbers=[number])],
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    run = workflow.run("Example", "Explain")

    assert [section.heading for section in run.backgrounder.sections] == ["First", "Second"]
    prompts = llm.prompts[DraftSection]
    first, second = sorted(
        prompts,
        key=lambda prompt: json.loads(
            prompt.split("Your assigned section: ", 1)[1].split("\n", 1)[0]
        )["heading"],
    )
    evidence1 = ast.literal_eval(first.split("Your evidence-backed claims: ", 1)[1])
    evidence2 = ast.literal_eval(second.split("Your evidence-backed claims: ", 1)[1])
    assert [item["number"] for item in evidence1] == [1]
    assert [item["number"] for item in evidence2] == [2]
    assert '"heading":"Second"' in first.split("Your evidence-backed claims: ", 1)[0]
    assert "Event 1." in llm.prompts[DraftSummary][0]
    assert "Event 2." in llm.prompts[DraftSummary][0]


def test_summary_cannot_introduce_a_claim_omitted_from_the_body(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is DraftSummary:
            return DraftSummary(paragraphs=[DraftParagraph(claim_numbers=[1])], limitations=[])
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)

    run = workflow.run("Example", "Explain")

    assert run.backgrounder.executive_summary == run.backgrounder.sections[0].body
    assert run.backgrounder.executive_summary_claim_ids == run.backgrounder.sections[0].claim_ids


def test_identical_body_claims_keep_both_sources_without_repeating_the_fact(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured
    statement = "Nike began as Blue Ribbon Sports in 1964."
    for source in llm.sources:
        source.passages[0].text = statement

    def structured(instructions, prompt, model_type):
        if model_type is DraftSection:
            return DraftSection(
                heading="History",
                paragraphs=[
                    DraftParagraph(claim_numbers=[1]),
                    DraftParagraph(claim_numbers=[2]),
                ],
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    run = workflow.run("Example", "Explain")
    paragraphs = run.backgrounder.sections[0].paragraphs

    assert len(paragraphs) == 1
    assert paragraphs[0].text.count(statement) == 1
    assert set(paragraphs[0].claim_ids) == {claim.id for claim in run.claims}
    assert source_numbers_for_claims(paragraphs[0].claim_ids, run.claims, run.sources) == [1, 2]


def test_editorial_feedback_revises_semantic_repetition(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured
    llm.sources[0].passages[0].text = "Nike began as Blue Ribbon Sports in 1964."
    llm.sources[1].passages[0].text = "In 1964, Nike began as Blue Ribbon Sports."
    editorial_reviews = []

    def structured(instructions, prompt, model_type):
        if model_type is DraftSection:
            return DraftSection(
                heading="History",
                paragraphs=(
                    [DraftParagraph(claim_numbers=[1])]
                    if "Repeated founding details" in prompt
                    else [
                        DraftParagraph(claim_numbers=[1]),
                        DraftParagraph(claim_numbers=[2]),
                    ]
                ),
            )
        if model_type is EditorialReview:
            editorial_reviews.append(prompt)
            return EditorialReview(
                unsupported_or_misrepresented=[],
                editorial_issues=(
                    ["Repeated founding details in the body."]
                    if len(editorial_reviews) == 1
                    else []
                ),
                notes_for_editor=[],
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    run = workflow.run("Example", "Explain")

    assert len(editorial_reviews) == 2
    assert "Repeated founding details" in llm.prompts[EditorialOutline][-1]
    assert len(run.backgrounder.sections[0].paragraphs) == 1
    assert run.backgrounder.sections[0].paragraphs[0].claim_ids == [run.claims[0].id]


def test_writer_receives_claim_context_and_section_purpose(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured
    llm.sources[1].passages[0].text = "In India, Nike reported sales for fiscal 2024."

    def structured(instructions, prompt, model_type):
        response = original(instructions, prompt, model_type)
        if model_type is ClaimExtractionResult and "Source 2" in prompt:
            return response.model_copy(
                update={
                    "claims": [
                        claim.model_copy(
                            update={
                                "event_date_or_period": "fiscal 2024",
                                "geographic_scope": "India",
                            }
                        )
                        for claim in response.claims
                    ]
                }
            )
        return response

    monkeypatch.setattr(llm, "structured", structured)
    workflow.run("Example", "Explain")

    section_prompt = llm.prompts[DraftSection][0]
    evidence = ast.literal_eval(section_prompt.split("Your evidence-backed claims: ", 1)[1])
    claim = next(item for item in evidence if item["number"] == 2)
    assert claim["assignment_question"] == "When?"
    assert claim["event_date_or_period"] == "fiscal 2024"
    assert claim["geographic_scope"] == "India"
    assert claim["sources"][0]["source_type"] == "official"
    rewrite_entries = ast.literal_eval(llm.prompts[NarrativeRewrite][0])
    body = next(item for item in rewrite_entries if item["section_heading"] == "Events")
    assert body["section_purpose"] == "History"


def test_draft_paragraphs_preserve_claim_wording(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    llm.sources[1].passages[
        0
    ].text = "Apollo 11's mission lasted about 195 hours; re-entry was a separate phase."
    run = workflow.run("Example", "Explain")
    assert run.backgrounder.sections[0].body == run.claims[1].statement
    assert "re-entry lasted 195 hours" not in run.backgrounder.sections[0].body


def test_rewritten_prose_keeps_evidence_and_is_reviewed(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is NarrativeRewrite:
            return NarrativeRewrite(
                paragraphs=[
                    NarrativeParagraph(
                        paragraph_number=item["number"],
                        text=item["original_text"].replace("Event 2.", "Event 2 happened."),
                    )
                    for item in ast.literal_eval(prompt)
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    run = workflow.run("Example", "Explain")
    paragraph = run.backgrounder.sections[0].paragraphs[0]
    assert paragraph.text == "Event 2 happened."
    assert paragraph.claim_ids == [run.claims[1].id]
    assert source_numbers_for_claims(paragraph.claim_ids, run.claims, run.sources) == [2]
    assert "Event 2 happened." in llm.prompts[EditorialReview][0]


def test_invalid_narrative_numbers_fall_back_to_linked_claims(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured
    attempts = []

    def structured(instructions, prompt, model_type):
        if model_type is NarrativeRewrite:
            attempts.append(prompt)
            return NarrativeRewrite(
                paragraphs=[
                    NarrativeParagraph(paragraph_number=1, text="Invented event 999."),
                    NarrativeParagraph(paragraph_number=2, text="Invented event 999."),
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    run = workflow.run("Example", "Explain")
    assert len(attempts) == 2
    assert run.backgrounder.sections[0].body == "Event 2."
    assert any("prose rewrite failed validation" in item for item in run.backgrounder.limitations)
    assert llm.review_calls == 1


def test_unsupported_rewrite_is_replaced_before_editorial_review(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is NarrativeRewrite:
            items = (
                ast.literal_eval(prompt)
                if prompt.startswith("[")
                else ast.literal_eval(prompt.split("Rejected paragraphs: ", 1)[1])
            )
            return NarrativeRewrite(
                paragraphs=[
                    NarrativeParagraph(
                        paragraph_number=item["number"],
                        text=item["original_text"] + " This caused major losses.",
                    )
                    for item in items
                ]
            )
        if model_type is NarrativeReview:
            return NarrativeReview(
                assessments=[
                    NarrativeAssessment(
                        paragraph_number=item["number"],
                        supported_and_complete=False,
                        note="Unsupported cause.",
                    )
                    for item in ast.literal_eval(prompt)
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    run = workflow.run("Example", "Explain")
    assert "major losses" not in run.backgrounder.sections[0].body
    assert "major losses" not in llm.prompts[EditorialReview][0]
    assert any("did not pass" in item for item in run.backgrounder.limitations)


def test_rejected_rewrite_gets_one_evidence_based_correction(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured
    review_calls = 0

    def structured(instructions, prompt, model_type):
        nonlocal review_calls
        if model_type is NarrativeRewrite:
            correction = not prompt.startswith("[")
            items = (
                ast.literal_eval(prompt)
                if not correction
                else ast.literal_eval(prompt.split("Rejected paragraphs: ", 1)[1])
            )
            return NarrativeRewrite(
                paragraphs=[
                    NarrativeParagraph(
                        paragraph_number=item["number"],
                        text=(
                            item["original_text"]
                            if correction
                            else item["original_text"] + " It was caused by unknown factors."
                        ),
                    )
                    for item in items
                ]
            )
        if model_type is NarrativeReview:
            review_calls += 1
            return NarrativeReview(
                assessments=[
                    NarrativeAssessment(
                        paragraph_number=item["number"],
                        supported_and_complete=review_calls > 1,
                        note=(
                            "Cause is unsupported."
                            if review_calls == 1
                            else "The corrected text matches the linked claims."
                        ),
                    )
                    for item in ast.literal_eval(prompt)
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    run = workflow.run("Example", "Explain")
    assert "caused by unknown factors" not in run.backgrounder.sections[0].body
    assert not any("prose rewrites did not pass" in item for item in run.backgrounder.limitations)
    assert review_calls == 2


def test_invalid_narrative_review_is_reported_and_retains_claim_wording(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured
    attempts = []

    def structured(instructions, prompt, model_type):
        if model_type is NarrativeReview:
            attempts.append(prompt)
            return NarrativeReview(assessments=[])
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    run = workflow.run("Example", "Explain")
    assert len(attempts) == 2
    assert run.backgrounder.sections[0].body == "Event 2."
    assert any("rewrite evidence check failed" in item for item in run.backgrounder.limitations)
    assert llm.review_calls == 1


def test_async_workflow_does_not_block_event_loop(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)
    started = Event()
    release = Event()
    result = object()

    def run(*args):
        started.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(workflow, "run", run)

    async def check():
        task = asyncio.create_task(workflow.arun("Example", "Explain"))
        assert await asyncio.to_thread(started.wait, 5)
        assert not task.done()
        release.set()
        return await task

    assert asyncio.run(check()) is result


@pytest.mark.parametrize("eventually_valid", [True, False])
def test_outline_retries_invalid_claim_numbers(monkeypatch, eventually_valid):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured
    attempts = []

    def structured(instructions, prompt, model_type):
        if model_type is EditorialOutline:
            attempts.append(prompt)
            if len(attempts) == 1 or not eventually_valid:
                return EditorialOutline(
                    sections=[
                        OutlineSection(heading="Invalid", purpose="Test", claim_numbers=[999])
                    ]
                )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    if eventually_valid:
        assert workflow.run("Example", "Explain").backgrounder is not None
    else:
        run = workflow.run("Example", "Explain")
        assert run.backgrounder is None
        assert "invalid evidence links" in run.draft_failure
    assert len(attempts) == 2
    assert "[1, 2]" in attempts[1]


def test_outline_removes_repeated_body_claims_after_retry(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured
    attempts = []

    def structured(instructions, prompt, model_type):
        if model_type is EditorialOutline:
            attempts.append(prompt)
            return EditorialOutline(
                sections=[
                    OutlineSection(heading="First", purpose="First", claim_numbers=[1, 2]),
                    OutlineSection(heading="Second", purpose="Second", claim_numbers=[2]),
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    state = {
        "assignment": "Explain",
        "output_format": BackgrounderFormat.EDITORIAL,
        "claims": [
            Claim(
                statement=f"Event {index}.",
                claim_type="fact",
                verification_status="supported",
                evidence_passage_ids=[source.passages[0].id],
            )
            for index, source in enumerate(llm.sources, start=1)
        ],
        "sources": llm.sources,
        "gaps": ResearchGaps(unanswered_questions=[], targeted_queries=[]),
    }
    result = workflow._create_outline(state)
    assert len(attempts) == 2
    assert [section.claim_numbers for section in result["outline"].sections] == [[1, 2]]
    assert "duplicate assignments" in result["planning_warnings"][0]


@pytest.mark.parametrize("model_type", [CrossSourceReview, CoverageReview])
def test_invalid_agent_handoffs_are_retried(monkeypatch, model_type):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured
    attempts = []

    def structured(instructions, prompt, current_type):
        if current_type is model_type:
            attempts.append(prompt)
            if len(attempts) == 1:
                if current_type is CoverageReview:
                    return CoverageReview(assessments=[])
                return CrossSourceReview(
                    potential_conflicts=[
                        CrossSourceConflict(
                            description="Invalid",
                            claim_numbers=[999, 999],
                            follow_up="Check",
                        )
                    ]
                )
        return original(instructions, prompt, current_type)

    monkeypatch.setattr(llm, "structured", structured)
    assert workflow.run("Example", "Explain").backgrounder is not None
    assert len(attempts) == 2
    assert "must" in attempts[1] or "exactly one" in attempts[1]


def test_extraction_selects_and_verifies_relevant_later_passages(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    source = llm.sources[0]
    source.passages = [
        Passage(
            source_id=source.id,
            text=f"Generic introductory detail {index}.",
            content_hash=str(index),
        )
        for index in range(30)
    ]
    source.passages[27].text = "Audited revenue reached 120 million dollars."
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is ClaimExtractionResult:
            passages = ast.literal_eval(prompt.split("Passages: ", 1)[1])
            match = next(
                item for item in passages if "Audited revenue" in item["segments"][0]["text"]
            )
            return ClaimExtractionResult(
                claims=[
                    ClaimExtraction(
                        statement=match["segments"][0]["text"],
                        claim_type="fact",
                        evidence_passage_numbers=[match["number"]],
                        evidence_quotes=[
                            QuoteSelection(passage_number=match["number"], segment_numbers=[1])
                        ],
                    )
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    claims = workflow._extract_from_sources([source], "audited revenue")
    assessed = workflow._verify_extracted_claims(claims, [source])

    assert assessed[0].evidence_passage_ids == [source.passages[27].id]
    assert assessed[0].verification_status == "supported"


def test_claim_extraction_records_question_period_and_geography(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    source = llm.sources[0]
    source.passages[0].text = "In India, fiscal 2024 revenue reached $12 million."

    def extract(_instructions, prompt, model_type):
        assert model_type is ClaimExtractionResult
        assert "When did revenue change?" in prompt
        return ClaimExtractionResult(
            claims=[
                ClaimExtraction(
                    statement=source.passages[0].text,
                    claim_type="fact",
                    question_number=1,
                    event_date_or_period="fiscal 2024",
                    geographic_scope="India",
                    evidence_passage_numbers=[1],
                    evidence_quotes=[QuoteSelection(passage_number=1, segment_numbers=[1])],
                )
            ]
        )

    monkeypatch.setattr(llm, "structured", extract)
    claim = workflow._extract_from_sources([source], "Revenue", ["When did revenue change?"])[0]
    assert claim.assignment_question == "When did revenue change?"
    assert claim.event_date_or_period == "fiscal 2024"
    assert claim.geographic_scope == "India"


def test_source_audit_preserves_provenance_note(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)
    classified, warning = workflow._classify_sources([workflow._retriever.sources[0]], "Example")
    assert classified[0].source_type == "official"
    assert "publisher and host" in classified[0].source_type_note
    assert warning is None


def test_official_source_claims_require_attribution(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    source = llm.sources[0].model_copy(update={"source_type": "official"})
    attempts = []

    def extract(_instructions, _prompt, _model):
        attempts.append(1)
        return ClaimExtractionResult(
            claims=[
                ClaimExtraction(
                    statement="The company reported a figure.",
                    claim_type="fact",
                    evidence_passage_numbers=[1],
                    evidence_quotes=[QuoteSelection(passage_number=1, segment_numbers=[1])],
                )
            ]
        )

    monkeypatch.setattr(llm, "structured", extract)
    with pytest.raises(ValueError, match="required attribution"):
        workflow._extract_from_sources([source])
    assert len(attempts) == 2


@pytest.mark.parametrize(
    ("url", "subject", "additional", "expected"),
    [
        ("https://www.reuters.com/article", "", (), "preferred"),
        ("https://reuters.com.evil.example/article", "", (), "unlisted"),
        ("https://evil-reuters.com/article", "", (), "unlisted"),
        ("https://reuters.com@evil.example/article", "", (), "unlisted"),
        ("https://evil.example/reuters.com/article", "", (), "unlisted"),
        ("https://www.sec.gov/filing", "", (), "preferred"),
        ("https://sec.gov.evil.example/filing", "", (), "unlisted"),
        ("https://www.iitm.ac.in/research", "", (), "preferred"),
        ("https://iitm.ac.in.evil.example/research", "", (), "unlisted"),
        ("https://investors.nike.com/report", "Nike, Inc.", (), "subject"),
        ("https://nike.fake.com/report", "Nike, Inc.", (), "unlisted"),
        ("https://example.blogspot.com/story", "Example", ("blogspot.com",), "blocked"),
        ("https://publisher.example/story", "", ("publisher.example",), "preferred"),
    ],
)
def test_source_policy_checks_real_hostname_boundaries(url, subject, additional, expected):
    assert source_host_category(url, subject, additional) == expected


def test_unlisted_publisher_is_excluded_even_if_model_approves_it(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    source = llm.sources[0]
    source.result.url = HttpUrl("https://random-news.example/story")

    classified, warning = workflow._classify_sources([source], "Example")

    assert classified[0].authority_status == "excluded"
    assert "not in the source policy" in classified[0].authority_reason
    assert warning is not None
    assert workflow._extract_from_sources(classified) == []


def test_redirected_source_is_screened_against_its_final_host(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    source = llm.sources[0]
    source.result.url = HttpUrl("https://www.reuters.com/article")
    source.result.canonical_url = HttpUrl("https://random-news.example/article")

    classified, _ = workflow._classify_sources([source], "Example")

    assert classified[0].authority_status == "excluded"
    assert workflow._extract_from_sources(classified) == []


def test_preferred_publisher_still_requires_page_level_approval(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    source = llm.sources[0]
    source.result.url = HttpUrl("https://www.reuters.com/article")
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is SourceAudit:
            return SourceAudit(
                sources=[
                    SourceClassification(
                        source_number=1,
                        source_type="independent_reporting",
                        note="Published on a preferred domain.",
                        eligible=False,
                        authority_reason="The page is sponsored and not independent reporting.",
                    )
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    classified, _ = workflow._classify_sources([source], "Example")

    assert classified[0].authority_status == "excluded"
    assert "sponsored" in classified[0].authority_reason
    assert workflow._extract_from_sources(classified) == []


def test_failed_source_screening_cannot_reuse_previously_eligible_status(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    monkeypatch.setattr(llm, "structured", lambda *_args: SourceAudit(sources=[]))

    classified, warning = workflow._classify_sources([llm.sources[0]], "Example")

    assert classified[0].authority_status == "unassessed"
    assert "excluded" in warning
    assert workflow._extract_from_sources(classified) == []


def test_run_returns_an_incomplete_packet_when_no_source_passes_screening(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is SourceAudit:
            candidates = ast.literal_eval(prompt.split("Sources: ", 1)[1])
            return SourceAudit(
                sources=[
                    SourceClassification(
                        source_number=item["number"],
                        source_type="unknown",
                        note="Unknown publisher.",
                        eligible=False,
                        authority_reason="No accountable publisher found.",
                    )
                    for item in candidates
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    run = workflow.run("Example", "Explain")

    assert run.backgrounder is None
    assert not run.claims
    assert run.sources and all(source.authority_status == "excluded" for source in run.sources)
    assert "No claims passed" in run.draft_failure
    assert any("excluded from claim extraction" in warning for warning in run.research_warnings)
    assert run.research_steps


def test_empty_initial_search_keeps_plan_outcomes_and_attempts_follow_up(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)

    class EmptyProvider:
        def __init__(self):
            self.queries = []

        def search(self, queries, max_results_per_provider, domains=None):
            self.queries.extend(queries)
            return [], {f"test: {queries[0]}": "No results returned."}

    provider = EmptyProvider()
    workflow._providers = provider
    run = workflow.run("Example", "Explain")

    assert run.backgrounder is None
    assert run.research_steps[0].question == "When?"
    assert run.research_steps[0].result_count == 0
    assert any(step.kind == "follow_up" for step in run.research_steps)
    assert len(provider.queries) > 1
    assert any(
        "No search provider returned results" in warning for warning in run.research_warnings
    )


def test_untrusted_sources_do_not_supply_claims_even_if_they_outnumber_an_official_source(
    monkeypatch,
):
    workflow, llm = setup_workflow(monkeypatch)
    sources = [make_source(number) for number in range(1, 102)]
    for source in sources[1:]:
        source.passages[0].text = "The same unverified claim is repeated."
    llm.sources = sources
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is SourceAudit:
            return SourceAudit(
                sources=[
                    SourceClassification(
                        source_number=number,
                        source_type="official" if number == 1 else "unknown",
                        note="Original organization record" if number == 1 else "Unknown website",
                        eligible=number == 1,
                        authority_reason=(
                            "Original record from the responsible organization."
                            if number == 1
                            else "Publisher and editorial accountability are unclear."
                        ),
                    )
                    for number in range(1, len(sources) + 1)
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    classified, warning = workflow._classify_sources(sources, "Example")
    claims = workflow._extract_from_sources(classified, "Explain")

    assert classified[0].authority_status == "eligible"
    assert len(classified[1:]) == 100
    assert all(source.authority_status == "excluded" for source in classified[1:])
    assert [claim.statement for claim in claims] == [sources[0].passages[0].text]
    assert warning is not None


def test_blog_platform_is_excluded_even_if_model_claims_it_is_trustworthy(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    source = llm.sources[0]
    source.result.url = HttpUrl("https://example.blogspot.com/story")
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is SourceAudit:
            return SourceAudit(
                sources=[
                    SourceClassification(
                        source_number=1,
                        source_type="independent_reporting",
                        note="A supposed news account.",
                        eligible=True,
                        authority_reason="The author claims to be a journalist.",
                    )
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    classified, _ = workflow._classify_sources([source], "Example")

    assert classified[0].authority_status == "excluded"
    assert workflow._extract_from_sources(classified) == []


def test_untrusted_retrieved_candidate_is_replaced_with_an_eligible_source(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    workflow._settings.max_sources_to_retrieve = 1
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is SourceAudit:
            candidates = ast.literal_eval(prompt.split("Sources: ", 1)[1])
            return SourceAudit(
                sources=[
                    SourceClassification(
                        source_number=item["number"],
                        source_type="official" if item["title"] == "Source 2" else "unknown",
                        note="Publisher assessment.",
                        eligible=item["title"] == "Source 2",
                        authority_reason=(
                            "Original organization record."
                            if item["title"] == "Source 2"
                            else "Unknown publisher."
                        ),
                    )
                    for item in candidates
                ]
            )
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    result = workflow._retrieve_sources(
        {
            "search_results": [source.result for source in llm.sources],
            "specification": ResearchSpecification(
                subject="Example",
                subject_category="event",
                entity_identity="Example",
                objectives=["Context"],
                research_domains=["History"],
            ),
        }
    )

    assert [source.authority_status for source in result["sources"]] == ["excluded", "eligible"]
    assert [claim.statement for claim in workflow._extract_from_sources(result["sources"])] == [
        llm.sources[1].passages[0].text
    ]


def test_passages_are_selected_for_distinct_research_questions():
    source = make_source(1)
    passages = [
        Passage(source_id=source.id, text=f"Generic discussion {i}.", content_hash=str(i))
        for i in range(35)
    ]
    passages[27].text = "Audited revenue reached 120 million dollars."
    passages[32].text = "The sponsorship agreement began in 2019."
    selected = select_question_passages(
        passages, ["What was audited revenue?", "When did sponsorship begin?"], "revenue", 6
    )
    assert passages[27] in selected
    assert passages[32] in selected
    assert len(selected) <= 6


def test_passage_budget_round_robins_questions_before_second_matches():
    source = make_source(1)
    passages = [
        Passage(source_id=source.id, text=f"Generic discussion {i}.", content_hash=str(i))
        for i in range(30)
    ]
    for index, text in {
        20: "Audited revenue report first finding.",
        21: "Audited revenue report second finding.",
        25: "Sponsorship contract first finding.",
        26: "Sponsorship contract second finding.",
    }.items():
        passages[index].text = text
    selected = select_question_passages(
        passages, ["Audited revenue?", "Sponsorship contract?"], "revenue", 4
    )
    assert passages[20] in selected
    assert passages[25] in selected


def test_discovery_searches_each_question_within_budget(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)
    workflow._settings.max_search_queries = 2
    specification = ResearchSpecification(
        subject="Example",
        subject_category="brand",
        entity_identity="Example brand",
        objectives=["Context"],
        research_domains=["History"],
    )
    with pytest.raises(ValueError, match="exceeds the search budget"):
        workflow._discover_sources(
            {
                "specification": specification,
                "plan": ResearchPlan(
                    research_questions=[
                        "What happened?",
                        "Why did it happen?",
                        "What changed recently?",
                    ],
                    search_queries=["primary records", "other"],
                ),
            }
        )
    assert workflow._providers.queries == []


def test_discovery_uses_tailored_queries_for_each_question(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)
    workflow._settings.max_search_queries = 2
    specification = ResearchSpecification(
        subject="Nike",
        subject_category="company",
        entity_identity="Nike, Inc.",
        objectives=["History and controversies"],
        research_domains=["History", "Labor"],
    )
    workflow._discover_sources(
        {
            "specification": specification,
            "plan": ResearchPlan(
                research_questions=["How was Nike founded?", "What labor concerns were raised?"],
                search_queries=[],
                question_queries=[
                    {"question_number": 1, "query": "Nike founders Blue Ribbon Sports history"},
                    {"question_number": 2, "query": "Nike labor workers independent investigation"},
                ],
            ),
        }
    )

    assert workflow._providers.queries[-2:] == [
        ["Nike founders Blue Ribbon Sports history"],
        ["Nike labor workers independent investigation"],
    ]


def test_all_twenty_planned_questions_are_searched_in_order(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)
    questions = [f"Question {number}?" for number in range(1, 21)]
    plan = ResearchPlan(
        research_questions=questions,
        question_queries=[
            {"question_number": number, "query": f"targeted query {number}"}
            for number in range(1, 21)
        ],
    )
    specification = ResearchSpecification(
        subject="Example",
        subject_category="event",
        entity_identity="Example",
        objectives=["Context"],
        research_domains=["History"],
    )

    result = workflow._discover_sources({"specification": specification, "plan": plan})

    assert workflow._providers.queries == [[f"targeted query {number}"] for number in range(1, 21)]
    assert [step.question for step in result["research_steps"]] == questions


def test_incomplete_plan_is_retried_and_repaired_without_discarding_extra_queries(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    original = llm.structured

    def structured(instructions, prompt, model_type):
        if model_type is ResearchPlan:
            llm.prompts.setdefault(model_type, []).append(prompt)
            return ResearchPlan(research_questions=["When?"], search_queries=["extra"])
        return original(instructions, prompt, model_type)

    monkeypatch.setattr(llm, "structured", structured)
    specification = ResearchSpecification(
        subject="Example",
        subject_category="event",
        entity_identity="Example",
        objectives=["Context"],
        research_domains=["History"],
    )
    planned = workflow._build_research_plan(
        {"output_format": BackgrounderFormat.EDITORIAL, "specification": specification}
    )
    result = workflow._discover_sources({"specification": specification, **planned})

    assert len(llm.prompts[ResearchPlan]) == 2
    assert workflow._providers.queries == [["Example When?"], ["extra"]]
    assert any("planner did not provide" in warning for warning in result["planning_warnings"])


def test_fallback_query_keeps_the_complete_question_and_subject(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    question = "What happened " + "in the region " * 30 + "most recently?"
    monkeypatch.setattr(
        llm,
        "structured",
        lambda *_args: ResearchPlan(research_questions=[question]),
    )
    specification = ResearchSpecification(
        subject="Example",
        subject_category="event",
        entity_identity="",
        objectives=["Context"],
        research_domains=["History"],
    )

    planned = workflow._build_research_plan(
        {"output_format": BackgrounderFormat.EDITORIAL, "specification": specification}
    )

    assert planned["plan"].question_queries[0].query == f"Example {question}"


def test_discovery_continues_each_planned_question_after_an_empty_search(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)
    workflow._settings.max_search_queries = 4
    source = make_source(1)

    class SequentialProvider:
        def __init__(self):
            self.calls = []

        def search(self, queries, max_results_per_provider, domains=None):
            assert len(queries) == 1
            self.calls.extend(queries)
            if queries == ["second"]:
                return [], {"provider: second": "No results returned."}
            return [source.result.model_copy(update={"query": queries[0]})], {}

    provider = SequentialProvider()
    workflow._providers = provider
    result = workflow._discover_sources(
        {
            "specification": ResearchSpecification(
                subject="Example",
                subject_category="company",
                entity_identity="Example",
                objectives=["Context"],
                research_domains=["History"],
            ),
            "plan": ResearchPlan(
                research_questions=["First?", "Second?", "Third?"],
                search_queries=["extra"],
                question_queries=[
                    {"question_number": 1, "query": "first"},
                    {"question_number": 2, "query": "second"},
                    {"question_number": 3, "query": "third"},
                ],
            ),
        }
    )

    assert provider.calls == ["first", "second", "third", "extra"]
    assert [step.result_count for step in result["research_steps"]] == [1, 0, 1, 1]
    assert result["research_steps"][-1].kind == "additional"
    assert any("Second?" in warning for warning in result["planning_warnings"])


def test_source_selection_prioritizes_preferred_domains_over_official_looking_unknown_sites():
    results = [
        SearchResult(
            title="Official annual report",
            url="https://random.example/newsroom/report",
            provider="test",
            query="finance",
        ),
        SearchResult(
            title="Independent report",
            url="https://www.reuters.com/report",
            provider="test",
            query="finance",
        ),
    ]

    assert diverse_sources(results, 1)[0].title == "Independent report"


def test_discovery_prefers_different_hosts_and_keeps_stable_order():
    results = [
        SearchResult(title=title, url=url, provider="test", query="test")
        for title, url in [
            ("A1", "https://a.example/one"),
            ("A2", "https://a.example/two"),
            ("B1", "https://b.example/one"),
            ("B1 duplicate", "https://b.example/one"),
            ("C1", "https://c.example/one"),
        ]
    ]
    assert [item.title for item in diverse_sources(results, 4)] == ["A1", "B1", "C1", "A2"]


def test_discovery_prefers_primary_records_after_question_balance():
    results = [
        SearchResult(
            title=title,
            url=url,
            provider="test",
            query="What happened?",
            matched_queries=["What happened?"],
        )
        for title, url in [
            ("Blog summary", "https://blog.example/story"),
            ("Official annual report", "https://investors.example/report"),
        ]
    ]
    assert [item.title for item in diverse_sources(results, 2)] == [
        "Official annual report",
        "Blog summary",
    ]


def test_timeline_sort_key_orders_supported_event_dates():
    claims = [
        Claim(statement="Later", claim_type="fact", event_date_or_period="December 2025"),
        Claim(statement="Earlier", claim_type="fact", event_date_or_period="July 16, 1969"),
    ]
    by_id = {claim.id: claim for claim in claims}
    paragraphs = [
        EvidenceParagraph(text="Later", claim_ids=[claims[0].id]),
        EvidenceParagraph(text="Earlier", claim_ids=[claims[1].id]),
    ]
    assert sorted(paragraphs, key=lambda item: paragraph_event_key(item, by_id)) == [
        paragraphs[1],
        paragraphs[0],
    ]
    assert event_period_key("Fiscal 2024") == (2024, 1, 1)


def test_citation_rejects_partly_missing_or_misowned_passages():
    source = make_source(1)
    claim = Claim(
        statement="Example",
        claim_type="fact",
        evidence_passage_ids=[source.passages[0].id, uuid4()],
    )
    with pytest.raises(ValueError, match="every link"):
        source_numbers_for_claims([claim.id], [claim], [source])
    claim.evidence_passage_ids = [source.passages[0].id]
    source.passages[0].source_id = uuid4()
    with pytest.raises(ValueError, match="ownership"):
        source_numbers_for_claims([claim.id], [claim], [source])


def test_citation_rejects_fabricated_quotation():
    source = make_source(1)
    claim = Claim(
        statement="Event 1.",
        claim_type="fact",
        evidence_passage_ids=[source.passages[0].id],
        evidence_quotes=[EvidenceQuote(passage_id=source.passages[0].id, text="Invented text")],
    )
    with pytest.raises(ValueError, match="invalid source quotation"):
        source_numbers_for_claims([claim.id], [claim], [source])


@pytest.mark.parametrize("eventually_valid", [True, False])
def test_extraction_retries_invalid_quote_segments(monkeypatch, eventually_valid):
    workflow, llm = setup_workflow(monkeypatch)
    source = llm.sources[0]
    responses = []

    def extract(_instructions, _prompt, _model):
        responses.append(1)
        segment_number = 1 if eventually_valid and len(responses) == 2 else 999
        return ClaimExtractionResult(
            claims=[
                ClaimExtraction(
                    statement="Event 1.",
                    claim_type="fact",
                    evidence_passage_numbers=[1],
                    evidence_quotes=[
                        QuoteSelection(passage_number=1, segment_numbers=[segment_number])
                    ],
                )
            ]
        )

    monkeypatch.setattr(llm, "structured", extract)
    if eventually_valid:
        claim = workflow._extract_from_sources([source])[0]
        assert claim.evidence_quotes[0].text == source.passages[0].text
    else:
        with pytest.raises(ValueError, match="invalid passage or segment"):
            workflow._extract_from_sources([source])
    assert len(responses) == 2


def test_claim_numeric_check_does_not_accept_a_different_amount(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    source = llm.sources[0]
    source.passages[0].text = "Fiscal 2024 revenue was $51.4 billion."
    passage = source.passages[0]
    claim = Claim(
        statement="Fiscal 2024 revenue was $51 billion.",
        claim_type="fact",
        evidence_passage_ids=[passage.id],
        evidence_quotes=[EvidenceQuote(passage_id=passage.id, text=passage.text)],
    )
    assessed = workflow._verify_extracted_claims([claim], [source])[0]
    assert assessed.verification_status == "unverified"
    assert "51" in assessed.verification_note


def test_conflict_screen_discards_compatible_claims(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    sources = [make_source(number) for number in range(1, 5)]
    statements = [
        "Revenue in fiscal 2024 was $51.4 billion.",
        "Revenue in fiscal 2025 was $46.3 billion.",
        "Revenue in fiscal 2024 was about $51 billion.",
        "Revenue in fiscal 2024 was $60 billion.",
    ]
    claims = []
    for source, statement in zip(sources, statements, strict=True):
        source.passages[0].text = statement
        claims.append(
            Claim(
                statement=statement,
                claim_type="fact",
                verification_status="supported",
                evidence_passage_ids=[source.passages[0].id],
            )
        )

    def structured(_instructions, prompt, model_type):
        if model_type is CrossSourceReview:
            return CrossSourceReview(
                potential_conflicts=[
                    CrossSourceConflict(
                        description="Different years", claim_numbers=[1, 2], follow_up="Check"
                    ),
                    CrossSourceConflict(
                        description="Different rounding", claim_numbers=[1, 3], follow_up="Check"
                    ),
                    CrossSourceConflict(
                        description="Same period differs", claim_numbers=[1, 4], follow_up="Check"
                    ),
                ]
            )
        assert model_type is ConflictAssessmentResult
        assert "claims_and_sources" in prompt
        return ConflictAssessmentResult(
            assessments=[
                ConflictAssessment(
                    conflict_number=number,
                    incompatible_as_stated=number == 3,
                    description_supported=number == 3,
                    note="Checked comparability.",
                )
                for number in range(1, 4)
            ]
        )

    monkeypatch.setattr(llm, "structured", structured)
    result = workflow._compare_sources(
        {"assignment": "Revenue", "claims": claims, "sources": sources}
    )
    assert [item.description for item in result["potential_conflicts"]] == ["Same period differs"]
    assert result["potential_conflicts"][0].claim_ids == [claims[0].id, claims[3].id]


def test_corroboration_suggestions_require_distinct_sources(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    sources = [make_source(1), make_source(2)]
    claims = [
        Claim(
            statement=source.passages[0].text,
            claim_type="fact",
            verification_status="supported",
            evidence_passage_ids=[source.passages[0].id],
        )
        for source in sources
    ]
    claims.append(claims[0].model_copy(update={"id": uuid4()}))
    calls = []

    def structured(_instructions, _prompt, model_type):
        assert model_type is CorroborationReview
        calls.append(1)
        return CorroborationReview(
            candidates=[
                CorroborationCandidate(
                    claim_numbers=[1, 3] if len(calls) == 1 else [1, 2],
                    note="Check independent reporting.",
                )
            ]
        )

    monkeypatch.setattr(llm, "structured", structured)
    result = workflow._identify_corroboration(
        {"assignment": "Events", "claims": claims, "sources": sources}
    )
    assert len(calls) == 2
    assert result["corroboration_suggestions"][0].claim_ids == [claims[0].id, claims[1].id]


@pytest.mark.parametrize("eventually_valid", [True, False])
def test_conflict_screen_retries_invalid_assessments(monkeypatch, eventually_valid):
    workflow, llm = setup_workflow(monkeypatch)
    sources = [make_source(1), make_source(2)]
    claims = [
        Claim(
            statement=source.passages[0].text,
            claim_type="fact",
            verification_status="supported",
            evidence_passage_ids=[source.passages[0].id],
        )
        for source in sources
    ]
    calls = []

    def structured(_instructions, _prompt, model_type):
        if model_type is CrossSourceReview:
            return CrossSourceReview(
                potential_conflicts=[
                    CrossSourceConflict(
                        description="Accounts differ", claim_numbers=[1, 2], follow_up="Check"
                    )
                ]
            )
        calls.append(1)
        number = 1 if eventually_valid and len(calls) == 2 else 2
        return ConflictAssessmentResult(
            assessments=[
                ConflictAssessment(
                    conflict_number=number,
                    incompatible_as_stated=True,
                    description_supported=False,
                    note="Description is unsupported.",
                )
            ]
        )

    monkeypatch.setattr(llm, "structured", structured)
    state = {"assignment": "Events", "claims": claims, "sources": sources}
    if eventually_valid:
        assert workflow._compare_sources(state)["potential_conflicts"] == []
    else:
        with pytest.raises(ResearchDraftError, match="exactly one assessment"):
            workflow._compare_sources(state)
    assert len(calls) == 2


def test_no_usable_sources_reports_safe_reasons(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    issue = RetrievalIssue(hostname="example.com", reason="Source returned HTTP 403.")
    monkeypatch.setattr(workflow, "_retrieve_candidates", lambda *_args: ([], [], 1, [issue]))
    with pytest.raises(RuntimeError, match=r"example\.com: Source returned HTTP 403"):
        workflow._retrieve_sources({"search_results": [llm.sources[0].result]})


def test_quote_segments_preserve_company_abbreviation_and_revenue_context():
    text = (
        "Fiscal 2024 Income Statement Review. Revenues for NIKE, Inc. were $51.4 billion "
        "compared to $51.2 billion in the prior year. Other information."
    )
    segments = source_quote_segments(text)
    assert segments[1] == (
        "Revenues for NIKE, Inc. were $51.4 billion compared to $51.2 billion in the prior year."
    )


@pytest.mark.parametrize("eventually_valid", [True, False])
def test_extraction_retries_invalid_passage_numbers(monkeypatch, eventually_valid):
    workflow, llm = setup_workflow(monkeypatch)
    source = llm.sources[0]
    responses = []

    def extract(_instructions, _prompt, _model):
        responses.append(1)
        number = 1 if eventually_valid and len(responses) == 2 else 2
        return ClaimExtractionResult(
            claims=[
                ClaimExtraction(
                    statement="Event",
                    claim_type="fact",
                    evidence_passage_numbers=[number],
                    evidence_quotes=[QuoteSelection(passage_number=number, segment_numbers=[1])],
                )
            ]
        )

    monkeypatch.setattr(llm, "structured", extract)
    if eventually_valid:
        claims = workflow._extract_from_sources([source])
        assert claims[0].evidence_passage_ids == [source.passages[0].id]
    else:
        with pytest.raises(ValueError, match="invalid passage or segment"):
            workflow._extract_from_sources([source])
    assert len(responses) == 2


def test_followup_can_retrieve_previously_discovered_but_unattempted_source(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    first, second = llm.sources
    result = workflow._fill_gaps(
        {
            "gaps": ResearchGaps(unanswered_questions=["Missing"], targeted_queries=["follow-up"]),
            "search_results": [first.result, second.result],
            "attempted_urls": [str(first.result.url)],
            "sources": [first],
            "claims": [],
        }
    )
    assert [source.id for source in result["sources"]] == [first.id, second.id]
    assert len(result["search_results"]) == 2
    assert result["search_results"][0].matched_queries == ["test", "follow-up"]
    assert first.result.matched_queries == []


def test_gap_search_includes_a_selected_claim_and_unanswered_question(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    first = llm.sources[0]
    claim = Claim(
        statement=first.passages[0].text,
        claim_type="fact",
        verification_status="supported",
        evidence_passage_ids=[first.passages[0].id],
    )
    workflow._fill_gaps(
        {
            "specification": ResearchSpecification(
                subject="Example",
                subject_category="event",
                entity_identity="Example",
                objectives=["Context"],
                research_domains=["History"],
            ),
            "gaps": ResearchGaps(
                unanswered_questions=["Why did it happen?"],
                targeted_queries=["primary records"],
                corroboration_claim_numbers=[1],
            ),
            "search_results": [first.result],
            "attempted_urls": [str(first.result.url)],
            "sources": [first],
            "claims": [claim],
        }
    )
    assert workflow._providers.queries[-3:] == [
        ["primary records"],
        ["Example Event 1. independent reporting"],
        ["Example Why did it happen?"],
    ]


def test_retrieval_replaces_failed_sources_with_bounded_candidates(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)
    sources = [make_source(number) for number in range(1, 6)]
    sources[0].passages = []
    sources[1].passages = []
    workflow._retriever = FakeRetriever(sources)

    sources[0].retrieval_error = "Source returned HTTP 403."
    usable, attempted, failures, unavailable = workflow._retrieve_candidates(
        [source.result for source in sources], 2, []
    )

    assert [source.id for source in usable] == [sources[2].id, sources[3].id]
    assert len(attempted) == 4
    assert failures == 2
    assert unavailable[0].reason == "Source returned HTTP 403."
    assert unavailable[0].hostname == "example1.com"
    assert str(sources[4].result.url) not in attempted


def test_retrieval_skips_sources_that_redirect_to_existing_source(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)
    existing, duplicate, replacement = [make_source(number) for number in range(1, 4)]
    original_result = duplicate.result.model_copy(deep=True)
    duplicate.result.canonical_url = existing.result.url
    workflow._retriever = FakeRetriever([duplicate, replacement])

    usable, attempted, failures, unavailable = workflow._retrieve_candidates(
        [original_result, replacement.result], 1, [existing]
    )

    assert [source.id for source in usable] == [replacement.id]
    assert len(attempted) == 2
    assert failures == 0
    assert not unavailable


def test_reviewer_receives_only_each_paragraphs_linked_evidence(monkeypatch):
    workflow, llm = setup_workflow(monkeypatch)
    run = workflow.run("Example", "Explain")
    unlinked = Claim(
        statement="Unlinked detail must not justify the draft",
        claim_type="fact",
        verification_status="supported",
        evidence_passage_ids=[run.sources[0].passages[0].id],
    )
    workflow._review_backgrounder(
        {
            "output_format": BackgrounderFormat.EDITORIAL,
            "backgrounder": run.backgrounder,
            "claims": run.claims + [unlinked],
            "sources": run.sources,
            "gaps": ResearchGaps(unanswered_questions=[], targeted_queries=[]),
        }
    )
    prompt = llm.prompts[EditorialReview][-1]
    assert unlinked.statement not in prompt
    assert "linked_evidence" in prompt
    assert run.sources[1].passages[0].text in prompt


def test_word_register_contains_only_sources_cited_by_rendered_paragraphs(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)
    run = workflow.run("Example", "Explain")
    run.backgrounder.sections[0].claim_ids = [run.claims[0].id]

    document = Document(BytesIO(build_docx(run)))
    content = "\n".join(paragraph.text for paragraph in document.paragraphs)

    assert "[2] Source 2." in content
    assert "[1] Source 1." not in content
    assert "Event 2. [2]" in content


def test_numeric_guard_flags_numbers_missing_from_linked_passages(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)
    run = workflow.run("Example", "Explain")
    assert not numeric_evidence_issues(run.backgrounder, run.claims, run.sources)
    run.backgrounder.sections[0].paragraphs[0].text = "Event 2 happened 950 miles away."
    issues = numeric_evidence_issues(run.backgrounder, run.claims, run.sources)
    assert len(issues) == 1
    assert "950" in issues[0]
    assert "numbers 950 do not appear" in issues[0]


def test_numeric_feedback_identifies_paragraph_and_candidate_claims_without_linking(monkeypatch):
    workflow, _ = setup_workflow(monkeypatch)
    run = workflow.run("Example", "Explain")
    source = run.sources[0]
    passage = Passage(
        source_id=source.id,
        text="The event happened 950 miles away in 42 days.",
        content_hash="additional",
    )
    source.passages.append(passage)
    candidate = Claim(
        statement="The event happened 950 miles away.",
        claim_type="fact",
        verification_status="supported",
        evidence_passage_ids=[passage.id],
    )
    paragraph = run.backgrounder.sections[0].paragraphs[0]
    original_links = list(paragraph.claim_ids)
    paragraph.text = "Event 2 happened 950 miles away."

    issues = numeric_evidence_issues(run.backgrounder, run.claims + [candidate], run.sources)

    assert len(issues) == 1
    assert paragraph.text in issues[0]
    assert "950: [3]" in issues[0]
    assert paragraph.claim_ids == original_links
    candidate.verification_status = "unsupported"
    assert (
        "950: []"
        in numeric_evidence_issues(run.backgrounder, run.claims + [candidate], run.sources)[0]
    )
