import ast
import asyncio
import json
from io import BytesIO
from threading import Barrier, Event
from uuid import uuid4

import pytest
from docx import Document

from backgrounder.citations import source_numbers_for_claims
from backgrounder.config import Settings
from backgrounder.documents import build_docx
from backgrounder.models import (
    BackgrounderFormat,
    Claim,
    ConversationMemory,
    EvidenceQuote,
    Passage,
    ResearchPlan,
    ResearchSpecification,
    RetrievalIssue,
    SearchResult,
    SourceDocument,
)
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
    NarrativeAssessment,
    NarrativeParagraph,
    NarrativeReview,
    NarrativeRewrite,
    OutlineSection,
    QuoteSelection,
    ResearchDraftError,
    ResearchGaps,
    ResearchWorkflow,
    VerificationAssessment,
    VerificationAssessmentResult,
    clarification_question,
    diverse_sources,
    numeric_evidence_issues,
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
            return ResearchPlan(research_questions=["When?"], search_queries=["initial"])
        if model_type is ClaimExtractionResult:
            source = next(source for source in self.sources if source.result.title in prompt)
            return ClaimExtractionResult(
                claims=[
                    ClaimExtraction(
                        statement=source.passages[0].text,
                        claim_type="fact",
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
                paragraphs=[DraftParagraph(claim_numbers=[999] if self.missing_summary else [1])],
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
        if queries[0] == "initial":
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
    workflow = ResearchWorkflow(Settings(_env_file=None, max_additional_sources=1))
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
        ["initial", "Example When?"],
        ["follow-up", "Example Need independent confirmation"],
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
    content = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "Sources: [1]" in content
    assert "Sources: [2]" in content
    assert "Need independent confirmation" in content
    assert "Check dates" in content
    assert "Check additional detail." in content
    assert "Accounts differ." in content
    assert "Check the original records." in content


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
    assert workflow._providers.queries[-1] == ["Example When?"]
    assert third.id in [source.id for source in run.sources]
    assert "Event 3." in llm.prompts[EditorialOutline][-1]
    assert run.question_coverage[0].status == "covered"


def test_unresolved_coverage_is_prominent_in_word_export(monkeypatch):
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
    run = workflow.run("Example", "Explain")
    document = Document(BytesIO(build_docx(run)))
    content = [paragraph.text for paragraph in document.paragraphs]
    assert content.index("Coverage warning: important assignment questions remain incomplete.") < (
        content.index("Executive summary")
    )
    assert "missing: When? No date." in content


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
            return NarrativeRewrite(
                paragraphs=[
                    NarrativeParagraph(
                        paragraph_number=item["number"],
                        text=item["original_text"] + " This caused major losses.",
                    )
                    for item in ast.literal_eval(prompt)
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
    result = workflow._discover_sources(
        {
            "specification": specification,
            "plan": ResearchPlan(
                research_questions=["What happened?", "Why did it happen?"],
                search_queries=["primary records", "other"],
            ),
        }
    )
    assert workflow._providers.queries[-1] == ["primary records", "Example brand What happened?"]
    assert "did not cover all" in result["planning_warnings"][0]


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
    assert workflow._providers.queries[-1] == [
        "primary records",
        "Example Event 1. independent reporting",
        "Example Why did it happen?",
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
    assert run.sources[0].passages[0].text in prompt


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
