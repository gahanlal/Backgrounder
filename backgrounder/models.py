from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResearchDepth(StrEnum):
    STANDARD = "standard"
    COMPREHENSIVE = "comprehensive"


class BackgrounderFormat(StrEnum):
    EDITORIAL = "Editorial backgrounder"
    MEDIA_KIT = "Media-kit backgrounder"
    FACT_SHEET = "Fact sheet"
    TIMELINE = "Timeline"


class Conversation(StrictModel):
    id: UUID = Field(default_factory=uuid4)
    title: str = Field(min_length=1, max_length=160)
    active_subject: str | None = None
    memory_summary: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ConversationMessage(StrictModel):
    id: UUID = Field(default_factory=uuid4)
    conversation_id: UUID
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)
    metadata: dict = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ConversationMemory(StrictModel):
    summary: str = Field(max_length=4000)


class PendingResearch(StrictModel):
    subject: str | None = Field(min_length=1)
    assignment: str = Field(min_length=1)
    geography: str | None = None
    timeframe: str | None = None
    audience: str | None = None
    output_format: BackgrounderFormat = BackgrounderFormat.EDITORIAL
    clarifications: list[str] = Field(default_factory=list)


class ResearchSpecification(StrictModel):
    subject: str = Field(min_length=1, max_length=300)
    subject_category: str
    entity_identity: str
    objectives: list[str] = Field(min_length=1)
    research_domains: list[str] = Field(min_length=1)
    geography: str | None = None
    timeframe: str | None = None
    audience: str | None = None
    required_evidence_types: list[str] = Field(default_factory=list)
    potential_sensitivities: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class QuestionSearchQuery(StrictModel):
    question_number: int = Field(ge=1)
    query: str = Field(min_length=1)


class ResearchPlan(StrictModel):
    research_questions: list[str] = Field(min_length=1, max_length=20)
    search_queries: list[str] = Field(default_factory=list, max_length=30)
    question_queries: list[QuestionSearchQuery] = Field(default_factory=list, max_length=20)
    primary_source_priorities: list[str] = Field(default_factory=list)


class ResearchStep(StrictModel):
    kind: Literal["question", "additional", "follow_up"] = "question"
    question: str
    query: str
    result_count: int = Field(ge=0)


class SearchResult(StrictModel):
    id: UUID = Field(default_factory=uuid4)
    title: str
    url: HttpUrl
    canonical_url: HttpUrl | None = None
    snippet: str = ""
    publisher: str | None = None
    published_at: date | None = None
    provider: str
    query: str
    matched_queries: list[str] = Field(default_factory=list)
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    rank: int | None = None


class Passage(StrictModel):
    id: UUID = Field(default_factory=uuid4)
    source_id: UUID
    text: str = Field(min_length=1)
    section_heading: str | None = None
    page_number: int | None = None
    content_hash: str


class SourceDocument(StrictModel):
    id: UUID = Field(default_factory=uuid4)
    result: SearchResult
    content: str = ""
    content_hash: str | None = None
    passages: list[Passage] = Field(default_factory=list)
    retrieval_error: str | None = None
    source_type: Literal[
        "primary", "official", "independent_reporting", "analysis", "secondary", "unknown"
    ] = "unknown"
    source_type_note: str = ""
    authority_status: Literal["eligible", "excluded", "unassessed"] = "unassessed"
    authority_reason: str = ""


class RetrievalIssue(StrictModel):
    hostname: str
    reason: str


class EvidenceQuote(StrictModel):
    passage_id: UUID
    text: str = Field(min_length=1)


class Claim(StrictModel):
    id: UUID = Field(default_factory=uuid4)
    statement: str
    claim_type: Literal[
        "fact", "official_statement", "allegation", "opinion", "analysis", "disputed"
    ]
    attribution: str | None = None
    assignment_question: str = ""
    event_date_or_period: str | None = None
    geographic_scope: str | None = None
    evidence_passage_ids: list[UUID] = Field(default_factory=list)
    evidence_quotes: list[EvidenceQuote] = Field(default_factory=list)
    verification_status: Literal[
        "supported", "partially_supported", "unsupported", "conflicted", "unverified"
    ] = "unverified"
    verification_note: str = ""


class EvidenceParagraph(StrictModel):
    text: str = Field(min_length=1)
    claim_ids: list[UUID] = Field(min_length=1)


class PotentialConflict(StrictModel):
    description: str
    claim_ids: list[UUID] = Field(min_length=2)
    follow_up: str


class CorroborationSuggestion(StrictModel):
    claim_ids: list[UUID] = Field(min_length=2)
    note: str


class QuestionCoverage(StrictModel):
    question: str
    status: Literal["covered", "partial", "missing"]
    note: str
    paragraph_numbers: list[int] = Field(default_factory=list)


class BackgrounderSection(StrictModel):
    heading: str
    body: str
    claim_ids: list[UUID] = Field(default_factory=list)
    paragraphs: list[EvidenceParagraph] = Field(default_factory=list)


class Backgrounder(StrictModel):
    title: str
    subject: str
    research_cutoff: date
    executive_summary: str
    executive_summary_claim_ids: list[UUID] = Field(default_factory=list)
    summary_paragraphs: list[EvidenceParagraph] = Field(default_factory=list)
    sections: list[BackgrounderSection] = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)


class ResearchRun(StrictModel):
    specification: ResearchSpecification
    plan: ResearchPlan
    research_steps: list[ResearchStep] = Field(default_factory=list)
    search_results: list[SearchResult] = Field(default_factory=list)
    sources: list[SourceDocument] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    backgrounder: Backgrounder | None = None
    memory_summary: str = ""
    research_gaps: list[str] = Field(default_factory=list)
    review_notes: list[str] = Field(default_factory=list)
    draft_failure: str | None = None
    review_issues: list[str] = Field(default_factory=list)
    research_warnings: list[str] = Field(default_factory=list)
    unavailable_sources: list[RetrievalIssue] = Field(default_factory=list)
    potential_conflicts: list[PotentialConflict] = Field(default_factory=list)
    corroboration_suggestions: list[CorroborationSuggestion] = Field(default_factory=list)
    question_coverage: list[QuestionCoverage] = Field(default_factory=list)
    output_format: BackgrounderFormat = BackgrounderFormat.EDITORIAL
