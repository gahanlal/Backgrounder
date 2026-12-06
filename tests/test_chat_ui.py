from datetime import date
from pathlib import Path
from uuid import uuid4

import pytest
from streamlit.testing.v1 import AppTest

from backgrounder.chat_store import ConversationStore
from backgrounder.config import Settings
from backgrounder.models import (
    Backgrounder,
    BackgrounderFormat,
    BackgrounderSection,
    Claim,
    EvidenceParagraph,
    Passage,
    PendingResearch,
    QuestionCoverage,
    ResearchPlan,
    ResearchRun,
    ResearchSpecification,
    ResearchStep,
    RetrievalIssue,
    SearchResult,
    SourceDocument,
)

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def completed_research(**kwargs):
    subject = kwargs["subject"]
    return ResearchRun(
        specification=ResearchSpecification(
            subject=subject,
            subject_category="brand",
            entity_identity=subject,
            objectives=["Context"],
            research_domains=["History"],
        ),
        plan=ResearchPlan(research_questions=["What is the history?"]),
        backgrounder=Backgrounder(
            title=subject,
            subject=subject,
            research_cutoff=date(2026, 1, 1),
            executive_summary="Summary",
            sections=[BackgrounderSection(heading="Overview", body="Text")],
        ),
        output_format=kwargs["output_format"],
        memory_summary=f"{subject} history",
    )


def test_new_chat_is_ready_to_type_with_optional_settings(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not app.exception
    settings_popover = app.get("popover")[0]
    assert [item.label for item in settings_popover.get("text_input")] == [
        "Subject",
        "Geography (optional)",
        "Research period (optional)",
        "Audience (optional)",
    ]
    assert app.chat_input[0].placeholder == "Message Backgrounder..."
    assert app.radio[0].value == BackgrounderFormat.EDITORIAL
    assert not app.chat_input[0].disabled
    assert any("What are you researching?" in item.value for item in app.markdown)
    assert app.radio[0].options == [
        "Editorial backgrounder",
        "Media-kit backgrounder",
        "Fact sheet",
        "Timeline",
    ]
    assert list(app.radio[0].proto.captions) == [
        "Use for detailed reporting context and competing perspectives.",
        "Use for a brief press-kit overview of an organization or event.",
        "Use for a quick reference to key facts and figures.",
        "Use to present events in chronological order.",
    ]
    app.radio[0].set_value(BackgrounderFormat.TIMELINE).run()
    assert app.radio[0].value == BackgrounderFormat.TIMELINE
    app.text_input[0].set_value("Nike").run()
    assert not app.chat_input[0].disabled
    next(button for button in app.button if button.label == "＋  New chat").click().run()
    assert app.text_input[0].value == ""
    assert app.radio[0].value == BackgrounderFormat.EDITORIAL
    assert not app.chat_input[0].disabled


def test_new_chat_researches_a_subject_named_in_the_message(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    state = {}
    store = ConversationStore(Settings(_env_file=None), state)
    identified = []
    runs = []

    def identify(**kwargs):
        identified.append(kwargs)
        return "Nike"

    def research(**kwargs):
        runs.append(kwargs)
        return completed_research(**kwargs)

    monkeypatch.setattr("backgrounder.workflow.identify_research_subject", identify)
    monkeypatch.setattr("backgrounder.workflow.clarification_question", lambda **kwargs: None)
    monkeypatch.setattr("backgrounder.workflow.run_research", research)
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["_editorial_chats"] = state["_editorial_chats"]
    app.run()
    request = "Build a backgrounder on Nike's history in India."
    app.chat_input[0].set_value(request).run()

    assert not app.exception
    assert identified[0]["assignment"] == request
    assert identified[0]["clarifications"] == []
    assert runs[0]["subject"] == "Nike"
    assert runs[0]["assignment"] == request
    assert request in [item.value for item in app.markdown]
    chat = store.list_conversations()[0]
    assert chat.active_subject == "Nike"
    assert store.list_messages(chat.id)[0].metadata["display_content"] == request
    assert any(popover.get("selectbox") for popover in app.get("popover"))
    assert app.get("download_button")


def test_missing_subject_can_be_answered_after_switching_chats(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    state = {}
    store = ConversationStore(Settings(_env_file=None), state)
    runs = []

    def identify(**kwargs):
        return "Nike" if "Nike" in kwargs["clarifications"] else None

    def research(**kwargs):
        runs.append(kwargs)
        return completed_research(**kwargs)

    monkeypatch.setattr("backgrounder.workflow.identify_research_subject", identify)
    monkeypatch.setattr("backgrounder.workflow.clarification_question", lambda **kwargs: None)
    monkeypatch.setattr("backgrounder.workflow.run_research", research)
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["_editorial_chats"] = state["_editorial_chats"]
    app.run()
    app.radio[0].set_value(BackgrounderFormat.FACT_SHEET).run()
    app.text_input[1].set_value("India").run()
    request = "Create a short backgrounder."
    app.chat_input[0].set_value(request).run()

    assert not app.exception
    assert not runs
    assert any("What subject would you like" in item.value for item in app.markdown)
    assert not app.chat_input[0].disabled
    chat = store.list_conversations()[0]
    assert store.list_messages(chat.id)[-1].metadata["pending_research"]["subject"] is None

    next(button for button in app.button if button.label == "＋  New chat").click().run()
    next(button for button in app.button if button.label == request).click().run()
    assert app.radio[0].value == BackgrounderFormat.FACT_SHEET
    assert app.text_input[1].value == "India"
    assert not app.chat_input[0].disabled
    app.chat_input[0].set_value("Nike").run()

    assert not app.exception
    assert runs[0]["subject"] == "Nike"
    assert runs[0]["assignment"] == f"{request}\nUser clarifications:\n- Nike"
    assert runs[0]["geography"] == "India"
    assert runs[0]["output_format"] == BackgrounderFormat.FACT_SHEET
    assert store.get_conversation(chat.id).active_subject == "Nike"
    assert app.text_input[0].value == "Nike"


def test_switching_chats_keeps_subject_and_history_separate(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    state = {}
    store = ConversationStore(Settings(_env_file=None), state)
    first = store.create_conversation("Nike research")
    second = store.create_conversation("Adidas research")
    store.add_message(
        first.id, "user", "First chat request", metadata={"output_format": "Timeline"}
    )
    store.update_memory(first.id, "Nike scope", active_subject="Nike")
    store.add_message(
        second.id,
        "user",
        "Subject: Adidas\nFormat: Fact sheet\nAssignment: Second chat request",
        metadata={"output_format": "Fact sheet"},
    )
    store.update_memory(second.id, "Adidas scope", active_subject="Adidas")

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["_editorial_chats"] = state["_editorial_chats"]
    app.session_state["active_conversation_id"] = str(first.id)
    app.run()
    assert not app.exception
    assert app.text_input[0].value == "Nike"
    assert app.radio[0].value == BackgrounderFormat.TIMELINE

    next(button for button in app.button if button.label == "Adidas research").click().run()

    assert not app.exception
    assert app.text_input[0].value == "Adidas"
    assert app.radio[0].value == BackgrounderFormat.FACT_SHEET
    rendered = [element.value for element in app.markdown]
    assert "Second chat request" in rendered
    assert "First chat request" not in rendered


def test_followup_receives_only_active_chat_memory(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    state = {}
    store = ConversationStore(Settings(_env_file=None), state)
    chat = store.create_conversation("Nike research")
    store.add_message(chat.id, "user", "Original request")
    store.update_memory(chat.id, "Focus on India", active_subject="Nike")
    received = {}

    def fake_research(**kwargs):
        received.update(kwargs)
        return ResearchRun(
            specification=ResearchSpecification(
                subject="Nike",
                subject_category="brand",
                entity_identity="Nike",
                objectives=["Research"],
                research_domains=["India"],
            ),
            plan=ResearchPlan(research_questions=["What changed?"], search_queries=["Nike"]),
            question_coverage=[
                QuestionCoverage(
                    question="What changed?", status="partial", note="Details missing."
                )
            ],
            backgrounder=Backgrounder(
                title="Backgrounder",
                subject="Nike",
                research_cutoff=date(2026, 1, 1),
                executive_summary="Summary",
                sections=[BackgrounderSection(heading="Overview", body="Text")],
            ),
            memory_summary="Focus on India",
        )

    monkeypatch.setattr("backgrounder.workflow.run_research", fake_research)
    monkeypatch.setattr("backgrounder.workflow.clarification_question", lambda **kwargs: None)
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["_editorial_chats"] = state["_editorial_chats"]
    app.session_state["active_conversation_id"] = str(chat.id)
    app.run()
    app.radio[0].set_value(BackgrounderFormat.TIMELINE).run()
    app.chat_input[0].set_value("What changed recently?").run()

    assert not app.exception
    assert received["subject"] == "Nike"
    assert received["conversation_memory"] == "Focus on India"
    assert received["output_format"] == BackgrounderFormat.TIMELINE
    assert [item.role for item in received["conversation_history"]] == ["user", "user"]
    assert "What changed recently?" in received["conversation_history"][-1].content
    assert received["conversation_history"][-1].metadata["output_format"] == "Timeline"
    assert app.radio[0].value == BackgrounderFormat.TIMELINE
    result = next(item.value for item in app.markdown if "Coverage warning:" in item.value)
    assert result.index("Coverage warning:") < result.index("## Executive summary")
    assert "What changed? Details missing." not in result
    assert any(item.label == "Editorial QA (not part of the backgrounder)" for item in app.expander)


def test_deleting_chat_requires_confirmation_and_preserves_others(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    state = {}
    store = ConversationStore(Settings(_env_file=None), state)
    first = store.create_conversation("First chat")
    second = store.create_conversation("Second chat")
    store.add_message(first.id, "user", "First message")
    store.add_message(second.id, "user", "Second message")

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["_editorial_chats"] = state["_editorial_chats"]
    app.session_state["active_conversation_id"] = str(first.id)
    app.run()
    next(button for button in app.button if button.label == "Delete this chat").click().run()
    assert str(first.id) in app.session_state["_editorial_chats"]
    assert app.warning
    next(button for button in app.button if button.label == "Cancel").click().run()
    assert str(first.id) in app.session_state["_editorial_chats"]

    next(button for button in app.button if button.label == "Delete this chat").click().run()
    next(button for button in app.button if button.label == "Delete permanently").click().run()

    assert not app.exception
    assert str(first.id) not in app.session_state["_editorial_chats"]
    assert str(second.id) in app.session_state["_editorial_chats"]
    assert app.session_state["active_conversation_id"] == "__new_chat__"


def test_saved_research_is_reopened_with_paragraph_evidence(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    state = {}
    store = ConversationStore(Settings(_env_file=None), state)
    chat = store.create_conversation("Research")
    other = store.create_conversation("Other")
    result = SearchResult(
        title="Original report", url="https://example.com/report", provider="test", query="example"
    )
    passage = Passage(source_id=result.id, text="Evidence beyond the preview.", content_hash="abc")
    source = SourceDocument(id=result.id, result=result, passages=[passage])
    claim = Claim(
        statement="A reported event.",
        claim_type="fact",
        verification_status="supported",
        evidence_passage_ids=[passage.id],
    )
    paragraph = EvidenceParagraph(text="A reported event.", claim_ids=[claim.id])
    run = ResearchRun(
        specification=ResearchSpecification(
            subject="Example",
            subject_category="event",
            entity_identity="Example",
            objectives=["Context"],
            research_domains=["History"],
        ),
        plan=ResearchPlan(research_questions=["What happened?"], search_queries=["example"]),
        sources=[source],
        claims=[claim],
        unavailable_sources=[
            RetrievalIssue(hostname="blocked.example", reason="Source returned HTTP 403.")
        ],
        backgrounder=Backgrounder(
            title="Research",
            subject="Example",
            research_cutoff=date(2026, 1, 1),
            executive_summary=paragraph.text,
            executive_summary_claim_ids=[claim.id],
            summary_paragraphs=[paragraph],
            sections=[
                BackgrounderSection(
                    heading="Details",
                    body=paragraph.text,
                    claim_ids=[claim.id],
                    paragraphs=[paragraph],
                )
            ],
        ),
    )
    old_snapshot = run.model_dump(
        mode="json", exclude={"unavailable_sources", "corroboration_suggestions", "research_steps"}
    )
    old_snapshot["sources"][0].pop("source_type")
    old_snapshot["sources"][0].pop("source_type_note")
    old_snapshot["sources"][0].pop("authority_status")
    old_snapshot["sources"][0].pop("authority_reason")
    old_snapshot["plan"].pop("question_queries")
    old_snapshot["claims"][0].pop("assignment_question")
    old_snapshot["claims"][0].pop("event_date_or_period")
    old_snapshot["claims"][0].pop("geographic_scope")
    restored = ResearchRun.model_validate(old_snapshot)
    assert restored.unavailable_sources == []
    assert restored.corroboration_suggestions == []
    assert restored.sources[0].source_type == "unknown"
    assert restored.sources[0].authority_status == "unassessed"
    assert restored.research_steps == []
    assert restored.plan.question_queries == []
    assert restored.claims[0].assignment_question == ""
    store.add_message(
        chat.id,
        "assistant",
        "Saved draft",
        metadata={"research_run_version": 1, "research_run": run.model_dump(mode="json")},
    )
    store.update_memory(chat.id, "Example scope", active_subject="Example")
    store.add_message(other.id, "user", "Other history")
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["_editorial_chats"] = state["_editorial_chats"]
    app.session_state["active_conversation_id"] = str(chat.id)
    app.run()
    assert not app.exception
    assert any(box.label == "Research history" for box in app.selectbox)
    assert any(item.label == "Evidence by paragraph" for item in app.expander)
    assert any(item.label == "Unavailable sources (1)" for item in app.expander)
    assert "blocked.example: Source returned HTTP 403." in [element.value for element in app.text]
    assert "Evidence beyond the preview." in [element.value for element in app.text]

    next(button for button in app.button if button.label == "Other").click().run()
    assert not any(box.label == "Research history" for box in app.selectbox)
    next(button for button in app.button if button.label == "Research").click().run()
    assert not app.exception
    assert any(box.label == "Research history" for box in app.selectbox)


def test_chat_register_and_review_show_citations_screening_and_plan_steps(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    state = {}
    store = ConversationStore(Settings(_env_file=None), state)
    chat = store.create_conversation("Research")
    store.update_memory(chat.id, "Example scope", active_subject="Example")
    excluded_id, cited_id = uuid4(), uuid4()
    excluded = SourceDocument(
        id=excluded_id,
        result=SearchResult(
            title="Unlisted source",
            url="https://random.example/story",
            provider="test",
            query="example",
        ),
        authority_status="excluded",
        authority_reason="Publisher is not in the source policy.",
    )
    passage = Passage(source_id=cited_id, text="Evidence.", content_hash="cited")
    cited = SourceDocument(
        id=cited_id,
        result=SearchResult(
            title="Cited report",
            url="https://www.reuters.com/report",
            provider="test",
            query="example",
        ),
        passages=[passage],
        authority_status="eligible",
        authority_reason="Relevant accountable reporting.",
    )
    claim = Claim(
        statement="Evidence.",
        claim_type="fact",
        evidence_passage_ids=[passage.id],
        verification_status="supported",
    )
    paragraph = EvidenceParagraph(text="Evidence.", claim_ids=[claim.id])
    run = ResearchRun(
        specification=ResearchSpecification(
            subject="Example",
            subject_category="event",
            entity_identity="Example",
            objectives=["Context"],
            research_domains=["History"],
        ),
        plan=ResearchPlan(research_questions=["What happened?"]),
        research_steps=[
            ResearchStep(question="What happened?", query="example history", result_count=0)
        ],
        sources=[excluded, cited],
        claims=[claim],
        backgrounder=Backgrounder(
            title="Research",
            subject="Example",
            research_cutoff=date(2026, 1, 1),
            executive_summary=paragraph.text,
            executive_summary_claim_ids=[claim.id],
            summary_paragraphs=[paragraph],
            sections=[
                BackgrounderSection(
                    heading="Details",
                    body=paragraph.text,
                    claim_ids=[claim.id],
                    paragraphs=[paragraph],
                )
            ],
        ),
    )
    monkeypatch.setattr("backgrounder.workflow.run_research", lambda **kwargs: run)
    monkeypatch.setattr("backgrounder.workflow.clarification_question", lambda **kwargs: None)
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["_editorial_chats"] = state["_editorial_chats"]
    app.session_state["active_conversation_id"] = str(chat.id)
    app.run()
    app.chat_input[0].set_value("Explain").run()

    assert not app.exception
    content = store.list_messages(chat.id)[-1].content
    assert "[2] [Cited report]" in content
    assert "[1] [Unlisted source]" not in content
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Publisher is not in the source policy." in rendered
    assert "What happened? — 0 result(s)" in rendered
    assert "example history" in "\n".join(item.value for item in app.caption)


def test_invalid_saved_research_shows_error(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    state = {}
    store = ConversationStore(Settings(_env_file=None), state)
    chat = store.create_conversation("Research")
    store.add_message(
        chat.id,
        "assistant",
        "Saved draft",
        metadata={"research_run_version": 999, "research_run": {"id": str(uuid4())}},
    )
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["_editorial_chats"] = state["_editorial_chats"]
    app.session_state["active_conversation_id"] = str(chat.id)
    app.run()
    assert not app.exception
    assert any("unsupported saved format" in item.value for item in app.error)


def test_failed_editorial_review_saves_research_packet_without_overwriting_memory(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    state = {}
    store = ConversationStore(Settings(_env_file=None), state)
    chat = store.create_conversation("Research")
    store.update_memory(chat.id, "Existing memory", active_subject="Example")
    source_id = uuid4()
    result = SearchResult(
        title="Source", url="https://example.com/report", provider="test", query="example"
    )
    passage = Passage(source_id=source_id, text="Evidence.", content_hash="abc")
    packet = ResearchRun(
        specification=ResearchSpecification(
            subject="Example",
            subject_category="event",
            entity_identity="Example",
            objectives=["Context"],
            research_domains=["History"],
        ),
        plan=ResearchPlan(research_questions=["What happened?"], search_queries=["example"]),
        sources=[SourceDocument(id=source_id, result=result, passages=[passage])],
        claims=[
            Claim(
                statement="Evidence.",
                claim_type="fact",
                evidence_passage_ids=[passage.id],
                verification_status="supported",
            )
        ],
        research_gaps=["Unanswered"],
        review_issues=["Incorrect duration"],
        draft_failure="Review failed after two revisions.",
    )
    monkeypatch.setattr("backgrounder.workflow.run_research", lambda **kwargs: packet)
    monkeypatch.setattr("backgrounder.workflow.clarification_question", lambda **kwargs: None)
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["_editorial_chats"] = state["_editorial_chats"]
    app.session_state["active_conversation_id"] = str(chat.id)
    app.run()
    app.chat_input[0].set_value("Explain").run()

    assert not app.exception
    assert store.list_conversations()[0].memory_summary == "Existing memory"
    saved = store.list_messages(chat.id)[-1]
    assert saved.metadata["research_run"]["backgrounder"] is None
    assert "Incomplete research packet" in saved.content
    assert "Incorrect duration" in saved.content
    assert any("no backgrounder was approved" in warning.value for warning in app.warning)
    assert not app.get("download_button")
    assert any(box.label == "Research history" for box in app.selectbox)


def test_clarification_is_saved_and_original_request_resumes(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    checks = []
    runs = []

    def clarify(**kwargs):
        checks.append(kwargs)
        if len(checks) == 1:
            return "Do you mean the person or the frozen-food brand?"
        if len(checks) == 2:
            return "What aspect should the fact sheet emphasize?"
        return None

    def research(**kwargs):
        runs.append(kwargs)
        return ResearchRun(
            specification=ResearchSpecification(
                subject="McCain",
                subject_category="brand",
                entity_identity="McCain Foods",
                objectives=["Details"],
                research_domains=["Brand"],
            ),
            plan=ResearchPlan(research_questions=["What is it?"], search_queries=["McCain Foods"]),
            backgrounder=Backgrounder(
                title="McCain",
                subject="McCain",
                research_cutoff=date(2026, 1, 1),
                executive_summary="Summary",
                sections=[BackgrounderSection(heading="Overview", body="Text")],
            ),
            output_format=kwargs["output_format"],
            memory_summary="McCain Foods",
        )

    monkeypatch.setattr("backgrounder.workflow.clarification_question", clarify)
    monkeypatch.setattr("backgrounder.workflow.run_research", research)
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    app.text_input[0].set_value("McCain").run()
    app.radio[0].set_value(BackgrounderFormat.FACT_SHEET).run()
    app.text_input[1].set_value("India").run()
    app.chat_input[0].set_value("details").run()

    assert not app.exception
    assert not runs
    assert app.chat_input[0].placeholder == "Answer the clarification question..."
    assert not app.chat_input[0].disabled
    assert any("person or the frozen-food brand" in item.value for item in app.markdown)
    assert app.text_input[0].value == "McCain"
    assert app.text_input[1].value == "India"

    next(button for button in app.button if button.label == "＋  New chat").click().run()
    assert not app.chat_input[0].disabled
    next(button for button in app.button if button.label == "McCain — details").click().run()
    assert app.chat_input[0].placeholder == "Answer the clarification question..."
    assert app.text_input[1].value == "India"

    app.chat_input[0].set_value("The frozen-food brand").run()

    assert not app.exception
    assert not runs
    assert any("What aspect" in item.value for item in app.markdown)
    app.chat_input[0].set_value("History and ownership").run()

    assert not app.exception
    assert len(runs) == 1
    assert runs[0]["subject"] == "McCain"
    assert runs[0]["assignment"] == (
        "details\nUser clarifications:\n- The frozen-food brand\n- History and ownership"
    )
    assert runs[0]["geography"] == "India"
    assert runs[0]["output_format"] == BackgrounderFormat.FACT_SHEET
    assert checks[-1]["assignment"] == runs[0]["assignment"]


@pytest.mark.parametrize(("stale_subject", "previous_subject"), [("", None), ("Adidas", "Adidas")])
def test_clarification_uses_pending_subject_when_widget_state_is_stale(
    monkeypatch, stale_subject, previous_subject
):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    state = {}
    store = ConversationStore(Settings(_env_file=None), state)
    chat = store.create_conversation("Nike research")
    if previous_subject:
        store.update_memory(chat.id, "Previous research", active_subject=previous_subject)
    pending = PendingResearch(subject="Nike", assignment="Explain the history")
    store.add_message(chat.id, "user", "Explain the history")
    store.add_message(
        chat.id,
        "assistant",
        "Which region?",
        metadata={"pending_research": pending.model_dump(mode="json")},
    )
    checks = []
    runs = []

    def clarify(**kwargs):
        checks.append(kwargs)
        return "Which period?" if len(checks) == 1 else None

    def research(**kwargs):
        runs.append(kwargs)
        return ResearchRun(
            specification=ResearchSpecification(
                subject="Nike",
                subject_category="brand",
                entity_identity="Nike",
                objectives=["History"],
                research_domains=["History"],
            ),
            plan=ResearchPlan(research_questions=["What is the history?"]),
            backgrounder=Backgrounder(
                title="Nike",
                subject="Nike",
                research_cutoff=date(2026, 1, 1),
                executive_summary="Summary",
                sections=[BackgrounderSection(heading="Overview", body="Text")],
            ),
            output_format=kwargs["output_format"],
            memory_summary="Nike history",
        )

    monkeypatch.setattr("backgrounder.workflow.clarification_question", clarify)
    monkeypatch.setattr("backgrounder.workflow.run_research", research)
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["_editorial_chats"] = state["_editorial_chats"]
    app.session_state["active_conversation_id"] = str(chat.id)
    app.session_state[f"subject_{chat.id}"] = stale_subject
    app.run()

    assert not app.exception
    assert not app.chat_input[0].disabled
    assert app.text_input[0].value == "Nike"
    assert not any(
        item.value == "Enter a subject above to start researching." for item in app.caption
    )

    app.chat_input[0].set_value("India").run()

    assert not app.exception
    assert checks[0]["subject"] == "Nike"
    assert checks[0]["assignment"] == "Explain the history\nUser clarifications:\n- India"
    assert store.list_messages(chat.id)[-1].metadata["pending_research"]["clarifications"] == [
        "India"
    ]

    app.chat_input[0].set_value("Recent history").run()

    assert not app.exception
    assert len(runs) == 1
    assert runs[0]["subject"] == "Nike"
    assert runs[0]["assignment"] == (
        "Explain the history\nUser clarifications:\n- India\n- Recent history"
    )
    assert store.get_conversation(chat.id).active_subject == "Nike"


def test_agent_can_ask_clarification_on_later_turn_without_changing_memory(monkeypatch):
    monkeypatch.setattr("backgrounder.config.get_settings", lambda: Settings(_env_file=None))
    state = {}
    store = ConversationStore(Settings(_env_file=None), state)
    chat = store.create_conversation("Existing research")
    store.update_memory(chat.id, "Existing researched context", active_subject="McCain")
    store.add_message(chat.id, "assistant", "Previous backgrounder")
    seen = []

    def clarify(**kwargs):
        seen.append(kwargs)
        return "Which market should the update cover?"

    monkeypatch.setattr("backgrounder.workflow.clarification_question", clarify)
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["_editorial_chats"] = state["_editorial_chats"]
    app.session_state["active_conversation_id"] = str(chat.id)
    app.run()
    app.chat_input[0].set_value("Give me an update").run()

    assert not app.exception
    assert seen[0]["conversation_memory"] == "Existing researched context"
    assert any("Which market" in item.value for item in app.markdown)
    assert store.list_conversations()[0].memory_summary == "Existing researched context"
    assert store.list_messages(chat.id)[-1].metadata["pending_research"]["assignment"] == (
        "Give me an update"
    )
