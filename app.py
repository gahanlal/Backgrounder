import logging
from datetime import UTC
from uuid import UUID

import streamlit as st
from openai import OpenAIError
from postgrest.exceptions import APIError
from pydantic import ValidationError

from backgrounder.chat_store import ConversationStore, make_conversation_title
from backgrounder.citations import (
    cited_source_numbers,
    evidence_for_claim,
    source_numbers_for_claims,
)
from backgrounder.config import get_settings
from backgrounder.documents import build_docx
from backgrounder.llm import LLMConfigurationError
from backgrounder.models import (
    BackgrounderFormat,
    Conversation,
    ConversationMessage,
    PendingResearch,
    ResearchRun,
)
from backgrounder.workflow import clarification_question, run_research

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)

STAGES = {
    "understand_assignment": "Understanding assignment",
    "build_research_plan": "Building research plan",
    "discover_sources": "Discovering sources",
    "retrieve_sources": "Retrieving and extracting source evidence",
    "extract_claims": "Extracting claims",
    "verify_claims": "Assessing claims against source passages",
    "identify_gaps": "Identifying research gaps",
    "fill_gaps": "Researching priority gaps",
    "reassess_gaps": "Reassessing unresolved gaps",
    "compare_sources": "Comparing source accounts",
    "identify_corroboration": "Looking for possible corroborating accounts",
    "create_outline": "Planning the editorial structure",
    "write_backgrounder": "Drafting from assessed claims",
    "review_backgrounder": "Reviewing the draft",
    "assess_coverage": "Checking the draft against the assignment",
    "research_coverage_gaps": "Researching unanswered assignment questions",
}
NEW_CHAT = "__new_chat__"
FORMAT_DESCRIPTIONS = {
    BackgrounderFormat.EDITORIAL: "Use for detailed reporting context and competing perspectives.",
    BackgrounderFormat.MEDIA_KIT: "Use for a brief press-kit overview of an organization or event.",
    BackgrounderFormat.FACT_SHEET: "Use for a quick reference to key facts and figures.",
    BackgrounderFormat.TIMELINE: "Use to present events in chronological order.",
}


def short_title(title: str, limit: int = 48) -> str:
    title = " ".join(title.split())
    return title if len(title) <= limit else title[: limit - 1].rstrip() + "…"


def format_run_for_chat(run: ResearchRun) -> str:
    if run.backgrounder is None:
        parts = [
            f"# Incomplete research packet: {run.specification.subject}",
            "**No backgrounder was approved. This packet requires independent editorial review.**",
            run.draft_failure or "No completed backgrounder is available.",
        ]
        for heading, items in (
            ("Editorial issues", run.review_issues),
            ("Unanswered questions", run.research_gaps),
            ("Checks for the editor", run.review_notes),
            ("Search and retrieval warnings", run.research_warnings),
        ):
            if items:
                parts.append(f"## {heading}")
                parts.extend(f"- {item}" for item in items)
        if run.potential_conflicts:
            parts.append("## Potential conflicts to investigate")
            for conflict in run.potential_conflicts:
                numbers = source_numbers_for_claims(conflict.claim_ids, run.claims, run.sources)
                parts.append(
                    f"- {conflict.description} Sources: "
                    f"{', '.join(f'[{number}]' for number in numbers)}. "
                    f"Follow-up: {conflict.follow_up}"
                )
        if run.corroboration_suggestions:
            parts.append("## Possible corroboration to verify")
            parts.append("These are model suggestions, not proof of independent reporting.")
            for item in run.corroboration_suggestions:
                numbers = source_numbers_for_claims(item.claim_ids, run.claims, run.sources)
                parts.append(
                    f"- {item.note} Sources: {', '.join(f'[{number}]' for number in numbers)}."
                )
        if run.sources:
            parts.append("## Retrieved sources")
            parts.extend(
                f"{index}. [{source.result.title}]"
                f"({source.result.canonical_url or source.result.url})"
                for index, source in enumerate(run.sources, start=1)
            )
        parts.append("See Claim review below for assessed claims and their source passages.")
        return "\n\n".join(parts)
    document = run.backgrounder
    parts = [
        f"# {document.title}",
        f"*{run.output_format.value} · Research cutoff: {document.research_cutoff.isoformat()}*",
        "**AI-assisted research draft — independent human editorial review required.**",
    ]
    uncovered = [item for item in run.question_coverage if item.status != "covered"]
    if uncovered:
        parts.append(
            "**Coverage warning: this draft leaves assignment questions incomplete. "
            "See Research review before relying on it.**"
        )
    parts.append("## Executive summary")

    def add_text(text: str, claim_ids: list[UUID]) -> None:
        numbers = source_numbers_for_claims(claim_ids, run.claims, run.sources)
        citation = " " + ", ".join(f"[{number}]" for number in numbers) if numbers else ""
        parts.append(text + citation)

    if document.summary_paragraphs:
        for paragraph in document.summary_paragraphs:
            add_text(paragraph.text, paragraph.claim_ids)
    else:
        add_text(document.executive_summary, document.executive_summary_claim_ids)
    for section in document.sections:
        parts.append(f"## {section.heading}")
        if section.paragraphs:
            for paragraph in section.paragraphs:
                add_text(paragraph.text, paragraph.claim_ids)
        else:
            add_text(section.body, section.claim_ids)
    cited_numbers = cited_source_numbers(document, run.claims, run.sources)
    if cited_numbers:
        parts.append("## Source register")
        parts.extend(
            f"[{index}] [{source.result.title}]"
            f"({source.result.canonical_url or source.result.url}) — "
            f"{source.result.publisher or 'Publisher unavailable'}; "
            f"source type: {source.source_type.replace('_', ' ')}"
            for index, source in enumerate(run.sources, start=1)
            if index in cited_numbers
        )
    return "\n\n".join(parts)


def prompt_text(
    subject: str,
    assignment: str,
    geography: str | None,
    timeframe: str | None,
    audience: str | None,
    output_format: BackgrounderFormat = BackgrounderFormat.EDITORIAL,
) -> str:
    lines = [f"Subject: {subject}", f"Format: {output_format.value}", f"Assignment: {assignment}"]
    if geography:
        lines.append(f"Geography: {geography}")
    if timeframe:
        lines.append(f"Research period: {timeframe}")
    if audience:
        lines.append(f"Audience: {audience}")
    return "\n".join(lines)


def render_research_review(run: ResearchRun) -> None:
    with st.expander("Editorial QA (not part of the backgrounder)"):
        st.caption(
            "Internal model assessments for an editor. They do not establish factual accuracy "
            "and are intentionally excluded from the downloadable backgrounder."
        )
        if run.backgrounder and run.backgrounder.limitations:
            st.markdown("**Draft limitations**")
            for item in run.backgrounder.limitations:
                st.write(f"- {item}")
        if run.question_coverage:
            st.markdown("**Assignment coverage**")
            for item in run.question_coverage:
                st.write(f"- **{item.status}** — {item.question} {item.note}")
        screened_out = [source for source in run.sources if source.authority_status != "eligible"]
        if screened_out:
            st.markdown("**Excluded or unassessed sources**")
            for source in screened_out:
                st.write(
                    f"- {source.result.title} — {source.authority_status}: "
                    f"{source.authority_reason or 'No source-screening assessment was saved.'}"
                )
        for heading, items in (
            ("Editorial issues", run.review_issues),
            ("Unanswered questions", run.research_gaps),
            ("Checks for the editor", run.review_notes),
            ("Search and retrieval warnings", run.research_warnings),
        ):
            if items:
                st.markdown(f"**{heading}**")
                for item in items:
                    st.write(f"- {item}")
        if run.potential_conflicts:
            st.markdown("**Potential conflicts to investigate**")
            for conflict in run.potential_conflicts:
                numbers = source_numbers_for_claims(conflict.claim_ids, run.claims, run.sources)
                st.write(
                    f"- {conflict.description} Sources: "
                    f"{', '.join(f'[{number}]' for number in numbers)}. "
                    f"Follow-up: {conflict.follow_up}"
                )
        if run.corroboration_suggestions:
            st.markdown("**Possible corroboration to verify**")
            st.caption("Model suggestions, not proof of independent reporting.")
            for item in run.corroboration_suggestions:
                numbers = source_numbers_for_claims(item.claim_ids, run.claims, run.sources)
                st.write(
                    f"- {item.note} Sources: {', '.join(f'[{number}]' for number in numbers)}."
                )

    with st.expander(f"Research plan ({len(run.plan.research_questions)} questions)"):
        if run.research_steps:
            for step in run.research_steps:
                if step.kind == "follow_up":
                    label = f"Follow-up: {step.question}" if step.question else "Follow-up search"
                else:
                    label = step.question or "Additional planned search"
                st.write(f"- {label} — {step.result_count} result(s)")
                st.caption(f"Search: {step.query}")
        else:
            for question in run.plan.research_questions:
                st.write(f"- {question}")

    if run.unavailable_sources:
        with st.expander(f"Unavailable sources ({len(run.unavailable_sources)})"):
            for issue in run.unavailable_sources:
                st.text(f"{issue.hostname}: {issue.reason}")

    with st.expander(f"Sources and extracted evidence ({len(run.sources)})"):
        for index, source in enumerate(run.sources, start=1):
            st.markdown(
                f"**[{index}] [{source.result.title}]"
                f"({source.result.canonical_url or source.result.url})**  \n"
                f"{source.result.publisher or 'Publisher unavailable'} · "
                f"{source.source_type.replace('_', ' ')} · "
                f"{source.result.provider} · Retrieved "
                f"{source.result.retrieved_at.date().isoformat()}"
            )
            if source.retrieval_error:
                st.warning(source.retrieval_error)
            if source.source_type_note:
                st.caption(f"Source provenance assessment: {source.source_type_note}")
            if source.authority_reason:
                st.caption(
                    f"Source screening ({source.authority_status}): {source.authority_reason}"
                )
            for passage in source.passages[:8]:
                st.caption(passage.text)

    with st.expander(f"Claim review ({len(run.claims)})"):
        st.caption("These are model assessments of source support, not independent fact-checks.")
        for claim in run.claims:
            st.markdown(f"**{claim.verification_status} · {claim.claim_type}** — {claim.statement}")
            if claim.attribution:
                st.caption(f"Attribution: {claim.attribution}")
            if claim.assignment_question:
                st.caption(f"Answers: {claim.assignment_question}")
            if claim.event_date_or_period:
                st.caption(f"Event date or period: {claim.event_date_or_period}")
            if claim.geographic_scope:
                st.caption(f"Geographic scope: {claim.geographic_scope}")
            if claim.verification_note:
                st.caption(claim.verification_note)
            for number, source, passages in evidence_for_claim(claim, run.sources):
                st.markdown(
                    f"Source [{number}]: [{source.result.title}]"
                    f"({source.result.canonical_url or source.result.url})"
                )
                for passage in passages:
                    if passage.page_number:
                        st.caption(f"Page {passage.page_number}")
                    for quote in claim.evidence_quotes:
                        if quote.passage_id == passage.id:
                            st.caption(f"Exact source quotation: {quote.text}")
                    st.text(passage.text)

    if run.backgrounder and (
        run.backgrounder.summary_paragraphs
        or any(section.paragraphs for section in run.backgrounder.sections)
    ):
        with st.expander("Evidence by paragraph"):
            claims_by_id = {claim.id: claim for claim in run.claims}
            groups = [("Executive summary", run.backgrounder.summary_paragraphs)] + [
                (section.heading, section.paragraphs) for section in run.backgrounder.sections
            ]
            for heading, paragraphs in groups:
                st.markdown(f"**{heading}**")
                for paragraph in paragraphs:
                    st.write(paragraph.text)
                    for claim_id in paragraph.claim_ids:
                        claim = claims_by_id.get(claim_id)
                        if claim is None:
                            raise ValueError(f"Unknown claim ID: {claim_id}")
                        st.caption(f"{claim.verification_status}: {claim.statement}")
                        for number, source, passages in evidence_for_claim(claim, run.sources):
                            st.markdown(
                                f"[{number}] [{source.result.title}]"
                                f"({source.result.canonical_url or source.result.url})"
                            )
                            for passage in passages:
                                if passage.page_number:
                                    st.caption(f"Page {passage.page_number}")
                                st.text(passage.text)


st.set_page_config(page_title="Editorial Intelligence", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] { max-width: 860px; padding-top: 4rem; }
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        text-align: left;
        justify-content: flex-start;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 0.8rem;
    }
    [data-testid="stChatMessage"] h1 { font-size: 1.75rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
settings = get_settings()

try:
    conversation_store = ConversationStore(settings, st.session_state)
    conversations = conversation_store.list_conversations()
except (APIError, ValueError, RuntimeError) as exc:
    st.error(f"Could not load chats: {exc}")
    st.stop()

if "active_conversation_id" not in st.session_state:
    st.session_state["active_conversation_id"] = (
        str(conversations[0].id) if conversations else NEW_CHAT
    )

with st.sidebar:
    st.markdown("### Editorial Intelligence")
    st.caption("YOUR RESEARCH WORKSPACE")
    if st.button("＋  New chat", use_container_width=True, type="primary"):
        st.session_state["active_conversation_id"] = NEW_CHAT
        st.session_state.pop("research_run", None)
        st.session_state.pop("pending_delete_chat_id", None)
        st.session_state.pop(f"format_{NEW_CHAT}", None)
        st.rerun()

    st.markdown("**Conversations**")
    if not conversation_store.persistent:
        st.info("Chat history is temporary until Supabase persistence is configured.")
    if not conversations:
        st.caption("Your chats will appear here.")
    for item in conversations:
        if st.button(
            short_title(item.title),
            key=f"conversation-{item.id}",
            help=item.title,
            type=(
                "secondary"
                if st.session_state["active_conversation_id"] == str(item.id)
                else "tertiary"
            ),
            use_container_width=True,
        ):
            st.session_state["active_conversation_id"] = str(item.id)
            st.session_state.pop("research_run", None)
            st.session_state.pop("pending_delete_chat_id", None)
            st.rerun()

    selected_chat = next(
        (
            chat
            for chat in conversations
            if str(chat.id) == st.session_state["active_conversation_id"]
        ),
        None,
    )
    if selected_chat:
        st.divider()
        if st.session_state.get("pending_delete_chat_id") == str(selected_chat.id):
            st.warning("Delete this chat and all its messages and memory? This cannot be undone.")
            confirm, cancel = st.columns(2)
            if confirm.button("Delete permanently", key="confirm_delete_chat"):
                try:
                    conversation_store.delete_conversation(selected_chat.id)
                except (APIError, RuntimeError, ValueError) as exc:
                    st.error(f"Could not delete chat: {exc}")
                else:
                    st.session_state["active_conversation_id"] = NEW_CHAT
                    st.session_state.pop("pending_delete_chat_id", None)
                    st.session_state.pop("research_run", None)
                    st.session_state.pop("research_run_conversation_id", None)
                    st.session_state.pop(f"format_{NEW_CHAT}", None)
                    st.rerun()
            if cancel.button("Cancel", key="cancel_delete_chat"):
                st.session_state.pop("pending_delete_chat_id", None)
                st.rerun()
        elif st.button("Delete this chat", use_container_width=True):
            st.session_state["pending_delete_chat_id"] = str(selected_chat.id)
            st.rerun()

active_id_value = st.session_state["active_conversation_id"]
active_conversation: Conversation | None = None
messages: list[ConversationMessage] = []
if active_id_value != NEW_CHAT:
    active_id = UUID(active_id_value)
    active_conversation = conversation_store.get_conversation(active_id)
    if active_conversation is None:
        st.session_state["active_conversation_id"] = NEW_CHAT
        active_id_value = NEW_CHAT
    else:
        messages = conversation_store.list_messages(active_id)

pending_research: PendingResearch | None = None
if messages and "pending_research" in messages[-1].metadata:
    try:
        pending_research = PendingResearch.model_validate(messages[-1].metadata["pending_research"])
    except ValidationError as exc:
        st.error(f"Could not load the pending research request: {exc}")
        st.stop()

memory_warning = st.session_state.get("memory_warning")
if memory_warning and memory_warning["conversation_id"] == active_id_value:
    st.warning(memory_warning["message"])
    st.session_state.pop("memory_warning", None)

if active_conversation:
    st.caption("RESEARCH CHAT")
    st.title(active_conversation.active_subject or short_title(active_conversation.title, 64))
    st.caption("Your conversation and research context stay together in this chat.")
    with st.expander("Chat memory"):
        st.write(
            active_conversation.memory_summary or "Memory will build as you research in this chat."
        )
else:
    st.caption("YOUR RESEARCH WORKSPACE")
    st.title("Start a new backgrounder")
    st.write("Tell us the subject and what you need to know.")
    st.caption("Each chat keeps its own research context for follow-up requests.")

subject = st.text_input(
    "Subject",
    value=(
        pending_research.subject
        if pending_research
        else (active_conversation.active_subject or "")
        if active_conversation
        else ""
    ),
    placeholder="e.g. Nike",
    help="For follow-ups, leave this unchanged to keep the current subject.",
    key=f"subject_{active_id_value}",
    disabled=pending_research is not None,
)
format_options = list(BackgrounderFormat)
last_format = next(
    (
        message.metadata.get("output_format")
        for message in reversed(messages)
        if message.role == "user" and message.metadata.get("output_format") in format_options
    ),
    BackgrounderFormat.EDITORIAL,
)
format_key = f"format_{active_id_value}"
selected_format = BackgrounderFormat(st.session_state.get(format_key, last_format))
st.write("Backgrounder type")
with st.popover(
    selected_format.value,
    help="Choose the intended format for this request. All results require editorial review.",
    disabled=pending_research is not None,
    use_container_width=True,
):
    output_format = st.radio(
        "Backgrounder type",
        options=format_options,
        index=format_options.index(last_format),
        format_func=lambda value: value.value,
        captions=[FORMAT_DESCRIPTIONS[value] for value in format_options],
        key=format_key,
        label_visibility="collapsed",
        disabled=pending_research is not None,
    )
with st.expander("Research settings (optional)"):
    geography = st.text_input(
        "Geography (optional)",
        value=(pending_research.geography or "") if pending_research else "",
        key=f"geography_{active_id_value}",
        disabled=bool(pending_research),
    )
    timeframe = st.text_input(
        "Research period (optional)",
        value=(pending_research.timeframe or "") if pending_research else "",
        key=f"timeframe_{active_id_value}",
        disabled=bool(pending_research),
    )
    audience = st.text_input(
        "Audience (optional)",
        value=(pending_research.audience or "") if pending_research else "Media professionals",
        key=f"audience_{active_id_value}",
        disabled=bool(pending_research),
    )

for message in messages:
    with st.chat_message(message.role):
        if message.role == "user":
            st.text(message.content)
        else:
            st.markdown(message.content)

has_subject = bool(subject.strip() or (active_conversation and active_conversation.active_subject))
if not has_subject:
    st.caption("Enter a subject above to start researching.")

assignment = st.chat_input(
    (
        "Answer the clarification question..."
        if pending_research
        else "Ask a follow-up about this subject..."
        if active_conversation
        else "Describe the backgrounder you need..."
    ),
    key=f"research_request_{active_id_value}",
    disabled=not has_subject,
)

if assignment:
    effective_subject = subject.strip() or (
        active_conversation.active_subject if active_conversation else None
    )
    if not effective_subject or not assignment.strip():
        st.error("Enter a subject and research request to start a chat.")
    else:
        progress = st.status("Research in progress", expanded=True)
        try:
            if active_conversation is None:
                active_conversation = conversation_store.create_conversation(
                    make_conversation_title(effective_subject, assignment)
                )
                st.session_state["active_conversation_id"] = str(active_conversation.id)

            current_id = active_conversation.id
            if pending_research:
                pending = pending_research.model_copy(
                    update={
                        "clarifications": [*pending_research.clarifications, assignment.strip()]
                    }
                )
                request = assignment.strip()
            else:
                pending = PendingResearch(
                    subject=effective_subject,
                    assignment=assignment.strip(),
                    geography=geography.strip() or None,
                    timeframe=timeframe.strip() or None,
                    audience=audience.strip() or None,
                    output_format=output_format,
                )
                request = prompt_text(
                    pending.subject,
                    pending.assignment,
                    pending.geography,
                    pending.timeframe,
                    pending.audience,
                    pending.output_format,
                )
            metadata: dict[str, object] = {"output_format": pending.output_format.value}
            if pending_research:
                metadata["pending_research"] = pending.model_dump(mode="json")
            conversation_store.add_message(current_id, "user", request, metadata=metadata)
            messages = conversation_store.list_messages(current_id)
            research_assignment = pending.assignment
            if pending.clarifications:
                research_assignment += "\nUser clarifications:\n" + "\n".join(
                    f"- {item}" for item in pending.clarifications
                )
            question = clarification_question(
                settings=settings,
                subject=pending.subject,
                assignment=research_assignment,
                conversation_memory=active_conversation.memory_summary,
                conversation_history=messages,
            )
            if question:
                conversation_store.add_message(
                    current_id,
                    "assistant",
                    question,
                    metadata={"pending_research": pending.model_dump(mode="json")},
                )
                progress.update(label="Clarification needed.", state="complete")
                st.rerun()

            run = run_research(
                settings=settings,
                subject=pending.subject,
                assignment=research_assignment,
                geography=pending.geography,
                timeframe=pending.timeframe,
                audience=pending.audience,
                conversation_memory=active_conversation.memory_summary,
                conversation_history=messages,
                on_stage=lambda stage: progress.write(
                    f"Completed: {STAGES.get(stage, stage.replace('_', ' ').title())}"
                ),
                output_format=pending.output_format,
            )
            answer = format_run_for_chat(run)
            conversation_store.add_message(
                current_id,
                "assistant",
                answer,
                metadata={"research_run_version": 1, "research_run": run.model_dump(mode="json")},
            )
            if run.backgrounder is not None or not active_conversation.active_subject:
                try:
                    conversation_store.update_memory(
                        current_id,
                        run.memory_summary
                        if run.backgrounder
                        else active_conversation.memory_summary,
                        active_subject=run.specification.subject
                        if run.backgrounder
                        else effective_subject,
                    )
                except (APIError, RuntimeError, ValueError) as exc:
                    st.session_state["memory_warning"] = {
                        "conversation_id": str(current_id),
                        "message": (
                            f"Research was saved, but chat memory could not be updated: {exc}. "
                            "Later follow-ups may use older memory."
                        ),
                    }
            st.session_state["research_run"] = run
            st.session_state["research_run_conversation_id"] = str(current_id)
            progress.update(
                label=(
                    "Research workflow completed."
                    if run.backgrounder
                    else "Incomplete research packet saved; no backgrounder produced."
                ),
                state="complete" if run.backgrounder else "error",
            )
            st.rerun()
        except LLMConfigurationError as exc:
            progress.update(label="Research could not start.", state="error")
            st.error(str(exc))
        except (APIError, OpenAIError, ValidationError, RuntimeError, ValueError) as exc:
            progress.update(label="Research workflow failed.", state="error")
            st.error(f"Research failed: {exc}")

saved_runs = [
    message
    for message in reversed(messages)
    if message.role == "assistant" and "research_run" in message.metadata
]
run: ResearchRun | None = None
if saved_runs:
    selected_run = st.selectbox(
        "Research history",
        options=saved_runs,
        format_func=lambda message: message.created_at.astimezone(UTC).strftime(
            "Research run · %Y-%m-%d %H:%M UTC"
        ),
        key=f"history_{active_id_value}_{saved_runs[0].id}",
    )
    try:
        if selected_run.metadata.get("research_run_version") != 1:
            raise ValueError("This research run uses an unsupported saved format.")
        run = ResearchRun.model_validate(selected_run.metadata["research_run"])
    except (ValidationError, ValueError) as exc:
        st.error(f"Could not load the saved research: {exc}")
elif (
    active_id_value != NEW_CHAT
    and st.session_state.get("research_run_conversation_id") == active_id_value
):
    run = st.session_state.get("research_run")
if run is not None:
    st.divider()
    cited_count = (
        len(cited_source_numbers(run.backgrounder, run.claims, run.sources))
        if run.backgrounder
        else 0
    )
    st.caption(
        f"{len(run.sources)} retrieved sources · {cited_count} cited sources · "
        f"{len(run.claims)} assessed claims"
    )
    render_research_review(run)
    if run.backgrounder is None:
        st.warning("Incomplete research packet: no backgrounder was approved.")
    else:
        st.download_button(
            "Download latest backgrounder as DOCX",
            data=build_docx(run),
            file_name="backgrounder.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
