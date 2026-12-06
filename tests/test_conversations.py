import pytest

from backgrounder.chat_store import ConversationStore, make_conversation_title
from backgrounder.config import Settings
from backgrounder.memory import build_conversation_context
from backgrounder.models import ConversationMessage


def test_local_conversations_keep_history_and_memory_separate() -> None:
    store = ConversationStore(Settings(_env_file=None), {})
    first = store.create_conversation("Nike research")
    second = store.create_conversation("Another topic")
    store.add_message(first.id, "user", "Research Nike.")
    store.update_memory(first.id, "The active subject is Nike.", active_subject="Nike")

    assert store.list_messages(first.id)[0].content == "Research Nike."
    assert store.get_conversation(first.id).memory_summary == "The active subject is Nike."
    assert store.list_messages(second.id) == []
    assert [item.id for item in store.list_conversations()] == [first.id, second.id]


def test_delete_conversation_removes_only_selected_history() -> None:
    store = ConversationStore(Settings(_env_file=None), {})
    first = store.create_conversation("First")
    second = store.create_conversation("Second")
    store.add_message(first.id, "user", "Remove this")
    store.update_memory(first.id, "Private memory")
    store.add_message(second.id, "user", "Keep this")

    store.delete_conversation(first.id)

    assert store.get_conversation(first.id) is None
    assert store.list_messages(first.id) == []
    assert store.list_messages(second.id)[0].content == "Keep this"
    with pytest.raises(ValueError, match="no longer exists"):
        store.delete_conversation(first.id)


def test_conversation_context_includes_memory_and_only_recent_messages() -> None:
    messages = [
        ConversationMessage(
            conversation_id="7e7cbd95-5e8e-4e31-b3bc-b0c0d2f3d9ee",
            role="user",
            content="Older request.",
        ),
        ConversationMessage(
            conversation_id="7e7cbd95-5e8e-4e31-b3bc-b0c0d2f3d9ee",
            role="assistant",
            content="Recent response.",
        ),
    ]

    context = build_conversation_context("Current subject: Nike.", messages, max_messages=1)

    assert "Current subject: Nike." in context
    assert "Recent response." in context
    assert "Older request." not in context


def test_conversation_title_is_bounded() -> None:
    title = make_conversation_title("Subject", "x" * 200)

    assert len(title) <= 160
    assert title.startswith("Subject")


def test_database_url_rejects_unreplaced_template_password() -> None:
    with pytest.raises(ValueError, match="example password placeholder"):
        ConversationStore._validate_database_url(
            "postgresql://postgres:[YOUR-DATABASE-PASSWORD]@db.example.test:5432/postgres"
        )


def test_database_url_rejects_unescaped_brackets_in_credentials() -> None:
    with pytest.raises(ValueError, match="literal square brackets"):
        ConversationStore._validate_database_url(
            "postgresql://postgres:secret[chars]@db.example.test:5432/postgres"
        )
