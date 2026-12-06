from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from backgrounder.config import Settings
from backgrounder.models import Conversation, ConversationMessage
from supabase import Client, create_client

LOCAL_CHATS_KEY = "_editorial_chats"


class ConversationStore:
    """Persist chats in Supabase PostgreSQL, or session state when unconfigured."""

    def __init__(self, settings: Settings, session_state: MutableMapping[str, Any]):
        self._session_state = session_state
        self._client: Client | None = None
        self._database_url = (
            settings.database_url.get_secret_value() if settings.database_url else None
        )
        if self._database_url:
            self._validate_database_url(self._database_url)
        has_supabase_url = bool(settings.supabase_url)
        has_service_key = settings.supabase_service_role_key is not None
        if self._database_url is None and has_supabase_url != has_service_key:
            raise ValueError(
                "Set DATABASE_URL (or CS), or set both SUPABASE_URL and "
                "SUPABASE_SERVICE_ROLE_KEY to enable saved chats."
            )
        if self._database_url is None and has_supabase_url and has_service_key:
            self._client = create_client(
                settings.supabase_url,
                settings.supabase_service_role_key.get_secret_value(),
            )
        self._session_state.setdefault(LOCAL_CHATS_KEY, {})

    @property
    def persistent(self) -> bool:
        return self._client is not None or self._database_url is not None

    def list_conversations(self) -> list[Conversation]:
        if self._database_url:
            with self._connect() as connection:
                rows = connection.execute(
                    "select * from public.conversations order by updated_at desc, id desc"
                ).fetchall()
            return [Conversation.model_validate(row) for row in rows]
        if self._client:
            response = (
                self._client.table("conversations")
                .select("*")
                .order("updated_at", desc=True)
                .order("id", desc=True)
                .execute()
            )
            return [Conversation.model_validate(row) for row in response.data]
        chats = self._session_state[LOCAL_CHATS_KEY]
        return sorted(
            (Conversation.model_validate(chat["conversation"]) for chat in chats.values()),
            key=lambda chat: (chat.updated_at, str(chat.id)),
            reverse=True,
        )

    def get_conversation(self, conversation_id: UUID) -> Conversation | None:
        if self._database_url:
            with self._connect() as connection:
                row = connection.execute(
                    "select * from public.conversations where id = %s",
                    (conversation_id,),
                ).fetchone()
            return Conversation.model_validate(row) if row else None
        if self._client:
            response = (
                self._client.table("conversations")
                .select("*")
                .eq("id", str(conversation_id))
                .maybe_single()
                .execute()
            )
            return Conversation.model_validate(response.data) if response.data else None
        chat = self._session_state[LOCAL_CHATS_KEY].get(str(conversation_id))
        return Conversation.model_validate(chat["conversation"]) if chat else None

    def create_conversation(self, title: str) -> Conversation:
        conversation = Conversation(title=title[:160] or "New chat")
        if self._database_url:
            with self._connect() as connection:
                row = connection.execute(
                    "insert into public.conversations (id, title) values (%s, %s) returning *",
                    (conversation.id, conversation.title),
                ).fetchone()
            return Conversation.model_validate(row)
        if self._client:
            response = (
                self._client.table("conversations")
                .insert(conversation.model_dump(mode="json", exclude={"created_at", "updated_at"}))
                .execute()
            )
            return Conversation.model_validate(response.data[0])
        self._session_state[LOCAL_CHATS_KEY][str(conversation.id)] = {
            "conversation": conversation.model_dump(mode="json"),
            "messages": [],
        }
        return conversation

    def delete_conversation(self, conversation_id: UUID) -> None:
        if self._database_url:
            with self._connect() as connection:
                row = connection.execute(
                    "delete from public.conversations where id = %s returning id",
                    (conversation_id,),
                ).fetchone()
                if row is None:
                    raise ValueError("This chat no longer exists.")
            return
        if self._client:
            response = (
                self._client.table("conversations")
                .delete()
                .eq("id", str(conversation_id))
                .execute()
            )
            if not response.data:
                raise ValueError("This chat no longer exists or could not be deleted.")
            return
        chats = self._session_state[LOCAL_CHATS_KEY]
        if str(conversation_id) not in chats:
            raise ValueError("This chat no longer exists.")
        del chats[str(conversation_id)]

    def list_messages(self, conversation_id: UUID) -> list[ConversationMessage]:
        if self._database_url:
            with self._connect() as connection:
                rows = connection.execute(
                    "select * from public.conversation_messages "
                    "where conversation_id = %s order by created_at, id",
                    (conversation_id,),
                ).fetchall()
            return [ConversationMessage.model_validate(row) for row in rows]
        if self._client:
            response = (
                self._client.table("conversation_messages")
                .select("*")
                .eq("conversation_id", str(conversation_id))
                .order("created_at")
                .order("id")
                .execute()
            )
            return [ConversationMessage.model_validate(row) for row in response.data]
        chat = self._session_state[LOCAL_CHATS_KEY].get(str(conversation_id))
        if chat is None:
            return []
        return [ConversationMessage.model_validate(message) for message in chat["messages"]]

    def add_message(
        self,
        conversation_id: UUID,
        role: Literal["user", "assistant"],
        content: str,
        metadata: dict | None = None,
    ) -> ConversationMessage:
        message = ConversationMessage(
            conversation_id=conversation_id,
            role=role,
            content=content,
            metadata=metadata or {},
        )
        if self._database_url:
            with self._connect() as connection:
                row = connection.execute(
                    "insert into public.conversation_messages "
                    "(id, conversation_id, role, content, metadata) "
                    "values (%s, %s, %s, %s, %s) returning *",
                    (
                        message.id,
                        message.conversation_id,
                        message.role,
                        message.content,
                        Jsonb(message.metadata),
                    ),
                ).fetchone()
                connection.execute(
                    "update public.conversations set updated_at = timezone('utc', now()) "
                    "where id = %s",
                    (conversation_id,),
                )
            return ConversationMessage.model_validate(row)
        if self._client:
            row = message.model_dump(
                mode="json",
                exclude={"created_at"},
            )
            response = self._client.table("conversation_messages").insert(row).execute()
            message = ConversationMessage.model_validate(response.data[0])
        else:
            chat = self._session_state[LOCAL_CHATS_KEY].get(str(conversation_id))
            if chat is None:
                raise ValueError(f"Unknown conversation: {conversation_id}")
            chat["messages"].append(message.model_dump(mode="json"))
        self._touch_conversation(conversation_id)
        return message

    def update_memory(
        self,
        conversation_id: UUID,
        summary: str,
        active_subject: str | None = None,
    ) -> None:
        updates: dict[str, Any] = {"memory_summary": summary}
        if active_subject:
            updates["active_subject"] = active_subject
        if self._database_url:
            with self._connect() as connection:
                connection.execute(
                    "update public.conversations "
                    "set memory_summary = %s, "
                    "active_subject = coalesce(%s, active_subject) where id = %s",
                    (summary, active_subject, conversation_id),
                )
            return
        if self._client:
            (
                self._client.table("conversations")
                .update(updates)
                .eq("id", str(conversation_id))
                .execute()
            )
            return
        chat = self._session_state[LOCAL_CHATS_KEY].get(str(conversation_id))
        if chat is None:
            raise ValueError(f"Unknown conversation: {conversation_id}")
        updates["updated_at"] = self._local_updated_at(conversation_id)
        chat["conversation"].update(updates)

    def _touch_conversation(self, conversation_id: UUID) -> None:
        if self._client:
            (
                self._client.table("conversations")
                .update({"updated_at": datetime.now(UTC).isoformat()})
                .eq("id", str(conversation_id))
                .execute()
            )
            return
        chat = self._session_state[LOCAL_CHATS_KEY].get(str(conversation_id))
        if chat is None:
            raise ValueError(f"Unknown conversation: {conversation_id}")
        chat["conversation"]["updated_at"] = self._local_updated_at(conversation_id)

    def _local_updated_at(self, conversation_id: UUID) -> str:
        chat = self._session_state[LOCAL_CHATS_KEY].get(str(conversation_id))
        if chat is None:
            raise ValueError(f"Unknown conversation: {conversation_id}")
        previous = datetime.fromisoformat(chat["conversation"]["updated_at"])
        return max(datetime.now(UTC), previous + timedelta(microseconds=1)).isoformat()

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        if not self._database_url:
            raise RuntimeError("DATABASE_URL is not configured.")
        try:
            with psycopg.connect(self._database_url, row_factory=dict_row) as connection:
                yield connection
        except psycopg.OperationalError as error:
            raise RuntimeError(
                "Could not connect to Supabase PostgreSQL. Check the database URI and "
                "network access; never paste credentials into chat."
            ) from error
        except psycopg.Error as error:
            if error.sqlstate == "42P01":
                raise RuntimeError(
                    "The chat tables are missing. Apply "
                    "supabase/migrations/001_initial_schema.sql first."
                ) from error
            raise RuntimeError(
                "Supabase PostgreSQL rejected a chat operation. Check the migration and "
                "database permissions."
            ) from error

    @staticmethod
    def _validate_database_url(database_url: str) -> None:
        if "YOUR-DATABASE-PASSWORD" in database_url.upper():
            raise ValueError(
                "CS still contains the example password placeholder. Replace it with the "
                "actual database password and remove the square brackets."
            )
        authority = database_url.split("://", maxsplit=1)[-1].split("/", maxsplit=1)[0]
        user_info = authority.rsplit("@", maxsplit=1)[0]
        if "[" in user_info or "]" in user_info:
            raise ValueError(
                "CS contains literal square brackets in the credentials. Replace any "
                "password placeholder, remove its brackets, and percent-encode special "
                "characters in the actual password."
            )
        try:
            parsed = urlsplit(database_url)
            host = parsed.hostname
        except ValueError as error:
            raise ValueError(
                "CS must be a valid PostgreSQL URI. Replace the password placeholder and "
                "percent-encode special characters in the password."
            ) from error
        if parsed.scheme not in {"postgres", "postgresql"} or not host:
            raise ValueError(
                "CS must be a complete PostgreSQL URI with a real password; percent-encode "
                "special characters and remove template brackets."
            )


def make_conversation_title(subject: str, assignment: str) -> str:
    title = f"{subject.strip()} — {assignment.strip()}" if subject.strip() else assignment.strip()
    return title[:157].rstrip() + "..." if len(title) > 160 else title or "New chat"
