from backgrounder.models import ConversationMessage


def build_conversation_context(
    memory_summary: str,
    messages: list[ConversationMessage],
    max_messages: int = 12,
    max_characters: int = 12_000,
) -> str:
    parts: list[str] = []
    if memory_summary.strip():
        parts.append(f"Persistent chat memory:\n{memory_summary.strip()}")

    history = messages[-max_messages:]
    recent_turns = [
        f"{message.role.title()}: {message.content.strip()[:4000]}"
        for message in history
        if message.content.strip()
    ]
    history_text = "\n\n".join(recent_turns)
    if len(history_text) > max_characters:
        history_text = history_text[-max_characters:]
    if history_text:
        parts.append(f"Recent conversation:\n{history_text}")
    return "\n\n".join(parts)
