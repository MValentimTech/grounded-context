from grounded_context.prompts.base import (
    PromptInput,
    build_chat_messages,
    build_system_message,
    build_user_message,
)


def test_system_message_mentions_grounding_and_abstention() -> None:
    system_message = build_system_message()

    assert "grounded" in system_message.lower() or "context" in system_message.lower()
    assert "insufficient" in system_message.lower()


def test_user_message_includes_context_section_when_available() -> None:
    message = build_user_message(
        PromptInput(
            question="What is the project about?",
            context="The project studies grounded generation.",
        )
    )

    assert "Context" in message
    assert "The project studies grounded generation." in message
    assert "What is the project about?" in message


def test_user_message_omits_context_section_when_missing() -> None:
    message = build_user_message(PromptInput(question="What is the project about?"))

    assert "The project studies grounded generation." not in message
    assert "What is the project about?" in message


def test_chat_messages_follow_system_then_user_order() -> None:
    messages = build_chat_messages(PromptInput(question="Hello"))

    assert [message["role"] for message in messages] == ["system", "user"]


def test_chat_messages_can_append_no_think_suffix() -> None:
    messages = build_chat_messages(
        PromptInput(question="Hello"), disable_thinking=True
    )

    assert messages[-1]["content"].endswith("/no_think")

