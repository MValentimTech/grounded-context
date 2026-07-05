"""Helpers for assembling the USER role content and final chat payload.

`user_prompt` refers to the final benchmark question or task instruction.
`user_message` refers to the full content sent with role=`user`, which may
include contextual evidence, the user prompt itself, and any reiterated blocks.
"""

from __future__ import annotations

from dataclasses import dataclass

from grounded_context.context.shared.text_blocks import (
    join_rendered_blocks,
    render_titled_block,
)


USER_PROMPT_BLOCK_TITLE = "Question"
CONTEXT_BLOCK_TITLE = "Context"


@dataclass(frozen=True)
class UserMessageInput:
    """One USER-message input: user prompt plus optional supporting context."""

    user_prompt: str
    context: str | None = None


def append_no_think_suffix(content: str, disable_thinking: bool) -> str:
    """Append the local no-think suffix when the runtime requests it."""

    if disable_thinking:
        return f"{content}\n\n/no_think"
    return content


def build_context_block(context: str | None) -> str | None:
    """Render the context block when context is available."""

    if not context or not context.strip():
        return None
    return render_titled_block(CONTEXT_BLOCK_TITLE, context.strip())


def build_user_prompt_block(user_prompt: str) -> str:
    """Render the user prompt block."""

    return render_titled_block(USER_PROMPT_BLOCK_TITLE, user_prompt.strip())


def build_user_message_from_blocks(
    *,
    context_blocks: list[str | None],
    user_prompt_blocks: list[str],
    before_context_blocks: list[str] | None = None,
    between_context_and_user_prompt_blocks: list[str] | None = None,
    after_user_prompt_blocks: list[str] | None = None,
) -> str:
    """Join the blocks that compose one structured USER message."""

    return join_rendered_blocks(
        [
            *(before_context_blocks or []),
            *context_blocks,
            *(between_context_and_user_prompt_blocks or []),
            *user_prompt_blocks,
            *(after_user_prompt_blocks or []),
        ]
    )


def build_user_message(prompt_input: UserMessageInput) -> str:
    """Build the USER-role content for one case from context plus user prompt."""

    if not prompt_input.context or not prompt_input.context.strip():
        return prompt_input.user_prompt.strip()
    return build_user_message_from_blocks(
        context_blocks=[build_context_block(prompt_input.context)],
        user_prompt_blocks=[build_user_prompt_block(prompt_input.user_prompt)],
    )


def build_chat_messages(
    *,
    system_message: str | None,
    user_content: str,
    disable_thinking: bool = False,
) -> list[dict[str, str]]:
    """Build the final chat payload with optional system message."""

    messages: list[dict[str, str]] = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append(
        {
            "role": "user",
            "content": append_no_think_suffix(user_content, disable_thinking),
        }
    )
    return messages
