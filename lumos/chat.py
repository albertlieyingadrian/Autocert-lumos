"""Multi-turn prompts as chat messages.

A Lumos spec writes a conversation as one transcript string (the paper's
convention), and the model wrappers send it as a list of chat messages, the
way C3LLM keeps its dialogue history: each user turn is a user message and
each earlier reply is an assistant message.

    "Human: q1\\nAssistant: "                           -> [user q1]
    "Human: q1\\nAssistant: r1\\nHuman: q2\\nAssistant: " -> [user q1, assistant r1, user q2]

A prompt that does not have this form (it must start with "Human: " and end
with "\\nAssistant: ") is sent as a single user message, unchanged.
"""

import re
from typing import Dict, List

HUMAN = "Human: "
ASSISTANT = "\nAssistant: "
NEXT_HUMAN = "\nHuman: "
_MARKER = re.compile(r"\nAssistant: |\nHuman: ")


def is_transcript(prompt: str) -> bool:
    return prompt.startswith(HUMAN) and prompt.endswith(ASSISTANT)


def to_messages(prompt) -> List[Dict[str, str]]:
    """The chat messages for `prompt`: the turns of a transcript, or one user message."""
    prompt = str(prompt)
    if not is_transcript(prompt):
        return [{"role": "user", "content": prompt}]
    body = prompt[len(HUMAN):-len(ASSISTANT)]
    parts = _MARKER.split(body)
    markers = _MARKER.findall(body)
    # Turns alternate user, assistant, user, ..., user.
    expected = [ASSISTANT if i % 2 == 0 else NEXT_HUMAN for i in range(len(markers))]
    if markers != expected:
        raise ValueError(
            "the transcript's turns do not alternate between 'Human: ' and 'Assistant: ' "
            "(a reply or question probably contains one of these markers on a new line)"
        )
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": text} for i, text in enumerate(parts)]
