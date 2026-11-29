"""Turn examples into chat-formatted training text (pure Python, tested on the Mac)."""

import random
from collections.abc import Sequence
from typing import Any

from toolsense.prompting import ChatTokenizer, training_messages
from toolsense.schema import Example


def smoke_subset(examples: Sequence[Example], n: int, seed: int) -> list[Example]:
    """A fixed random subset for smoke runs."""
    if n >= len(examples):
        return list(examples)
    return random.Random(seed).sample(list(examples), n)


def sft_texts(examples: Sequence[Example], tokenizer: ChatTokenizer) -> list[dict[str, Any]]:
    """Render each example (prompt plus gold answer) with the model's chat template."""
    records = []
    for ex in examples:
        text = tokenizer.apply_chat_template(training_messages(ex), tokenize=False)
        if not isinstance(text, str):
            raise TypeError("apply_chat_template must return a string when tokenize=False")
        records.append({"id": ex.id, "text": text})
    return records
