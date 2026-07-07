"""The critic's scoring rubric.

Kept as a plain constant so it is versioned with the code and visible in
Langfuse traces. Each criterion is scored 1-5.
"""

CRITERIA: list[str] = [
    "correctness",
    "completeness",
    "clarity",
    "reasoning",
    "conciseness",
]

RUBRIC: str = """\
Score each answer on the following criteria, 1 (poor) to 5 (excellent):

1. correctness  — Is the answer factually accurate and free of errors or hallucinations?
2. completeness — Does it fully address every part of the question?
3. clarity      — Is it well structured and easy to follow?
4. reasoning    — Is the logic sound, with claims justified rather than asserted?
5. conciseness  — Is it free of filler and repetition while remaining complete?

For each answer also write 1-3 sentences of notes calling out its single
strongest element and its most important flaw. Finally, rank the answers
from best to worst overall.
"""
