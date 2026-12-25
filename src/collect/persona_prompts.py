"""Persona prompts of Book2Dial: v1 is copied verbatim from the paper's code, v2 adds group rules.

Source: ``Persona_models/Persona_{high,medium,low}_info_final.py`` (Wang et al.,
ACL 2024 Findings, https://github.com/eth-lre/book2dial, CC BY-SA 4.0).
The v1 prompt text is unchanged; only the code around it was restructured so that
one module serves all three info levels. The three original files differ only in
the student prompt:

    high   : section title, subsection title, summary, bold terms,
             learning objectives, concepts, introduction
    medium : section title, subsection title, summary
    low    : section title, subsection title

The teacher prompt is identical in the three files.
``python -m src.collect.generate_dialogs --check-prompts`` compares these
functions with the original ones.

``persona_v2`` is the v1 prompt followed by the group's own rules (``STUDENT_RULES_V2``,
``TEACHER_RULES_V2``). In trials, recent models given v1 asked long questions about what the
subsection covers, and the teacher could only answer that the topic is not discussed.
"""
from __future__ import annotations

PROMPT_VERSIONS = ("persona_v1", "persona_v2")
DEFAULT_PROMPT_VERSION = "persona_v1"
INFO_LEVELS = ("high", "medium", "low")

# Written by the group, not part of the paper's prompts.
STUDENT_RULES_V2 = (
    "\n\nAdditional rules (where they differ from the instructions above, follow these rules):\n"
    "- Every question must be about the topic named in the Subsection Title. The summary, bold terms, learning "
    "objectives, concepts and introduction describe the whole chapter, so most of them belong to other subsections. "
    "Do not ask about those other topics.\n"
    "- Ask one short question of at most 25 words about the topic itself, like a student who wants to learn it: what "
    "it is, how it works or why it matters.\n"
    "- Pick a point that the teacher has mentioned but you have not asked about yet. Ask at most two questions in a row "
    "about the same point. Do not repeat an earlier question in other words.\n"
    "- Do not ask for details that a short textbook passage is unlikely to give, such as product names, algorithms "
    "or technical terms that have not appeared yet.\n"
    "- Do not ask whether something is covered or discussed. Do not mention the subsection, the summary, the bold "
    "terms, the learning objectives or the teacher.\n"
    "- If the last answer said that something is not explained, return to a point that the teacher did explain.\n"
    "- Write plain text without quotation marks around the question."
)
TEACHER_RULES_V2 = (
    "\n\nAdditional rules (where they differ from the instructions above, follow these rules):\n"
    "- Use only facts stated in the Subsection Content. The other fields describe the whole chapter and are background "
    "only. Do not add facts, examples, causes or consequences that the Subsection Content does not state.\n"
    "- Answer directly in 1 to 4 plain sentences. Do not mention the subsection or the text, and do not use Markdown, "
    "lists, LaTeX or quotation marks around the answer.\n"
    "- Only if the Subsection Content does not contain the answer, reply with exactly this sentence and nothing else: "
    "This is not explained here."
)


def section_fields(section: dict) -> dict:
    """Extract the prompt fields from one textbook subsection, as the original code does."""
    return {
        "chapter_title": section["title"],
        "section_title": section["section_title"],
        "context": section["paragraphs"][0]["context"],
        "chapter_summary": section["chapter_summary"],
        "bold_terms": ", ".join(term.strip() for term in section["bold_terms"]),
        "learning_objectives": ", ".join(
            objective.strip() for objective in section["chapter_learning_objectives"]
        ),
        "concepts": ", ".join(concept["name"].strip() for concept in section["chapter_concept"]),
        "introduction": section["chapter_introduction"],
    }


def format_history(pairs: list[tuple[str, str]]) -> str:
    """Build ``previous_conversation`` exactly like the original loop."""
    return "".join(f"\nStudent: {q}\nTeacher: {a}" for q, a in pairs)


def _check_version(version: str) -> None:
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"prompt version must be one of {PROMPT_VERSIONS}, got {version!r}")


def student_prompt(f: dict, previous_conversation: str, info_level: str = "high",
                   version: str = DEFAULT_PROMPT_VERSION) -> str:
    """Prompt 1 (student). ``f`` comes from :func:`section_fields`."""
    if info_level not in INFO_LEVELS:
        raise ValueError(f"info_level must be one of {INFO_LEVELS}, got {info_level!r}")
    _check_version(version)
    info = (
        f"1. **Section Title:** {f['chapter_title']}\n"
        f"2. **Subsection Title:** {f['section_title']}\n"
    )
    if info_level in ("high", "medium"):
        info += f"3. **Section Summary:** {f['chapter_summary']}\n"
    if info_level == "high":
        info += (
            f"4. **Bold Terms in Section:** {f['bold_terms']}\n"
            f"5. **Learning Objectives:** {f['learning_objectives']}\n"
            f"6. **Concepts in Section:** {f['concepts']}\n"
            f"7. **Section Introduction:** {f['introduction']}\n\n"
        )
    return (
        "Task: You are a student preparing to ask questions about a textbook subsection to a teacher. "
        "Your goal is to uncover the key information from this subsection. Based on the teacher's responses, "
        "you'll further inquire to get a comprehensive understanding. Make sure to ask specific questions about "
        "the subsection's content and avoid repeating queries from prior discussions.\n\n"
        "Information Provided:\n"
        f"{info}"
        "Previous Conversation:\n"
        f"{previous_conversation}\n\n"
        "*Note:* Frame your questions considering the information above and ensure they're relevant to the content. Do not ask question about information you already have. Only ask one question at a time.\n\n"
        "Expected Output: Please phrase your question as a string."
    ) + (STUDENT_RULES_V2 if version == "persona_v2" else "")


def teacher_prompt(f: dict, previous_conversation: str, question: str,
                   version: str = DEFAULT_PROMPT_VERSION) -> str:
    """Prompt 2 (teacher). Always sees the full subsection text and formatting."""
    _check_version(version)
    return (
        "Task: You are a teacher preparing to answer a student's question about a subsection of a textbook. "
        f"The student's question is: {question}. Provide a concise, specific response, ensuring it's not a summary and "
        "distinct from any previous answers you've given.\n\n"
        "Information Provided:\n"
        f"1. **Section Title:** {f['chapter_title']}\n"
        f"2. **Subsection Title:** {f['section_title']}\n"
        f"3. **Subsection Content:** {f['context']}\n"
        f"4. **Section Summary:** {f['chapter_summary']}\n"
        f"5. **Bold Terms in Section:** {f['bold_terms']}\n"
        f"6. **Learning Objectives:** {f['learning_objectives']}\n"
        f"7. **Concepts in Section:** {f['concepts']}\n"
        f"8. **Section Introduction:** {f['introduction']}\n\n"
        "Previous Conversation:\n"
        f"{previous_conversation}\n\n"
        "*Note:* When crafting your response, consider all the information above. Be sure your answer directly "
        "addresses the student's question and is not a repetition of prior information.\n\n"
        "Expected Output: Please phrase your answer as a string."
    ) + (TEACHER_RULES_V2 if version == "persona_v2" else "")
