"""The one place that maps contract `noul` questions to Nimble's schema (used by the server and by training data).

Contract type `noul` = Nimble type `boolean`; the question text becomes the field description.
"""

# Contract 1.2, section 1: the question the bot asks and the model is trained on.
REACH_1R_NAME = "reach_1r"
REACH_1R_INSTRUCTIONS = ("Дойдёт ли цена до +1R (один размер стопа в сторону прибыли) раньше, чем до stop-loss, "
                         "в течение горизонта сигнала?")


def reach_1r_question() -> dict:
    return {REACH_1R_NAME: {"type": "noul", "instructions": REACH_1R_INSTRUCTIONS}}


def questions_to_schema(questions):
    """Contract noul questions -> Nimble schema. Returns (schema, None) or (None, error message)."""
    if not isinstance(questions, dict) or not questions:
        return None, "questions must be a non-empty object"
    schema = {}
    for name, question in questions.items():
        if not isinstance(name, str) or not name.strip():
            return None, "question names must be non-empty strings"
        if not isinstance(question, dict):
            return None, f"{name}: question must be an object"
        qtype = question.get("type")
        if qtype != "noul":
            return None, f"{name}: question type {qtype!r} is unsupported in v0 (only 'noul')"
        instructions = question.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            return None, f"{name}: instructions must be a non-empty string"
        schema[name] = {"type": "boolean", "description": instructions}
    return schema, None
