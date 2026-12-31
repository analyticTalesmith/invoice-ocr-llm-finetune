"""The model is always given the document, whether or not the example carries its answer."""
import ast
from pathlib import Path

SOURCE = (Path(__file__).parents[1] / "scripts" / "predict_hf.py").read_text(encoding="utf-8")
FUNCTION = next(n for n in ast.parse(SOURCE).body if getattr(n, "name", "") == "prompt_messages")
scope = {}  # loaded alone: importing the script needs torch and a GPU build
exec(compile(ast.Module([FUNCTION], []), "predict_hf.py", "exec"), scope)
prompt_messages = scope["prompt_messages"]

SYSTEM, USER = {"role": "system", "content": "s"}, {"role": "user", "content": "invoice text"}


def test_answer_is_dropped():
    assert prompt_messages([SYSTEM, USER, {"role": "assistant", "content": "{}"}]) == [SYSTEM, USER]


def test_document_is_kept_when_there_is_no_answer():
    assert prompt_messages([SYSTEM, USER]) == [SYSTEM, USER]
