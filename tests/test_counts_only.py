"""Scripts that read DocILE must not print its text when they crash."""
import re
from pathlib import Path

import pytest
from counts_only import run_counts_only

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def test_a_crash_prints_its_type_and_place_but_never_its_message(capsys):
    def main():
        raise ValueError("Acme Widgets Ltd owes 1,250.00")

    with pytest.raises(SystemExit) as stopped:
        run_counts_only(main)
    printed = capsys.readouterr()
    assert stopped.value.code == 1
    assert "ValueError" in printed.out and "test_counts_only.py" in printed.out
    assert "Acme" not in printed.out + printed.err
    assert stopped.value.__suppress_context__  # a chained traceback would show the message


def test_every_script_that_reads_docile_is_guarded():
    unguarded = []
    for path in sorted(SCRIPTS.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        if re.search(r"docile|derived", source) and not re.search(r"run_counts_only\(main\)|except Exception", source):
            unguarded.append(path.name)
    assert unguarded == []
