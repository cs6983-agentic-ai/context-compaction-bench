"""Tests for analysis/study/figures.py and the analysis CLI (spec §6.11, plan P6c)."""

import numpy as np
import pandas as pd
import pytest

from analysis.study import figures as fg


# --- Task 1: writers and deterministic figures -------------------------------------------------

def _table():
    return pd.DataFrame({"id": ["A_1", "B|2"], "value": [0.12345, float("inf")],
                         "note": ["50% & #1", ""]})


def test_write_table_writes_three_formats(tmp_path):
    paths = fg.write_table(_table(), tmp_path, "T0_demo", caption="Demo table")
    assert sorted(p.name for p in paths) == ["T0_demo.csv", "T0_demo.md", "T0_demo.tex"]
    back = pd.read_csv(tmp_path / "T0_demo.csv", keep_default_na=False)
    assert back["value"].iloc[0] == pytest.approx(0.12345)
    assert back["id"].tolist() == ["A_1", "B|2"]


def test_write_table_latex_is_escaped_booktabs(tmp_path):
    fg.write_table(_table(), tmp_path, "T0_demo", caption="Demo_table")
    tex = (tmp_path / "T0_demo.tex").read_text()
    for token in (r"\toprule", r"\midrule", r"\bottomrule", r"A\_1", r"50\% \& \#1",
                  r"\caption{Demo\_table}", r"\label{tab:T0_demo}"):
        assert token in tex


def test_write_table_markdown_escapes_pipes(tmp_path):
    fg.write_table(_table(), tmp_path, "T0_demo")
    md = (tmp_path / "T0_demo.md").read_text().splitlines()
    assert md[0].startswith("| id | value | note |")
    assert set(md[1].replace("|", "").replace(" ", "")) <= {"-", ":"}
    assert r"B\|2" in md[3]


def test_write_table_formatted_view(tmp_path):
    """tex/md may show a formatted view while the CSV keeps raw numbers."""
    raw = pd.DataFrame({"x": [0.5]})
    shown = pd.DataFrame({"x (%)": ["50.0"]})
    fg.write_table(raw, tmp_path, "T0_fmt", display=shown)
    assert "50.0" in (tmp_path / "T0_fmt.md").read_text()
    assert pd.read_csv(tmp_path / "T0_fmt.csv")["x"].iloc[0] == 0.5


def _demo_figure():
    fig, ax = fg.new_figure(1)
    ax[0].plot([0.3, 0.5, 0.7], [0.4, 0.5, 0.6], **fg.policy_style("L2"))
    ax[0].set_xlabel("r")
    return fig


def test_save_figure_png_pdf_deterministic(tmp_path):
    a = fg.save_figure(_demo_figure(), tmp_path / "a", "F0")
    b = fg.save_figure(_demo_figure(), tmp_path / "b", "F0")
    assert sorted(p.name for p in a) == ["F0.pdf", "F0.png"]
    for pa, pb in zip(sorted(a), sorted(b)):
        assert pa.read_bytes() == pb.read_bytes()
    assert b"CreationDate" not in (tmp_path / "a" / "F0.pdf").read_bytes()


def test_policy_styles_distinct_without_colour():
    styles = [fg.policy_style(p) for p in fg.POLICIES]
    assert len({s["marker"] for s in styles}) == 4
    assert len({s["linestyle"] for s in styles}) == 4
    assert len({s["color"] for s in styles}) == 4
