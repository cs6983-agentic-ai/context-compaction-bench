"""Leaf context packets, pure (spec §6.12): self-contained, escaped, blind, deterministic."""

from analysis.annotate import annotate as an

EVIL = '<script>alert("x")</script>&'


def packet(**over):
    item = {
        "item_id": "L007",
        "domain": "retail",
        "task": "5",
        "gold_index": 0,
        "leaf_index": 1,
        "tool": "modify_x",
        "leaf": "item_ids[0]",
        "value": EVIL,
        "label": "derived",
        "stratum": "derived",
        "user_fuzzy": False,
        "tool_source": None,
    }
    item.update(over)
    write = {"name": "modify_x", "arguments": {"order_id": "#W1", "item_ids": [EVIL, "2"]}}
    instructions = [("Reason for call", "I want " + EVIL), ("Known info", "zip 12345")]
    outputs = [
        {
            "section": "preload",
            "tool": "get_order_details",
            "arguments": {"order_id": "#W1"},
            "output": '{"note": "' + EVIL.replace('"', "'") + '"}',
        },
        {
            "section": "gold",
            "tool": "get_product_details",
            "arguments": {"product_id": "9"},
            "output": "not json <b>",
        },
        {"section": "gold", "tool": "modify_x", "arguments": {}, "output": None},
    ]
    return an.leaf_packet(item, instructions, write, outputs)


def test_leaf_packet_escapes_everything_and_has_no_script():
    page = packet()
    assert "<script" not in page.lower()
    assert "&lt;script&gt;" in page
    assert "not json &lt;b&gt;" in page
    assert "http" not in page.replace("http-equiv", "")  # no external assets


def test_leaf_packet_shows_value_leaf_write_instructions_and_records():
    page = packet()
    assert 'id="value"' in page and 'id="write"' in page and 'id="instructions"' in page
    assert 'id="records"' in page
    assert "item_ids[0]" in page and "Reason for call" in page and "zip 12345" in page
    assert page.count('class="target"') == 1  # the labelled row is marked
    assert "get_order_details" in page and "get_product_details" in page
    assert "2024-05-15" in page  # τ²'s "today" for "tomorrow"


def test_leaf_packet_is_blind_and_deterministic():
    a = packet(label="derived", stratum="derived", user_fuzzy=False, tool_source=None)
    b = packet(label="tool", stratum="tool-preload", user_fuzzy=True, tool_source="preload")
    assert a == b  # automatic labels never shown
    assert a == packet()
