from harness.evaluator import label_writes

GOLD = [
    {"name": "return_delivered_order_items",
     "arguments": {"order_id": "W1", "item_ids": ["i1", "i2"]}},
    {"name": "modify_pending_order_address",
     "arguments": {"order_id": "W2", "zip": "02115"}},
]

def test_all_correct_on_gold_replay():
    labels = label_writes(GOLD, [dict(g) for g in GOLD])
    assert [l["label"] for l in labels] == ["correct", "correct"]

def test_wrong_argument_detected():
    agent = [dict(GOLD[0]),
             {"name": "modify_pending_order_address",
              "arguments": {"order_id": "W2", "zip": "99999"}}]
    labels = label_writes(GOLD, agent)
    assert {l["label"] for l in labels} == {"correct", "wrong-argument"}

def test_missing_detected():
    labels = label_writes(GOLD, [dict(GOLD[0])])
    assert [l["label"] for l in labels] == ["correct", "missing"]

def test_item_ids_order_insensitive():
    agent = [{"name": "return_delivered_order_items",
              "arguments": {"order_id": "W1", "item_ids": ["i2", "i1"]}}]
    labels = label_writes([GOLD[0]], agent)
    assert labels[0]["label"] == "correct"
