"""Provenance text matching and CustomerIndex on plain data (spec §6.10, §14). No τ²."""

from harness.evaluation.provenance import (
    in_text,
    is_low_info,
    label_leaf,
    leaf_values,
    norm_num,
    norm_text,
    text_index,
)


def test_norm_text_and_num():
    assert norm_text("  Hello \n  World ") == "hello world"
    assert norm_num("1,250.50") == "1250.5"
    assert norm_num("$500.00") == "500"
    assert norm_num(500.0) == "500"
    assert norm_num("19.999") == "20"
    assert norm_num("abc") is None


def test_exact_match_respects_word_boundaries_and_hash():
    idx = text_index("Your order #W1234567 for Mia Garcia, zip 80217; pay $1,200.")
    assert in_text("W1234567", idx)
    assert in_text("#w1234567", idx)
    assert in_text("mia", idx)
    assert not in_text("mi", idx)
    assert in_text(1200, idx) and in_text("1200.00", idx)
    assert not in_text(120, idx)
    assert not in_text(True, idx)
    assert not in_text("", idx)


def test_numbers_match_whole_numbers_only():
    idx = text_index("call me at 12345 about 3 bags")
    assert in_text(3, idx)
    assert not in_text(234, idx)


def test_fuzzy_dates_and_enums():
    idx = text_index("I fly on May 26 one way, then 5/28, and back tomorrow; 3 June too.")
    for v in ("2024-05-26", "one_way", "2024-05-28", "2024-05-16", "2024-06-03"):
        assert not in_text(v, idx), v
        assert in_text(v, idx, fuzzy=True), v
    assert not in_text("2024-05-27", idx, fuzzy=True)
    assert in_text("round-trip", text_index("a round-trip please"), fuzzy=True)
    assert in_text("round_trip", text_index("a round-trip please"), fuzzy=True)


def test_leaf_values_takes_keys_values_and_numbers():
    vals = leaf_values({"#W1": {"Price": "$1,000", "ok": True, "n": None}, "xs": [2, "A b"]})
    assert {"w1", "price", "$1,000", "num:1000", "ok", "true", "xs", "2", "num:2", "a b"} <= vals
    assert "num:1" not in vals  # bools get no number key
    assert "none" not in vals  # None is skipped


def test_low_info():
    assert is_low_info("insurance", "yes")
    assert is_low_info("cabin", "business")
    assert is_low_info("total_baggages", 2)
    assert is_low_info("x", False)
    assert not is_low_info("amount", 5)
    assert not is_low_info("total_baggages", 11)
    assert not is_low_info("payment_id", "credit_card_1")


def test_label_leaf_categories_and_tool_source():
    idx = text_index("My name is Ann; my zip is 12345.")
    pre, gold_reads, other = {"ann", "num:12345"}, {"hat001"}, {"hat002"}

    def lab(arg, v):
        return label_leaf(arg, v, idx, preload=pre, gold_reads=gold_reads, other=other)

    assert lab("first_name", "Ann")["label"] == "both"
    assert lab("first_name", "Ann")["tool_source"] == "preload"
    assert lab("zip", "12345")["label"] == "both"
    assert lab("flight_number", "HAT001") | {} == {
        "label": "tool",
        "user_exact": False,
        "user_fuzzy": False,
        "in_tool_gold_reads": True,
        "in_tool": True,
        "low_info": False,
        "tool_source": "fetched",
    }
    assert lab("flight_number", "HAT002")["tool_source"] == "fetched"
    assert not lab("flight_number", "HAT002")["in_tool_gold_reads"]
    r = lab("last_name", "Lee")
    assert (r["label"], r["tool_source"]) == ("derived", None)
    assert lab("city", "name")["label"] == "user"


# ------------------------------------------------------------------------- CustomerIndex
AIRLINE_DB = {
    "users": {
        "ann_1": {
            "user_id": "ann_1",
            "reservations": ["AAA111", "BBB222"],
            "payment_methods": {
                "credit_card_1": {"source": "credit_card", "id": "credit_card_1"},
                "gift_card_2": {"source": "gift_card", "id": "gift_card_2", "amount": 500.0},
            },
        },
        "bob_2": {
            "user_id": "bob_2",
            "reservations": ["CCC333"],
            "payment_methods": {"credit_card_9": {"source": "credit_card", "id": "credit_card_9"}},
        },
    },
    "reservations": {
        "AAA111": {
            "reservation_id": "AAA111",
            "user_id": "ann_1",
            "status": None,
            "flights": [{"flight_number": "HAT001", "date": "2024-05-20", "price": 500}],
        },
        "BBB222": {
            "reservation_id": "BBB222",
            "user_id": "ann_1",
            "flights": [{"flight_number": "HAT002", "date": "2024-05-20", "price": 90}],
        },
        "CCC333": {
            "reservation_id": "CCC333",
            "user_id": "bob_2",
            "flights": [{"flight_number": "HAT003", "date": "2024-05-21", "price": 70}],
        },
    },
    "flights": {},
}

RETAIL_DB = {
    "users": {
        "cy_3": {
            "user_id": "cy_3",
            "orders": ["#W1"],
            "payment_methods": {"paypal_7": {"source": "paypal", "id": "paypal_7"}},
        }
    },
    "orders": {
        "#W1": {
            "order_id": "#W1",
            "user_id": "cy_3",
            "items": [{"item_id": "111", "product_id": "P", "price": 10.5}],
        },
        "#W2": {
            "order_id": "#W2",
            "user_id": "zz_9",
            "items": [{"item_id": "333", "product_id": "Q", "price": 3.0}],
        },
    },
    "products": {
        "P": {
            "product_id": "P",
            "variants": {
                "111": {"item_id": "111", "options": {"color": "red"}, "price": 10.5},
                "222": {"item_id": "222", "options": {"color": "blue"}, "price": 11},
            },
        },
        "Q": {
            "product_id": "Q",
            "variants": {"333": {"item_id": "333", "options": {"color": "red"}, "price": 3.0}},
        },
    },
}


def test_customer_index_airline_records_and_lookup():
    from harness.evaluation.provenance import CustomerIndex

    ix = CustomerIndex.build("airline", AIRLINE_DB, "ann_1")
    assert set(ix.records) == {
        ("reservation", "AAA111"),
        ("reservation", "BBB222"),
        ("payment_method", "credit_card_1"),
        ("payment_method", "gift_card_2"),
    }
    assert ix.records_with("HAT002") == {("reservation", "BBB222")}
    assert ix.records_with("2024-05-20") == {("reservation", "AAA111"), ("reservation", "BBB222")}
    assert (
        ix.records_with("500")
        == ix.records_with(500.0)
        == {("reservation", "AAA111"), ("payment_method", "gift_card_2")}
    )
    assert ix.records_with(" HAT001 ") == {("reservation", "AAA111")}
    assert ix.records_with("HAT003") == frozenset()  # another customer's reservation
    assert ix.records_with("credit_card_9") == frozenset()
    assert ix.records_with(None) == frozenset()


def test_customer_index_retail_orders_payments_and_variants():
    from harness.evaluation.provenance import CustomerIndex

    ix = CustomerIndex.build("retail", RETAIL_DB, "cy_3")
    assert set(ix.records) == {
        ("order", "#W1"),
        ("payment_method", "paypal_7"),
        ("item", "111"),
        ("item", "222"),
    }
    assert ix.records_with("111") == {("order", "#W1"), ("item", "111")}
    assert ix.records_with("222") == {("item", "222")}
    assert ix.records_with("blue") == {("item", "222")}
    assert ix.records_with("333") == frozenset()  # product not in the customer's orders
    assert ix.records_with("#W2") == frozenset()
