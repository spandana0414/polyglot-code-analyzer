from src.chunker import build_cards, count_tokens, pack_into_batches
from src.java_parser import ClassFact


def make_class(name: str, n_methods: int = 1) -> ClassFact:
    return ClassFact(
        name=name,
        kind="class",
        package="com.example",
        file_path=f"{name}.java",
        extends=None,
        implements=[],
        annotations=[],
        fields=["String id"],
        methods=[],
    )


def test_count_tokens_returns_positive_int():
    assert count_tokens("public class Foo {}") > 0


def test_build_cards_produces_one_card_per_class():
    classes = [make_class("A"), make_class("B"), make_class("C")]
    cards = build_cards(classes)
    assert len(cards) == 3
    assert all(c.token_count > 0 for c in cards)


def test_pack_into_batches_respects_budget():
    classes = [make_class(f"Class{i}") for i in range(20)]
    cards = build_cards(classes)
    # force a tiny budget so multiple classes must span multiple batches
    per_card_tokens = cards[0].token_count
    budget = per_card_tokens * 3  # roughly 3 classes per batch
    batches = pack_into_batches(cards, token_budget=budget)

    assert len(batches) > 1
    for batch in batches:
        # every batch must respect the budget, EXCEPT a lone oversized card
        if len(batch.cards) > 1:
            assert batch.token_count <= budget


def test_pack_into_batches_never_drops_a_class():
    classes = [make_class(f"Class{i}") for i in range(15)]
    cards = build_cards(classes)
    batches = pack_into_batches(cards, token_budget=9999)
    total_cards = sum(len(b.cards) for b in batches)
    assert total_cards == 15


def test_oversized_single_class_gets_its_own_truncated_batch():
    huge = make_class("HugeClass")
    huge.fields = [f"String field{i}" for i in range(500)]  # force large card
    cards = build_cards([huge])
    batches = pack_into_batches(cards, token_budget=10)
    assert len(batches) == 1
    assert "truncated" in batches[0].cards[0].text
