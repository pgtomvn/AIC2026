"""CPU-only bilingual browser split suggestions, independent of model availability."""

from __future__ import annotations

import pytest

from src.query.vbs_decomposition import Decomposition, LocalDecomposer, split_local


def test_html_placeholder_and_incremental_refinement_never_call_a_model(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Local split must not require an HTTP request")

    monkeypatch.setattr(LocalDecomposer, "_request", forbidden)
    first = "a chef adds seasoning to a pot of pork ribs"
    second = "then green bananas go into the pot"
    pair = Decomposition("ordered", (first, "green bananas go into the pot"))
    assert split_local(first, refinement=second) == pair
    assert split_local(first, refinement=f"{first} {second}") == pair
    assert split_local(first, refinement=second + "\nNo onions.") == Decomposition(
        "ordered", pair.parts, "No onions."
    )
    assert split_local(first, refinement=first) == split_local(first)


@pytest.mark.parametrize(
    ("query", "events"),
    [
        (
            "Mở cửa rồi bước vào, tiếp theo ngồi xuống, cuối cùng tắt đèn.",
            ("Mở cửa", "bước vào", "ngồi xuống", "tắt đèn"),
        ),
        (
            "First a dog jumps. Next, it lands. Then it runs. Finally, it stops.",
            ("a dog jumps", "it lands", "it runs", "it stops"),
        ),
        ("Chị ấy ngồi xuống sau khi đóng cửa.", ("đóng cửa", "Chị ấy ngồi xuống")),
        ("Trước khi bước vào, một người gõ cửa.", ("một người gõ cửa", "bước vào")),
        ("Sau khi mở chai, cô gái rót nước.", ("mở chai", "cô gái rót nước")),
        ("He walks away after he closes the box.", ("he closes the box", "He walks away")),
        ("Before the woman sits, she opens the book.", ("she opens the book", "the woman sits")),
        ("A boy stands and after that he waves.", ("A boy stands", "he waves")),
        ("A bus stops. The driver then exits.", ("A bus stops", "The driver then exits")),
        ("A lake. The camera then pans left.", ("A lake", "The camera then pans left")),
        ("Trong phòng. Một người vỗ tay rồi đứng dậy.", ("Trong phòng. Một người vỗ tay", "đứng dậy")),
        ("A road, followed by a close-up of a car.", ("A road", "a close-up of a car")),
        ("A train, ending with a view of the station.", ("A train", "a view of the station")),
        ("Mọi người vỗ tay. Cuối cảnh hiện logo.", ("Mọi người vỗ tay", "hiện logo")),
        ("1) A man walks. 2) He jumps. 3) He lands.", ("A man walks", "He jumps", "He lands")),
        ("A boy without a hat enters then waves.", ("A boy without a hat enters", "waves")),
        (
            "Cô gái không đeo kính bước xuống xe, sau đó đi bộ.",
            ("Cô gái không đeo kính bước xuống xe", "đi bộ"),
        ),
        (
            "First-person footage of a bus, then a truck.",
            ("First-person footage of a bus", "a truck"),
        ),
    ],
)
def test_temporal_order_never_invents_a_subject(query, events):
    result = split_local(query)
    assert result == Decomposition("ordered", events)
    assert all(part in query for part in result.parts)


def test_global_details_never_become_a_temporal_step():
    query = "Cô ấy mở hộp rồi đặt nó lên bàn."
    detail = "Cô mặc váy đỏ, không đội mũ."
    assert split_local(query, refinement=detail) == Decomposition(
        "ordered", ("Cô ấy mở hộp", "đặt nó lên bàn"), detail
    )
    assert split_local("A man walks then sits", refinement="after sunset") == Decomposition(
        "ordered", ("A man walks", "sits"), "after sunset"
    )
    assert split_local("He walks", refinement="after he sits") == Decomposition(
        "ordered", ("he sits", "He walks")
    )


@pytest.mark.parametrize(
    "query",
    [
        "A man walks after sunset.",
        "She is standing next door with a white dog.",
        "Anh ấy là người cuối cùng trong hàng.",
        "A woman looks after a child who is eating.",
        "A dog is running after a child playing soccer.",
        "An athlete running is followed by a walking man.",
        "A man walks while a woman sits, then she waves.",
        "Anh ấy không mở cửa rồi đứng lên.",
        "Nếu người đàn ông bước vào thì sau đó anh ta ngồi xuống.",
        "She doesn't open the box before she sits.",
        "What happens after she opens the box?",
        "1. A red car 2. A blue bicycle",
        "A then B then C then D then E",
        "Walk then walk",
        "She says “open the box then walk away",
        "Tấm biển ghi 'Trước khi ăn, nhớ rửa tay'.",
    ],
)
def test_ambiguous_static_negated_or_overlong_sequences_are_not_trake(query):
    result = split_local(query)
    assert result.mode != "ordered"
    if result.mode == "single":
        assert result.parts == (query,)


def test_quote_and_bracket_excerpts_keep_internal_connectors():
    query = "Màn hình hiện “sau đó, rồi sao?”, sau đó hiện logo."
    assert split_local(query).parts == ("Màn hình hiện “sau đó, rồi sao?”", "hiện logo")
    assert split_local("She opens a box (red, then blue), then closes it.").parts == (
        "She opens a box (red, then blue)",
        "closes it",
    )


@pytest.mark.parametrize(
    ("query", "details"),
    [
        (
            "Một cô gái không đội mũ, đứng cạnh xe xanh.",
            ("Một cô gái không đội mũ", "đứng cạnh xe xanh"),
        ),
        (
            "A man carrying a red and white bicycle beside a bench.",
            ("A man carrying a red and white bicycle", "beside a bench"),
        ),
        (
            "Người phụ nữ mở cửa trong khi một em bé chạy qua.",
            ("Người phụ nữ mở cửa", "trong khi một em bé chạy qua"),
        ),
        (
            "A man in a grey shirt next to a blue truck.",
            ("A man in a grey shirt", "next to a blue truck"),
        ),
        (
            "The label reads 11.11, with 2,500 people",
            ("The label reads 11.11", "with 2,500 people"),
        ),
    ],
)
def test_unordered_clues_keep_negation_color_and_location(query, details):
    assert split_local(query) == Decomposition("unordered", details)


def test_no_weak_split_and_separate_details_preserve_user_text():
    assert split_local("a black and white dog").mode == "single"
    assert split_local("Cái ghế giữa bàn và cửa sổ").mode == "single"
    assert split_local("A boat", refinement="Bright yellow sails\nA blue sky") == Decomposition(
        "unordered", ("A boat", "Bright yellow sails A blue sky")
    )


@pytest.mark.parametrize(
    ("query", "refinement"),
    [("  ", "valid"), ("A >> B", ""), ("A", "x >> y"), ("a" * 1201, ""), ("b" * 899, "x" * 301)],
)
def test_manual_sequences_and_limits_fail_before_extraction(query, refinement):
    with pytest.raises(ValueError):
        split_local(query, refinement=refinement)
