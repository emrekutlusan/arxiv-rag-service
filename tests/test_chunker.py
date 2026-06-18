"""Tests for chunking logic — no ML deps, runs in CI without torch."""
from app.chunker import chunk_text, make_chunks_with_metadata


def test_empty_string_returns_empty_list():
    assert chunk_text("") == []


def test_short_text_fits_in_one_chunk():
    words = ["word"] * 10
    result = chunk_text(" ".join(words), chunk_size=200)
    assert result == [" ".join(words)]


def test_chunk_count_with_overlap():
    # 300 words, chunk_size=200, overlap=40 → step=160
    # chunk 0: [0, 200), chunk 1: [160, 300) → 2 chunks
    text = " ".join(f"w{i}" for i in range(300))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) == 2


def test_last_chunk_contains_final_words():
    text = " ".join(str(i) for i in range(250))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert "249" in chunks[-1]


def test_overlap_is_shared_between_adjacent_chunks():
    # 10 words, chunk_size=6, overlap=2 → step=4
    # chunk 0: words[0:6], chunk 1: words[4:10]
    # shared: words[4] and words[5]
    text = " ".join(str(i) for i in range(10))
    chunks = chunk_text(text, chunk_size=6, overlap=2)
    tail = chunks[0].split()[-2:]
    head = chunks[1].split()[:2]
    assert tail == head


def test_make_chunks_attaches_source_to_every_chunk():
    chunks = make_chunks_with_metadata("a b c d e f", source="paper_x", chunk_size=3, overlap=1)
    assert all(c["source"] == "paper_x" for c in chunks)


def test_make_chunks_indices_are_sequential():
    text = " ".join(f"w{i}" for i in range(20))
    chunks = make_chunks_with_metadata(text, source="s", chunk_size=5, overlap=1)
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_single_word_text():
    assert chunk_text("hello") == ["hello"]
