from ragc.chunking import chunk_document


DOC = """# Heading One

First paragraph with some words about safety.

Second paragraph about equipment and inspections.

# Heading Two

Third paragraph about training requirements and refresher courses.
"""


def test_chunks_carry_section_headings():
    chunks = chunk_document("doc.md", DOC, size=80, overlap=0)
    assert chunks
    assert chunks[0].section == "Heading One"
    assert chunks[-1].section == "Heading Two"


def test_chunk_ids_are_stable_and_unique():
    first = chunk_document("doc.md", DOC, size=80, overlap=0)
    second = chunk_document("doc.md", DOC, size=80, overlap=0)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)


def test_overlap_repeats_tail_text():
    chunks = chunk_document("doc.md", DOC, size=80, overlap=30)
    if len(chunks) > 1:
        assert chunks[0].text[-10:] in chunks[1].text


def test_size_is_respected_roughly():
    chunks = chunk_document("doc.md", DOC * 20, size=500, overlap=50)
    assert all(len(c.text) < 900 for c in chunks)
