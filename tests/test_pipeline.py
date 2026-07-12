from ragc.pipeline import REFUSAL, RagPipeline, extract_markers


class BadCitationLLM:
    name = "bad-citations"

    def complete(self, system: str, user: str) -> str:
        return "Everything is fine according to my imagination [9]."


class NoCitationLLM:
    name = "no-citations"

    def complete(self, system: str, user: str) -> str:
        return "Everything is fine, trust me."


def test_answers_are_cited(pipeline):
    result = pipeline.ask("Within how many days must an over-seven-day injury be reported?")
    assert not result.refused
    assert result.citations
    assert all(c.source for c in result.citations)


def test_invalid_marker_triggers_refusal(pipeline):
    bad = RagPipeline(pipeline.retriever, llm=BadCitationLLM())
    result = bad.ask("What are the RIDDOR reporting deadlines?")
    assert result.refused
    assert result.answer == REFUSAL
    assert 9 in result.invalid_markers


def test_uncited_answer_triggers_refusal(pipeline):
    bare = RagPipeline(pipeline.retriever, llm=NoCitationLLM())
    result = bare.ask("What are the RIDDOR reporting deadlines?")
    assert result.refused


def test_out_of_corpus_question_refuses(pipeline):
    result = pipeline.ask("qwzx plumbus grumbo flee shleem")
    assert result.refused


def test_extract_markers():
    assert extract_markers("text [1] more [2] again [1]") == [1, 2]
    assert extract_markers("no markers") == []
