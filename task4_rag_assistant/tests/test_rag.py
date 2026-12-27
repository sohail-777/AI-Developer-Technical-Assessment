import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag.assistant import Assistant
from rag.chunker import chunk_markdown, load_chunks, pack
from rag.embeddings import GeminiEmbedder, HashingEmbedder
from rag.generator import REFUSAL, Answer, ExtractiveGenerator, GeminiGenerator
from rag.store import VectorStore

DOCS = Path(__file__).resolve().parent.parent / "data" / "docs"


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    s = VectorStore(str(tmp_path_factory.mktemp("db")), HashingEmbedder())
    s.rebuild(load_chunks(DOCS))
    return s


def assistant(store, tmp_path, generator=None):
    generator = generator or ExtractiveGenerator(store.embedder._terms)
    return Assistant(store, generator, tmp_path / "q.jsonl")


def test_chunks_have_unique_ids_and_respect_budget():
    chunks = load_chunks(DOCS)
    assert len({c.id for c in chunks}) == len(chunks) > 10
    assert all(len(c.text.split()) <= 120 for c in chunks)


def test_long_sections_split_with_overlap():
    sentences = [f"Sentence number {i} has five words." for i in range(10)]
    chunks = pack(sentences, max_words=14, overlap=1)
    assert len(chunks) > 1
    assert chunks[1].startswith(chunks[0].split(". ")[-1])


def test_document_without_headings():
    assert chunk_markdown("note", "Just one line.")[0].section == "General"


def test_rebuild_is_idempotent(store):
    before = store.count()
    store.rebuild(load_chunks(DOCS))
    assert store.count() == before


@pytest.mark.parametrize(
    "question, source",
    [
        ("Why does my pump sound like gravel?", "pump_troubleshooting"),
        ("How often to change conveyor gearbox oil?", "conveyor_maintenance"),
        ("What does 0 mA mean on a 4-20 mA loop?", "sensor_calibration"),
        ("motor breaker keeps tripping", "motor_maintenance"),
    ],
)
def test_retrieval_finds_the_right_document(store, question, source):
    assert store.search(question)[0].chunk.source == source


def test_answer_cites_retrieved_chunks_and_is_logged(store, tmp_path):
    record = assistant(store, tmp_path).ask("How often should conveyor gearbox oil be changed?")
    assert record["answerable"] and "8,000" in record["answer"]
    assert set(record["citations"]) <= {c["id"] for c in record["retrieved"]}
    assert json.loads((tmp_path / "q.jsonl").read_text())["retrieved"]


def test_unrelated_question_never_reaches_the_model(store, tmp_path):
    class MustNotRun:
        name = "x"

        def generate(self, *_):
            raise AssertionError("model was called")

    record = assistant(store, tmp_path, MustNotRun()).ask("How do I bake a chocolate cake?")
    assert record["answer"] == REFUSAL and record["error"] is None


def test_offline_mode_refuses_when_only_the_machine_name_matches(store, tmp_path):
    record = assistant(store, tmp_path).ask("What is the warranty period for the pump?")
    assert record["answer"] == REFUSAL


def test_offline_answer_keeps_every_step_of_a_procedure(store, tmp_path):
    record = assistant(store, tmp_path).ask("The conveyor belt is drifting to one side. What do I do?")
    assert "Clean the pulleys and rollers first" in record["answer"]


@pytest.mark.parametrize("citations", [[], ["made_up#9"]])
def test_uncited_or_invented_citations_are_refused(store, tmp_path, citations):
    class Liar:
        name = "llm"

        def generate(self, *_):
            return Answer(answerable=True, answer="Trust me.", citations=citations)

    assert assistant(store, tmp_path, Liar()).ask("pump cavitation")["answer"] == REFUSAL


def test_generator_failure_fails_closed(store, tmp_path):
    class Broken:
        name = "llm"

        def generate(self, *_):
            raise TimeoutError("no network")

    record = assistant(store, tmp_path, Broken()).ask("pump cavitation")
    assert not record["answerable"] and record["error"].startswith("TimeoutError")


@pytest.mark.parametrize("bad", ["", "x" * 1001])
def test_bad_questions_are_rejected(store, tmp_path, bad):
    with pytest.raises(ValueError):
        assistant(store, tmp_path).ask(bad)


def test_gemini_generator_sends_context_and_parses_json(store):
    seen = {}

    def generate_content(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(text='{"answerable": true, "answer": "ok", "citations": ["a#0"]}')

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    hits = store.search("pump cavitation", 1)
    answer = GeminiGenerator(client=client).generate("pump cavitation", hits)
    assert answer.citations == ["a#0"]
    assert hits[0].chunk.text in seen["contents"]
    assert "ONLY" in seen["config"].system_instruction


def test_gemini_embedder_sends_one_content_per_text():
    calls = []

    def embed_content(*, model, contents, config):
        calls.append(len(contents))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1]) for _ in contents])

    client = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
    assert len(GeminiEmbedder(client=client).embed_documents(["a"] * 120)) == 120
    assert calls == [50, 50, 20]


def test_text_before_first_heading_is_kept_and_comments_are_not():
    chunks = chunk_markdown("d", "# T\n\n<!-- note -->\nDANGER: isolate first.\n\n## A\nBody.")
    assert [c.text for c in chunks] == ["DANGER: isolate first.", "Body."]


def test_same_stem_documents_get_distinct_ids(tmp_path):
    (tmp_path / "m.md").write_text("One.")
    (tmp_path / "m.txt").write_text("Two.")
    assert len({c.id for c in load_chunks(tmp_path)}) == 2


def test_failed_rebuild_keeps_the_old_index(tmp_path):
    store = VectorStore(str(tmp_path / "db"), HashingEmbedder())
    chunks = load_chunks(DOCS)
    store.rebuild(chunks)
    with pytest.raises(Exception):
        store.rebuild([chunks[0], chunks[0]])  # duplicate ids
    assert store.count() == len(chunks)


def test_search_failure_is_refused_and_logged(store, tmp_path, monkeypatch):
    def fail(*_):
        raise ConnectionError("429")

    monkeypatch.setattr(store, "search", fail)
    record = assistant(store, tmp_path).ask("pump cavitation")
    assert not record["answerable"] and record["error"].startswith("ConnectionError")
    assert (tmp_path / "q.jsonl").exists()


def test_threshold_is_read_at_construction(monkeypatch):
    monkeypatch.setenv("RAG_MIN_SCORE", "0.9")
    assert GeminiEmbedder(client=object()).min_score == 0.9
