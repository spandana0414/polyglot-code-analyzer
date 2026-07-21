from src.extractor import run_llm_analysis
from src.java_parser import ClassFact, MethodFact


class FakeAnalyzer:
    """Stands in for LLMAnalyzer so this test needs no API key or network
    call — it verifies the orchestration logic (merging LLM output back
    onto static facts) independently of any real LLM."""

    def analyze_batch(self, batch):
        return {
            "classes": [
                {
                    "class_name": card.class_fact.name,
                    "description": f"Fake description for {card.class_fact.name}",
                    "method_descriptions": {
                        m.signature: f"Fake desc for {m.name}" for m in card.class_fact.methods
                    },
                    "complexity_notes": "Fake complexity notes",
                }
                for card in batch.cards
            ]
        }

    def synthesize_overview(self, class_summaries):
        return {
            "project_overview": "A fake project overview.",
            "key_technologies_observed": ["Spring Boot"],
            "architectural_notes": "Layered architecture.",
        }


def make_sample_class():
    method = MethodFact(
        name="getFilm",
        signature="public FilmDto getFilm(Long id)",
        modifiers=["public"],
        return_type="FilmDto",
        parameters=["Long id"],
        line_count=5,
        complexity_score=2,
        body_excerpt="if (id == null) { throw new IllegalArgumentException(); }",
    )
    return ClassFact(
        name="FilmController",
        kind="class",
        package="com.example.app",
        file_path="FilmController.java",
        extends=None,
        implements=[],
        annotations=["@RestController"],
        fields=[],
        methods=[method],
    )


def test_run_llm_analysis_merges_static_and_llm_data():
    class_facts = [make_sample_class()]
    analyzer = FakeAnalyzer()

    class_outputs, overview, batches_used = run_llm_analysis(analyzer, class_facts)

    assert len(class_outputs) == 1
    output = class_outputs[0]
    # Static facts preserved exactly:
    assert output.name == "FilmController"
    assert output.methods[0].signature == "public FilmDto getFilm(Long id)"
    assert output.methods[0].complexity_score == 2
    # LLM-derived fields present:
    assert "Fake description" in output.description
    assert "Fake desc for getFilm" in output.methods[0].description
    assert overview.project_overview == "A fake project overview."
    assert batches_used >= 1
