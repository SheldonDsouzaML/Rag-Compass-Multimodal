from rag_compass.query_planning import AdaptiveQueryPlanner


def test_simple_question_uses_single_pass_fallback():
    plan = AdaptiveQueryPlanner().plan("What is gradient descent?", document_count=1)
    assert plan.scope == "single_document"
    assert plan.complexity == "single_hop"
    assert plan.queries == ["What is gradient descent?"]
    assert plan.strategy == "deterministic_fallback"


def test_multi_document_comparison_creates_bounded_query_variants():
    plan = AdaptiveQueryPlanner().plan(
        "Compare the impact of model size and training data on accuracy",
        document_count=3,
    )
    assert plan.scope == "multi_document"
    assert plan.complexity == "multi_hop"
    assert plan.strategy == "deterministic_fallback"
    assert 2 <= len(plan.queries) <= 4
    assert plan.queries[0].startswith("Compare")


def test_planner_deduplicates_queries_and_handles_whitespace():
    plan = AdaptiveQueryPlanner().plan("  What   is   PCA?  ", document_count=0)
    assert plan.queries[0] == "What is PCA?"
    assert plan.scope == "single_document"


def test_single_document_uses_rewritten_search_query():
    planner = AdaptiveQueryPlanner(
        rewriter=lambda question, scope: ["gradient descent optimization algorithm"]
    )
    plan = planner.plan("How does it work?", document_count=1)
    assert plan.strategy == "preqrag_rewrite"
    assert plan.queries == ["How does it work?", "gradient descent optimization algorithm"]


def test_multi_document_uses_decomposed_sub_questions():
    planner = AdaptiveQueryPlanner(
        rewriter=lambda question, scope: [
            "How does model size affect accuracy?",
            "How does training data affect accuracy?",
        ]
    )
    plan = planner.plan("Compare model size and training data", document_count=2)
    assert plan.strategy == "preqrag_decompose"
    assert plan.complexity == "multi_hop"
    assert len(plan.queries) == 3


def test_rewriter_failure_falls_back_without_breaking_query():
    def fail(question, scope):
        raise RuntimeError("provider unavailable")

    plan = AdaptiveQueryPlanner(rewriter=fail).plan("What is PCA?", document_count=1)
    assert plan.strategy == "deterministic_fallback_after_rewrite_error"
    assert plan.queries[0] == "What is PCA?"



def test_model_classifier_uses_question_scope_not_library_size():
    planner = AdaptiveQueryPlanner(
        classifier=lambda question: "single_document",
        rewriter=lambda question, scope: [f"retrieval query for {scope}"],
    )
    plan = planner.plan("According to this paper, what is the main result?", document_count=8)
    assert plan.scope == "single_document"
    assert plan.strategy == "preqrag_rewrite"


def test_model_classifier_can_route_multi_document_question():
    planner = AdaptiveQueryPlanner(
        classifier=lambda question: "multi_document",
        rewriter=lambda question, scope: ["focused comparison sub-question"],
    )
    plan = planner.plan("What does this study conclude?", document_count=1)
    assert plan.scope == "multi_document"
    assert plan.strategy == "preqrag_decompose"
