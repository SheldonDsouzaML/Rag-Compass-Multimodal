from rag_compass.query_planning import AdaptiveQueryPlanner


def test_simple_question_uses_single_pass():
    plan = AdaptiveQueryPlanner().plan("What is gradient descent?", document_count=1)
    assert plan.scope == "single_document"
    assert plan.complexity == "single_hop"
    assert plan.queries == ["What is gradient descent?"]
    assert plan.strategy == "single_pass"


def test_multi_document_comparison_creates_bounded_query_variants():
    plan = AdaptiveQueryPlanner().plan(
        "Compare the impact of model size and training data on accuracy",
        document_count=3,
    )
    assert plan.scope == "multi_document"
    assert plan.complexity == "multi_hop"
    assert plan.strategy == "multi_query_rrf"
    assert 2 <= len(plan.queries) <= 4
    assert plan.queries[0].startswith("Compare")


def test_planner_deduplicates_queries_and_handles_whitespace():
    plan = AdaptiveQueryPlanner().plan("  What   is   PCA?  ", document_count=0)
    assert plan.queries[0] == "What is PCA?"
    assert plan.scope == "single_document"
