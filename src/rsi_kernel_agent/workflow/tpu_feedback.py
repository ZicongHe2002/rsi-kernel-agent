"""Publish descriptive Method1 comparisons under a searchable Strategy and Context."""

from ..contracts import (
    Decision,
    EvaluationBundle,
    EvaluationContext,
    Strategy,
    record_to_dict,
)
from ..memory import MemoryReader
from .tpu_history import check


def publish_feedback(store, note, strategy_id, context_id, details):
    """Retain the parent as provenance. ParentCandidate itself has no strategy owner."""
    strategy, context = store.get(strategy_id), store.get(context_id)
    check(
        isinstance(strategy, Strategy)
        and isinstance(context, EvaluationContext)
        and strategy.task_id == context.task_id == note.task_id
        and store.get(note.id) == note
        and note.details.get("type") in ("method1.offline_batch.v1", "method1.structural_batch.v1"),
        "foreign batch",
    )
    evaluations = details["evaluations"]
    check(evaluations and len(set(evaluations)) == len(evaluations), "empty or duplicate evaluations")
    for eid in evaluations:
        evaluation = store.get(eid)
        check(
            isinstance(evaluation, EvaluationBundle)
            and evaluation.correctness == "passed"
            and evaluation.timing_validity == "valid",
            "unqualified feedback",
        )
        run = store.get(evaluation.run_id)
        plan = store.get(store.get(run.candidate_id).plan_id)
        check(run.context_id == context_id and plan.strategy_id == strategy_id, "mismatched evaluation")
    decision = Decision(
        "route-feedback-" + note.id,
        note.task_id,
        "note",
        strategy_id,
        "Paired Method1 retests. Descriptive results only.",
        {
            **details,
            "type": "method1.feedback.v2",
            "strategy_id": strategy_id,
            "context_id": context_id,
            "controller_id": note.id,
            "parent_id": note.details.get("parent_candidate", note.target_id),
        },
    )
    store.append(decision, decision.id)
    snap = store.create_snapshot(note.task_id, decision.id + "-snapshot")
    view = MemoryReader(store).open_snapshot(snap["id"])
    visible = view.search_history(strategy_ids=[strategy_id], context_id=context_id, kinds=["Decision"])[
        "records"
    ]
    check(
        [r["payload"] for r in visible if r["payload"]["id"] == decision.id] == [record_to_dict(decision)],
        "feedback missing from Memory",
    )
    return decision, snap["id"]
