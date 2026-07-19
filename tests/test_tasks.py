"""Phase 2 tests: the task suite is well-formed."""

import pytest

from multi_agent_system.tasks import TASKS, get_task


def test_exactly_ten_tasks():
    assert len(TASKS) == 10


def test_ids_unique_and_stable_format():
    ids = [t.id for t in TASKS]
    assert len(set(ids)) == 10
    for i, task_id in enumerate(ids, start=1):
        assert task_id.startswith(f"t{i:02d}_")


def test_every_task_has_prompt_and_rubric():
    for task in TASKS:
        assert len(task.prompt) > 100, task.id
        assert len(task.rubric) >= 4, task.id
        assert all(criterion.strip() for criterion in task.rubric)


def test_category_diversity():
    assert len({t.category for t in TASKS}) >= 8


def test_source_material_embedded():
    # Tasks that depend on source text must carry it in the prompt.
    for task_id in ("t04_press_release_brief", "t08_metrics_analysis",
                    "t10_memo_rewrite"):
        assert "---" in get_task(task_id).prompt


def test_get_task_unknown_raises():
    with pytest.raises(KeyError):
        get_task("t99_nope")
