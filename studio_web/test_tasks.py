from concurrent.futures import ThreadPoolExecutor

import pytest
import tasks
from task_api import Owner
from tasks import Board, TaskError, git


@pytest.fixture
def board(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    mgr = root / "manage"
    dev = root / "dev"
    for d, b in ((mgr, tasks.BRANCH), (dev, "main")):
        d.mkdir()
        git(d, "init", "-b", b)
        git(d, "config", "user.name", "Test")
        git(d, "config", "user.email", "test@example.invalid")
        git(d, "commit", "--allow-empty", "-m", "initial")
    monkeypatch.setattr(
        tasks, "worktrees", lambda root: {tasks.BRANCH: mgr, "main": dev}
    )
    return Board(dev)


def create(board, **kw):
    return board.change(
        dict(
            action="create",
            module="WEB",
            title="test---",
            goal="goal",
            acceptance="check",
            scope=["docs"],
            **kw,
        )
    )["task"]


def test_flow(board):
    t = create(board)
    extra = board.dir / "extra"
    extra.write_text("unrelated")
    git(board.dir, "add", "extra")

    def change(action, **kw):
        t.update(
            board.change(
                dict(
                    id=t["id"],
                    revision=t["revision"],
                    action=action,
                    actor="Test",
                    **kw,
                ),
                worker=action in tasks.WORKER,
            )["task"]
        )

    change("assign", assignee="Test", branch="main")
    with pytest.raises(TaskError):
        board.change(
            {"id": t["id"], "action": "start", "actor": "someone"}, worker=True
        )
    change("start")
    change("block", note="wait")
    change("resume")
    report = {"note": "done", "tests": "ok", "issues": "none"}
    with pytest.raises(TaskError):
        change("submit", commit=t["base"], **report)
    for decision in ("rework", "approve"):
        if decision == "approve":
            change("start")
        git(board.root, "commit", "--allow-empty", "-m", decision)
        change("submit", commit=git(board.root, "rev-parse", "HEAD"), **report)
        assert t["status"] == "待验收"
        with pytest.raises(TaskError):
            change(decision, note="check")
        change(decision, note="checked", confirm=True)
    assert board.snapshot()["tasks"][0]["status"] == "已完成"
    assert git(board.dir, "diff", "--cached", "--name-only") == "extra"


def test_conflict(board):
    a = create(board)
    b = create(board, depends=[a["id"]])

    def assign(t):
        return board.change(
            {"id": t["id"], "action": "assign", "assignee": "Test", "revision": 1}
        )

    with pytest.raises(TaskError):
        assign(b)
    with ThreadPoolExecutor(2) as pool:
        results = [pool.submit(assign, a) for _ in range(2)]
    assert sum(isinstance(r.exception(), TaskError) for r in results) == 1
    with pytest.raises(TaskError):
        assign(create(board))


def test_owner(board):
    o = Owner(board.common)
    with pytest.raises(TaskError):
        o.verify("123456", False)
    o.verify("abcdef", True)
    with pytest.raises(TaskError):
        o.verify("123456", False)
    o.verify("abcdef", False)
