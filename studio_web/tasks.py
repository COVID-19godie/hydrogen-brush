"""Git-backed task records shared by the local CLI and the studio."""

import difflib
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "codex/project-management"
MODULES = {
    "OIL": "油画引擎",
    "TOOL": "画室与引擎工具",
    "BRUSH": "笔刷与物理",
    "VISION": "视觉分析",
    "COPY": "自动临摹",
    "TRAIN": "模型训练",
    "WEB": "前端管理台",
    "TEST": "绘画与测试",
    "DATA": "数据集与存储",
    "DOC": "文档",
    "REL": "发布与部署",
}
PHASES = [
    "前置 · 自动临摹基线",
    "一 · 合成与模仿",
    "二 · 自主试画",
    "三 · 偏好学习",
    "四 · 自主强化学习",
]
STATES = [
    "待办",
    "已分配",
    "进行中",
    "阻塞",
    "待验收",
    "返工",
    "已完成",
    "暂缓",
    "取消",
]
WORKER = {"start", "progress", "block", "resume", "submit"}
ACTIVE = {"已分配", "进行中", "阻塞", "待验收", "返工"}
METRICS = ("input_tokens", "output_tokens", "cost", "estimate", "quality")
PLANS = [
    "PROJECT_PLAN.md",
    "docs/SMALL_MODEL_TRAINING.md",
    "docs/TASK_MANAGEMENT.md",
    "docs/GIT_WORKFLOW.md",
    "docs/MODEL_EVALUATION.md",
]


class TaskError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise TaskError(message)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git(cwd, *args, optional=False, timeout=12):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"}
    }
    env.update(
        GIT_TERMINAL_PROMPT="0", GIT_LITERAL_PATHSPECS="1", GIT_OPTIONAL_LOCKS="0"
    )
    try:
        res = subprocess.run(
            ["git", "-C", str(cwd), *args],
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise TaskError("Git 不可用或执行超时") from exc
    if res.returncode:
        if optional:
            return ""
        raise TaskError("Git 操作失败，请检查工作区、提交身份和分支状态：" + args[0])
    return res.stdout.strip()


def worktrees(root):
    rows = {}
    for block in git(root, "worktree", "list", "--porcelain").split("\n\n"):
        fields = dict(line.split(" ", 1) for line in block.splitlines() if " " in line)
        if "branch" in fields:
            rows[fields["branch"].removeprefix("refs/heads/")] = Path(
                fields["worktree"]
            )
    return rows


def text(value, maxlen=2000):
    require(
        isinstance(value, str) and len(value) <= maxlen and "\0" not in value,
        "文本类型或长度不正确",
    )
    return value.strip()


def relative(value):
    value = text(value, 240).rstrip("/")
    require(
        value
        and not value.startswith("/")
        and not any(s in ("", ".", "..", ".git") for s in value.split("/"))
        and not re.search(r"[\\\n\r*?\[\]]", value),
        "请填写仓库相对路径，不使用通配符",
    )
    return value


def metrics(data):
    result = {}
    for k in METRICS:
        n = data.get(k)
        if n is None or n == "":
            continue
        require(
            type(n) in (float, int) and math.isfinite(n) and 0 <= n < 1e15,
            "数据必须为非负数",
        )
        if k.endswith("tokens"):
            require(int(n) == n, "Token 应为整数")
        if k == "quality":
            require(n <= 100, "绘画评分为 0～100")
        result[k] = n
    return result


def path_for(key):
    require(
        re.fullmatch(r"[A-Z]+-\d{3,6}", key) and key.split("-")[0] in MODULES,
        "任务 ID 不合法",
    )
    return f"tasks/{key.split('-')[0].lower()}/{key}.md"


def encode(task):
    meta = {
        k: v for k, v in task.items() if k not in ("goal", "acceptance", "forbidden")
    }
    body = "# " + task["id"] + " · " + task["title"] + "\n\n"
    for key, label in [
        ("goal", "目标"),
        ("acceptance", "验收条件"),
        ("forbidden", "禁止修改"),
    ]:
        body += "## " + label + "\n\n" + task[key] + "\n\n"
    return (
        "---\n"
        + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=120)
        + "---\n"
        + body.rstrip()
        + "\n"
    )


def decode(raw):
    _, head, body = re.split(r"^---\n", raw, maxsplit=2, flags=re.MULTILINE)
    data = yaml.safe_load(head)
    _, goal, checks, forbidden = re.split(
        r"^## (?:目标|验收条件|禁止修改)\n", body, flags=re.MULTILINE
    )
    return {
        **data,
        "goal": goal.strip(),
        "acceptance": checks.strip(),
        "forbidden": forbidden.strip(),
    }


def fields(data):
    title = text(data.get("title", ""), 120)
    goal = text(data.get("goal", ""), 4000)
    checks = text(data.get("acceptance", ""), 4000)
    forbidden = (
        text(data.get("forbidden", ""))
        or "发布版、历史作品、无关代码与其他模型的工作区"
    )
    require(
        title and goal and checks and "\n" not in title, "需填写标题、目标和验收条件"
    )
    require(
        not re.search(
            r"^## (目标|验收条件|禁止修改)$",
            f"{goal}\n{checks}\n{forbidden}",
            re.MULTILINE,
        ),
        "内容包含保留标题",
    )
    priority = data.get("priority", "P1")
    phase = data.get("phase")
    require(
        priority in ("P0", "P1", "P2", "P3")
        and (phase is None or type(phase) == int and 0 <= phase <= 4),
        "优先级或阶段无效",
    )
    require(
        isinstance(data.get("scope"), list) and data["scope"],
        "至少指定一个允许修改的范围",
    )
    scope = list(dict.fromkeys(relative(v) for v in data["scope"]))
    deps = data.get("depends", [])
    require(
        isinstance(deps, list) and all(isinstance(d, str) for d in deps),
        "依赖必须为任务编号列表",
    )
    return {
        "title": title,
        "goal": goal,
        "acceptance": checks,
        "forbidden": forbidden,
        "scope": scope,
        "priority": priority,
        "phase": phase,
        "depends": list(dict.fromkeys(deps)),
    }


def new_task(key, data):
    path_for(key)
    return dict(
        id=key,
        module=key.split("-")[0],
        **fields(data),
        status="待办",
        assignee="",
        branch="",
        base="",
        created=now(),
        revision=1,
        events=[],
        reports=[],
        metrics={},
    )


def conflicts(task, all_tasks):
    return [
        other["id"]
        for other in all_tasks.values()
        if other["id"] != task["id"]
        and other["status"] in ACTIVE
        and any(
            (p + "/").startswith(q + "/") or (q + "/").startswith(p + "/")
            for p in task["scope"]
            for q in other["scope"]
        )
    ]


def missing(task, tasks):
    return [
        k for k in task["depends"] if k not in tasks or tasks[k]["status"] != "已完成"
    ]


def validate_deps(t, tasks):
    pending = list(t["depends"])
    seen = set()
    while pending:
        k = pending.pop()
        require(k in tasks and k != t["id"], "依赖不存在或形成循环：" + k)
        if k not in seen:
            seen.add(k)
            pending.extend(tasks[k]["depends"])


def event(task, action, actor, note):
    task["events"].append(
        {
            "at": now(),
            "action": action,
            "actor": actor,
            "note": note,
            "status": task["status"],
        }
    )


def history(cwd, ref="HEAD", limit=30):
    raw = git(
        cwd, "log", f"-{limit}", "--format=%h%x09%aI%x09%s", ref, "--", optional=True
    )
    return [line.split("\t", 2) for line in raw.splitlines() if line.count("\t") >= 2]


class Board:
    def __init__(self, root=ROOT):
        self.root = root.resolve()
        self.dir = worktrees(self.root).get(BRANCH)
        require(
            self.dir and self.dir.is_dir(),
            "未找到项目管理工作区，请先按 Git 协作文档挂载。",
        )
        self.common = Path(
            git(self.root, "rev-parse", "--path-format=absolute", "--git-common-dir")
        )

    @contextmanager
    def lock(self):
        with (self.common / "brush-tasks.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            require(
                git(self.dir, "branch", "--show-current") == BRANCH,
                "管理分支已变化，停止操作",
            )
            yield

    def file(self, name):
        p = self.dir / name
        require(
            p.resolve() == p and p.is_relative_to(self.dir) and ".." not in p.parts,
            "不允许使用链接或越界路径",
        )
        return p

    def read(self):
        tasks = {}
        for p in sorted(self.dir.glob("tasks/*/*.md")):
            try:
                require(p == self.file(path_for(p.stem)), "任务路径与编号不一致")
                t = decode(p.read_text())
                require(
                    t["id"] == p.stem
                    and t["status"] in STATES
                    and t["module"] in MODULES,
                    "无效的任务记录",
                )
                tasks[t["id"]] = t
            except (ValueError, KeyError, TypeError, yaml.YAMLError) as e:
                raise TaskError("任务格式异常：" + p.name) from e
        return tasks

    def save(self, updates, message):
        names = list(updates)
        for name in names:
            require(
                name in PLANS
                or re.fullmatch(
                    r"(tasks/[a-z]+/[A-Z]+-\d+|reports/[A-Z]+-\d+/\d+)\.md", name
                ),
                "不允许提交这个路径",
            )
        require(
            not git(
                self.dir, "status", "--porcelain", "--untracked-files=all", "--", *names
            ),
            "目标文件存在未提交修改，已暂停自动提交",
        )
        old = {}
        try:
            for name, data in updates.items():
                p = self.file(name)
                p.parent.mkdir(parents=True, exist_ok=True)
                old[p] = p.read_bytes() if p.exists() else None
                with tempfile.NamedTemporaryFile(
                    "w", dir=p.parent, delete=False
                ) as tmp:
                    tmp.write(data)
                Path(tmp.name).replace(p)
            git(self.dir, "add", "--", *names)
            git(self.dir, "commit", "--only", "-m", message, "--", *names)
        except Exception:
            git(self.dir, "reset", "-q", "HEAD", "--", *names, optional=True)
            for p, original in old.items():
                if (
                    p.exists()
                    and p.read_text() == updates[str(p.relative_to(self.dir))]
                ):
                    if original is None:
                        p.unlink()
                    else:
                        p.write_bytes(original)
            raise
        return git(self.dir, "rev-parse", "HEAD")

    def branch_ref(self, branch):
        require(
            re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9._/-]{0,159}", branch)
            and branch != BRANCH,
            "开发分支名称无效",
        )
        git(self.root, "check-ref-format", "refs/heads/" + branch)
        return "refs/heads/" + branch

    def change(self, data, worker=False):
        action = data.get("action", "")
        require((action in WORKER) == worker, "此入口无权执行该操作")
        with self.lock():
            tasks = self.read()
            updates = {}
            note = text(data.get("note", ""), 4000)
            actor = text(data.get("actor", ""), 80) if worker else "用户"
            if action == "create":
                mod = data.get("module")
                require(mod in MODULES, "请选择模块")
                num = (
                    max(
                        (
                            int(k.split("-")[1])
                            for k in tasks
                            if k.startswith(mod + "-")
                        ),
                        default=0,
                    )
                    + 1
                )
                key = f"{mod}-{num:03d}"
                t = new_task(key, data)
                validate_deps(t, tasks)
            else:
                key = text(data.get("id", ""), 24)
                require(key in tasks, "任务不存在")
                t = tasks[key]
                require(
                    worker or data.get("revision") == t["revision"],
                    "任务刚被更新，请刷新后重试",
                )
                if worker:
                    require(
                        actor and actor == t["assignee"],
                        "请按当前分配的模型名称填写 --actor",
                    )
                old = t["status"]
                t["revision"] += 1
                if action == "edit":
                    require(old in ("待办", "暂缓", "已分配"), "仅可修改尚未开工的任务")
                    t.update(fields(data))
                    validate_deps(t, tasks)
                    if old == "已分配":
                        require(
                            not missing(t, tasks) and not conflicts(t, tasks),
                            "依赖或范围冲突，请先撤销分配",
                        )
                elif action == "assign":
                    require(old == "待办", "该任务已分配或不可分配")
                    require(
                        not missing(t, tasks),
                        "前置任务未完成：" + ",".join(missing(t, tasks)),
                    )
                    t["assignee"] = text(data.get("assignee", ""), 80)
                    require(
                        t["assignee"] and "\n" not in t["assignee"], "请填写执行模型"
                    )
                    t["branch"] = text(data.get("branch", ""), 160)
                    if t["branch"]:
                        ref = self.branch_ref(t["branch"])
                        require(
                            not any(
                                o["status"] in ACTIVE and o["branch"] == t["branch"]
                                for o in tasks.values()
                            ),
                            "该分支已有未交接任务",
                        )
                        t["base"] = git(
                            self.root, "rev-parse", "--verify", ref, optional=True
                        )
                    overlaps = conflicts(t, tasks)
                    require(
                        not overlaps or data.get("override") is True and note,
                        "修改范围重叠："
                        + ",".join(overlaps)
                        + "。若继续请记录协调理由",
                    )
                    t["status"] = "已分配"
                    note = " · ".join(filter(None, [t["assignee"], t["branch"], note]))
                elif action == "unassign":
                    require(old == "已分配", "只能撤销未开工的分配")
                    t.update(status="待办", assignee="", branch="", base="")
                elif action == "release":
                    require(old in ("已分配", "进行中", "阻塞", "返工"), "当前状态无需释放")
                    t.update(status="待办", assignee="", branch="", base="")
                elif action in ("hold", "cancel", "reopen"):
                    require(
                        old
                        in {
                            "hold": ["待办", "已分配", "阻塞"],
                            "cancel": ["待办", "已分配", "阻塞", "暂缓"],
                            "reopen": ["暂缓", "取消"],
                        }[action]
                        and note,
                        "当前状态不允许或缺少说明",
                    )
                    t["status"] = {"hold": "暂缓", "cancel": "取消", "reopen": "待办"}[
                        action
                    ]
                    if action == "reopen":
                        t.update(assignee="", branch="", base="")
                elif action == "start":
                    require(
                        old in ("已分配", "返工") and not missing(t, tasks),
                        "任务未分配、已启动或依赖未满足",
                    )
                    if t["branch"]:
                        ref = self.branch_ref(t["branch"])
                        head = git(
                            self.root,
                            "rev-parse",
                            "--verify",
                            ref,
                            optional=True,
                        )
                        if not head:
                            base_ref = (
                                "main"
                                if git(
                                    self.root,
                                    "rev-parse",
                                    "--verify",
                                    "refs/heads/main",
                                    optional=True,
                                )
                                else "HEAD"
                            )
                            git(self.root, "branch", t["branch"], base_ref)
                            head = git(self.root, "rev-parse", "--verify", ref)
                        if not t["base"]:
                            t["base"] = head
                    t["status"] = "进行中"
                elif action == "block":
                    require(old == "进行中" and note, "请在进行中填写阻塞原因")
                    t["status"] = "阻塞"
                elif action == "resume":
                    require(old == "阻塞", "任务并未阻塞")
                    t["status"] = "进行中"
                elif action == "progress":
                    require(old == "进行中" and note, "请填写关键进展")
                elif action == "submit":
                    require(old == "进行中", "任务尚未开始或已交接")
                    tests = text(data.get("tests", ""), 4000)
                    issues = text(data.get("issues", ""), 2000)
                    issue_kind = text(data.get("issue_kind", ""), 20).lower()
                    require(
                        issue_kind in ("", "none", "followup", "rework"),
                        "无效的遗留问题性质",
                    )
                    require(
                        note and tests and issues,
                        "请填写摘要、验证结果、遗留问题（无则填无）",
                    )
                    commit = text(data.get("commit", ""), 64)
                    artifact = text(data.get("artifact", ""), 240)
                    if t["branch"]:
                        ref = self.branch_ref(t["branch"])
                        require(
                            re.fullmatch("[0-9a-fA-F]{7,40}", commit),
                            "请提供有效提交号",
                        )
                        commit = git(
                            self.root, "rev-parse", "--verify", commit + "^{commit}"
                        )
                        git(self.root, "merge-base", "--is-ancestor", commit, ref)
                        if t.get("base"):
                            git(
                                self.root,
                                "merge-base",
                                "--is-ancestor",
                                t["base"],
                                commit,
                            )
                        require(
                            commit != t.get("base")
                            and all(commit != r.get("commit") for r in t["reports"]),
                            "需要新的开发提交",
                        )
                    else:
                        require(
                            artifact and not commit,
                            "无分支任务需提交本地作品或报告相对路径",
                        )
                    if artifact:
                        artifact = relative(artifact)
                        p = self.root / artifact
                        require(
                            (artifact + "/").startswith(("sessions/", "reports/"))
                            and p.exists()
                            and p.resolve() == p
                            and not any(x.startswith(".") for x in p.parts)
                            and any(
                                (artifact + "/").startswith(x + "/") for x in t["scope"]
                            ),
                            "成果必须在任务允许的本地 sessions 或 reports 范围内",
                        )
                    seq = len(t["reports"]) + 1
                    report = f"reports/{key}/{seq:03d}.md"
                    rec = {
                        "at": now(),
                        "actor": actor,
                        "commit": commit,
                        "branch": t["branch"],
                        "artifact": artifact,
                        "summary": note,
                        "tests": tests,
                        "issues": issues,
                        "issueKind": issue_kind,
                        "file": report,
                    }
                    t["reports"].append(rec)
                    kind_line = f"\n\n遗留问题性质 {issue_kind}" if issue_kind else ""
                    updates[report] = (
                        f"# {key} · 第 {seq} 次交接\n\n{actor} · {rec['at']}\n\n开发分支 {t['branch'] or '无'}\n\n提交 {commit or '无'}\n\n成果 {artifact or '见提交'}\n\n## 摘要\n\n{note}\n\n## 验证\n\n{tests}\n\n## 遗留问题\n\n{issues}{kind_line}\n"
                    )
                    t["metrics"].update(metrics(data))
                    t["status"] = "待验收"
                    no_issues = issue_kind != "rework" and issues.lower() in (
                        "",
                        "无",
                        "none",
                        "n/a",
                        "nil",
                    )
                    tests_ok = not any(
                        w in tests.lower()
                        for w in ("fail", "error", "失败", "未通过", "异常")
                    )
                    if (
                        self.root == ROOT
                        and t["priority"] != "P0"
                        and t["module"] not in ("REL",)
                        and no_issues
                        and tests_ok
                    ):
                        t["status"] = "已完成"
                        t["events"].append(
                            {
                                "at": now(),
                                "action": "approve",
                                "actor": "自动审批",
                                "note": "常规技术任务验证通过，自动验收",
                                "status": "已完成",
                            }
                        )
                elif action == "review":
                    require(old == "待验收" and note, "请填写审查记录")
                elif action in ("approve", "rework"):
                    require(
                        old == "待验收" and note and data.get("confirm") is True,
                        "需要用户明确验收和意见",
                    )
                    t["status"] = "已完成" if action == "approve" else "返工"
                    t["reports"][-1].update(outcome=t["status"], decision=note)
                elif action == "metrics":
                    t["metrics"] = metrics(data)
                else:
                    raise TaskError("未知操作")
            event(t, action, actor, note)
            updates[path_for(key)] = encode(t)
            sha = self.save(updates, f"{key} {action} · {t['status']} · {actor}")
            return {"task": t, "sha": sha}

    def plans(self, revision=None):
        with self.lock():
            changes = {}
            for name in PLANS:
                src = self.root / name
                require(src.is_file() and src.resolve() == src, "规划源文件不可用")
                old = self.file(name).read_text()
                new = src.read_text()
                if old != new:
                    changes[name] = (old, new)
            digest = hashlib.sha256(
                json.dumps(changes, sort_keys=True).encode()
            ).hexdigest()
            if revision is None:
                return {
                    "digest": digest,
                    "diff": "".join(
                        "".join(
                            difflib.unified_diff(
                                old.splitlines(True),
                                new.splitlines(True),
                                fromfile="管理/" + k,
                                tofile="开发/" + k,
                            )
                        )
                        for k, (old, new) in changes.items()
                    ),
                }
            require(changes and digest == revision, "规划已变化，请重新检查差异")
            return self.save({k: v[1] for k, v in changes.items()}, "同步本地规划文档")

    def snapshot(self):
        with self.lock():
            tasks = self.read()
            branches = worktrees(self.root)
            heads = {}
            for line in git(
                self.root,
                "for-each-ref",
                "--format=%(refname:short)%09%(objectname:short)%09%(committerdate:iso-strict)",
                "refs/heads/",
            ).splitlines():
                name, sha, stamp = line.split("\t")
                heads[name] = {"sha": sha, "time": stamp, "checked": name in branches}
            for t in tasks.values():
                if t["reports"] and t["reports"][-1].get("commit"):
                    rev = t["reports"][-1]["commit"]
                    if re.fullmatch("[a-f0-9]{40}", rev):
                        t["changed"] = git(
                            self.root,
                            "diff-tree",
                            "--root",
                            "--no-commit-id",
                            "--name-only",
                            "-r",
                            rev,
                            "--",
                            optional=True,
                        ).splitlines()[:100]
                t["missing"] = missing(t, tasks)
                t["overlaps"] = conflicts(t, tasks)
                b = t["branch"]
                if b and b in heads:
                    ref = self.branch_ref(b)
                    t["commits"] = history(self.root, ref, 5)
                    if b in branches and branches[b].is_dir():
                        t["dirty"] = len(
                            git(
                                branches[b], "status", "--porcelain", "--", *t["scope"]
                            ).splitlines()
                        )
            return {
                "tasks": list(tasks.values()),
                "modules": MODULES,
                "states": STATES,
                "phases": PHASES,
                "branches": heads,
                "history": history(self.dir),
                "branch": BRANCH,
                "docs": {
                    name: self.file(name).read_text()
                    for name in PLANS
                    if self.file(name).is_file()
                },
                "root": str(self.root),
                "management": str(self.dir),
                "head": git(self.dir, "rev-parse", "HEAD"),
            }
