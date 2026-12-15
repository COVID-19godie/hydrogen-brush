"""One work, one read-only projection of the files the studio already owns."""

import json
import re
import zipfile
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
STANDARDS = ("final", "painting", "finish", "oil", "output", "finished", "result")


def role(name):
    p = Path(name.lower())
    dirs = {re.sub(r"^\d+_", "", d) for d in p.parts[:-1]}
    if p.suffix == ".ora":
        return "分层工程"
    if p.suffix in {".mp4", ".mov"}:
        return (
            "延时摄影"
            if p.stem.startswith("timelapse") or "video" in dirs
            else "其他文件"
        )
    if p.suffix in IMAGES:
        if "layers" in dirs or "layer" in dirs:
            return "图层"
        if (
            re.match(r"^(compare_|crop_|mask_|gray_|wm_probe|size_probe|cmp\d)", p.name)
            and "intermediate" in dirs
        ):
            return "临时分析"
        if (
            "analysis" in dirs
            or re.search(
                r"(^|[_-])(comparison|compare|guides?|structure|analysis|diff|edge|mask|crop|labels|heatmap|probe|segments|overlay|review|gray|reference_zoom|prev|wm|refinement)([_-]|$)",
                p.stem,
            )
            or p.stem.startswith(("cmp", "ref_", "gt1", "only_"))
        ):
            return "分析报告"
        if (
            p.stem in ("reference", "original", "source", "ref", "参考图")
            or "reference" in dirs
        ):
            return "参考图"
        if "progress" in dirs or (
            any(re.fullmatch(r"pass-\d+", d) for d in dirs) and p.stem == "final"
        ):
            return "过程图"
        if (not dirs or dirs == {"final"}) and (
            p.stem in STANDARDS
            or ("final" in dirs and re.fullmatch(r"step\d+", p.stem))
        ):
            return "成品"
        if re.match(
            r"^(inspect|canvas|checkpoint|progress|pass_|step|frame|stage|s\d{2}|\d{4,}_)",
            p.name,
        ):
            return "过程图"
        return "其他文件"
    if p.name == "qa_history.jsonl":
        return "日志数据"
    if p.suffix in {".json", ".jsonl"} and (
        re.match(r"^(trace|[a-z]\d+_|stroke|batch)", p.name) or "strokes" in dirs
    ):
        return "笔触数据"
    if (
        p.stem
        in ("report", "regions", "review", "stats", "results", "finish", "ref_analysis")
        or "analysis" in dirs
    ):
        return "分析报告"
    return "其他文件"


def sequence(root, paths):
    names = [n for n in paths if role(n) == "过程图"]
    ranks = {}
    for log in ("intermediate/qa_history.jsonl", "qa_history.jsonl"):
        if log not in paths:
            continue
        if paths[log][0] < 0:
            continue
        with (root / log).open(errors="replace") as lines:
            for i, line in enumerate(lines):
                try:
                    ev = json.loads(line)
                    if ev.get("event") == "inspect":
                        img = ev.get("image_path", "")
                        for name in names:
                            if img == name or img.endswith("/" + name):
                                ranks[name] = i
                except (ValueError, AttributeError):
                    continue
        if ranks:
            break
    if names and all(n in ranks for n in names):
        return sorted(names, key=ranks.get), "按检查日志排序"

    def key(name):
        m = re.search(r"/pass-(\d+)/", "/" + name) or re.match(
            r"^(?:inspect_)?(?:p|pass|step|canvas|stage|frame)?[_-]?(\d+)",
            Path(name).name,
            re.IGNORECASE,
        )
        return int(m[1]) if m else None

    if names and all(key(n) is not None for n in names):
        return sorted(names, key=lambda n: (key(n), n)), "按步骤编号排序"
    return sorted(names, key=lambda n: (paths[n][1], n)), "按保存时间推断"


def index_work(root, paths, manual=""):
    names = [
        n
        for n, v in paths.items()
        if v[0] >= 0
        and not any(
            part.startswith(".") or part == "__pycache__" for part in Path(n).parts
        )
    ]
    meta = {}
    if "manifest.json" in names and 0 <= paths["manifest.json"][0] < 1000000:
        try:
            value = json.loads((root / "manifest.json").read_bytes())
            if isinstance(value, dict):
                meta = value
        except ValueError:
            pass
    declared = meta.get("final_png") or meta.get("final_image") or meta.get("final")
    if isinstance(declared, str) and declared.startswith(str(root) + "/"):
        declared = declared[len(str(root)) + 1 :]

    def rank(n):
        p = Path(n.lower())
        return (
            p.parent == Path("."),
            STANDARDS.index(p.stem) if p.stem in STANDARDS else 99,
            p.suffix != ".png",
            n,
        )

    finals = sorted((n for n in names if role(n) == "成品"), key=rank)
    pairs = [
        n
        for n in names
        if Path(n).parent == Path("final")
        and Path(n).suffix.lower() in IMAGES
        and role(n) == "其他文件"
        and str(Path(n).with_suffix(".ora")) in names
    ]
    finals.extend(sorted(pairs, key=rank))
    if (
        isinstance(declared, str)
        and declared in names
        and role(declared) in ("其他文件", "成品")
        and Path(declared).suffix.lower() in IMAGES
    ):
        finals = [declared] + [n for n in finals if n != declared]
    if manual in finals:
        finals.remove(manual)
        finals.insert(0, manual)
    steps, order = sequence(root, paths)
    cover = next(iter(finals), steps[-1] if steps else "")
    has_report = any(n.lower() == "readme.md" and paths[n][0] >= 0 for n in paths)
    return {
        "cover": cover,
        "finals": finals,
        "steps": steps,
        "order": order,
        "manual": manual if manual in finals else "",
        "previewOnly": bool(cover and not finals),
        "coverTime": paths[cover][1] / 1e9 if cover else 0,
        "hasReport": has_report,
    }


def layer_info(root, names):
    ora = next(
        (n for n in names if n.endswith(".ora") and n.startswith("final/")), None
    )
    if not ora:
        return {}
    try:
        with zipfile.ZipFile(root / ora) as z:
            if z.getinfo("stack.xml").file_size > 2000000:
                return {}
            layers = ElementTree.fromstring(z.read("stack.xml")).iter("layer")
            return {
                l.get("name"): {
                    "opacity": l.get("opacity", "1"),
                    "blend": l.get("composite-op", "normal"),
                    "visible": l.get("visibility", "visible") != "hidden",
                }
                for l in layers
            }
    except (OSError, zipfile.BadZipFile, KeyError, ElementTree.ParseError):
        return {}


LABELS = {
    "init": "建立画布",
    "create_layer": "创建图层",
    "set_layer_props": "调整图层",
    "clear_layer": "清空图层",
    "reference": "加载参考图",
    "stroke": "绘制笔触",
    "dabs": "局部点绘",
    "selection": "调整选区",
    "wash": "铺色",
    "palette": "调色",
    "undo": "撤销",
    "batch_script": "执行脚本",
    "inspect": "检查画面",
    "finish": "完成导出",
    "critic_feedback": "审稿反馈",
    "qa_log": "审稿记录",
    "stroke_batch": "笔触批次",
    "trial": "试画",
    "accepted": "采纳",
    "applied": "应用",
    "undone": "撤回试画",
    "start": "开始记录",
    "failed": "操作失败",
    "watercolor_bleed": "水彩渗色",
    "impasto": "厚涂",
    "smudge": "涂抹",
    "hatch": "排线",
    "strands": "发丝",
    "guides": "辅助线",
    "sketch_underdrawing": "绘制底稿",
    "paint_underlay": "底画",
    "paint_watercolor_wash": "水彩铺色",
}
ACTIONS = {
    "init",
    "reference",
    "stroke",
    "create_layer",
    "set_layer_props",
    "clear_layer",
    "palette",
    "selection",
    "undo",
}


def trace_name(paths):
    return next(
        (
            n
            for n in (
                "final/trace.json",
                "trace.json",
                "trace.jsonl",
                "final/trace.jsonl",
            )
            if n in paths
        ),
        None,
    )


@lru_cache(24)
def summarize(file, stamp):
    if file.suffix == ".json":
        records = json.loads(file.read_bytes())["trace"]
    else:
        with file.open() as f:
            records = [json.loads(line) for line in f if line.strip()]
    logs = []
    count = 0
    actions = set()
    for r in records:
        act = r.get("action") or r.get("event", "")
        actions.add(act)
        a = r.get("args", r)
        number = (
            len(a.get("strokes") or []) if isinstance(a.get("strokes"), list) else 0
        )
        count += number
        fields = [
            str(a.get(k) or "")
            for k in (
                "stage",
                "layer",
                "brush_type",
                "brush",
                "technique",
                "note",
                "verdict",
                "feedback",
            )
        ]
        if act == "create_layer":
            fields.append(a.get("name", ""))
        if act == "undo":
            fields.append(str(a.get("count", 1)) + " 次")
        if number:
            fields.append(f"{number:,} 笔")
        if act == "batch_script":
            fields.append(str(a.get("lines", "?")) + " 行 · 未记录脚本内的笔触")
        if a.get("score") is not None:
            fields.append("评分 " + str(a["score"]))
        logs.append(
            {
                "time": r.get("ts"),
                "wall": r.get("wall_ts"),
                "action": LABELS.get(act, act),
                "text": " · ".join(str(v) for v in fields if v)[:500],
            }
        )
    reason = ""
    if "batch_script" in actions:
        reason = "脚本只记录了行数，缺少逐笔参数。"
    elif file.suffix == ".json" and not actions <= ACTIONS:
        reason = "暂不支持还原这些操作：" + "、".join(sorted(actions - ACTIONS))
    elif not count:
        reason = "没有可校验的笔触参数。"
    elif file.suffix == ".jsonl" and (
        "finish" not in actions or "start" not in actions
    ):
        reason = "油画记录不完整。"
    return logs, count, reason


def describe(root, paths, manual, allowed):
    result = index_work(root, paths, manual)
    logs = []
    count = 0
    reason = "未找到完整绘画轨迹。"
    trajectory = trace_name(paths)
    for n in (trajectory, "intermediate/qa_history.jsonl", "qa_history.jsonl"):
        if not n or n not in paths:
            continue
        try:
            events, total, err = summarize(root / n, paths[n])
            logs.extend({**e, "source": n} for e in events)
            if n == trajectory:
                count, reason = total, err
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            if n == trajectory:
                reason = "轨迹格式不完整，无法验证。"
    if not result["finals"]:
        reason = "没有可用于像素校验的独立成图。"
    dims = []
    if result["cover"]:
        try:
            with Image.open(root / result["cover"]) as im:
                dims = list(im.size)
        except OSError:
            pass
    layers = layer_info(root, paths)
    items = []
    for n, v in paths.items():
        p = Path(n)
        if (
            v[0] < 0
            or p.suffix.lower() not in allowed
            or any(part.startswith(".") or part == "__pycache__" for part in p.parts)
        ):
            continue
        kind = "成品" if n in result["finals"] else role(n)
        if kind == "临时分析":
            kind = "分析报告"
        layer = layers.get(re.sub(r"^\d+_", "", p.stem)) if kind == "图层" else None
        items.append(
            {"name": n, "kind": kind, "n": v[0], "t": v[1] / 1e9, "layer": layer}
        )
    report_name = next((n for n in paths if n.lower() == "readme.md" and paths[n][0] >= 0), None)
    report_text = ""
    if report_name and paths[report_name][0] < 500000:
        try:
            report_text = (root / report_name).read_text(encoding="utf-8", errors="replace")
        except OSError:
            report_text = ""
    tool_stats = None
    if "tool_stats.json" in paths and 0 <= paths["tool_stats.json"][0] < 500000:
        try:
            parsed_stats = json.loads((root / "tool_stats.json").read_text(encoding="utf-8"))
            if isinstance(parsed_stats, dict):
                tool_stats = parsed_stats
        except (OSError, ValueError):
            tool_stats = None
    return {
        **result,
        "files": items,
        "logs": logs,
        "count": count,
        "reason": reason,
        "dimensions": dims,
        "report": report_text,
        "toolStats": tool_stats,
    }
