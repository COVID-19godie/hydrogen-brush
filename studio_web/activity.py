import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parents[1]


def latest(db, query):
    with closing(sqlite3.connect(f'file:{HOME / db}?mode=ro', uri=True, timeout=.3)) as conn:
        return conn.execute(query, (str(ROOT), str(ROOT) + '/%')).fetchone()


def records(path, base):
    if not path.resolve().is_relative_to(base.resolve()):
        raise ValueError()
    with path.open('rb') as stream:
        offset = max(0, path.stat().st_size - 4000000)
        stream.seek(offset)
        if offset:
            stream.readline()
        for line in stream:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def activity(name, up):
    messages = []
    state = '任务未知'
    if name == 'Codex':
        row = latest('.codex/state_5.sqlite', '''SELECT rollout_path FROM threads
            WHERE archived=0 AND (cwd=? OR cwd LIKE ?) ORDER BY updated_at DESC LIMIT 1''')
        if not row:
            return {}
        path = Path(row[0])
        for event in records(path, HOME / '.codex/sessions'):
            m = event.get('payload') or {}
            if event.get('type') == 'event_msg':
                state = {'task_started': '处理中', 'task_complete': '本轮结束',
                         'turn_aborted': '已中止'}.get(m.get('type'), state)
            if (event.get('type') == 'response_item' and m.get('type') == 'message'
                    and m.get('role') == 'assistant' and m.get('phase') in ('commentary', 'final_answer')):
                messages.extend(c['text'] for c in m['content'] if c.get('type') == 'output_text')
    elif name == 'MiniMax Code':
        row = latest('.minimax/v2/sqlite/runtime-state.sqlite', '''SELECT history_relative_dir,status
            FROM local_runtime_sessions WHERE archived=0 AND (workspace_dir=? OR workspace_dir LIKE ?)
            ORDER BY updated_at_ms DESC LIMIT 1''')
        if not row:
            return {}
        base = HOME / '.minimax/v2/sessions'
        path = base / row[0] / 'messages.jsonl'
        state = {'idle':'空闲', 'aborted':'已中止', 'running':'处理中',
                 'busy':'处理中', 'error':'异常'}.get(row[1], state)
        for record in records(path, base):
            m = record['message']
            if m.get('role') == 'assistant':
                messages.extend(c['text'] for c in m['content'] if c.get('type') == 'text')
    elif name == 'Antigravity':
        brain = HOME / '.gemini/antigravity/brain'
        logs = list(brain.glob('*/.system_generated/logs/transcript.jsonl'))
        if not logs:
            convs = [p for p in (HOME / '.gemini/antigravity/conversations').glob('*.db*') if not p.name.endswith('-shm')]
            if not convs:
                return {}
            newest = max(convs, key=lambda p: p.stat().st_mtime)
            last = newest.stat().st_mtime
            state = '处理中' if up and time.time() - last < 120 else ('本轮结束' if time.time() - last < 1800 else '空闲')
            return dict(state=state, messages=[], last=last, thread=newest.stem)
        path = max(logs, key=lambda p: p.stat().st_mtime)
        last = path.stat().st_mtime
        for event in records(path, brain):
            role = event.get('role') or event.get('author')
            if role in ('model', 'assistant'):
                txt = event.get('text') or event.get('content') or ''
                if isinstance(txt, str) and txt.strip():
                    messages.append(txt.strip())
                elif isinstance(event.get('parts'), list):
                    for part in event['parts']:
                        if isinstance(part, dict) and isinstance(part.get('text'), str) and part['text'].strip():
                            messages.append(part['text'].strip())
        if up and time.time() - last < 120:
            state = '处理中'
        elif time.time() - last < 1800:
            state = '本轮结束'
        else:
            state = '空闲'
        return dict(state=state, messages=[s[:6000] for s in messages[-5:]], last=last,
                    thread=path.parents[2].name)
    elif name == 'qcoder':
        qroot = HOME / '.qoder-cn/projects'
        logs = [p for p in qroot.glob('*brush*/*.jsonl')] or list(qroot.glob('*/*.jsonl'))
        if not logs:
            return {}
        path = max(logs, key=lambda p: p.stat().st_mtime)
        last = path.stat().st_mtime
        for event in records(path, qroot):
            m = event.get('message') or {}
            if event.get('type') == 'assistant' or m.get('role') == 'assistant':
                content = m.get('content')
                if isinstance(content, str) and content.strip():
                    messages.append(content.strip())
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get('text'), str) and part['text'].strip():
                            messages.append(part['text'].strip())
        if up and time.time() - last < 120:
            state = '处理中'
        elif time.time() - last < 1800:
            state = '本轮结束'
        else:
            state = '空闲'
        return dict(state=state, messages=[s[:6000] for s in messages[-5:]], last=last,
                    thread=path.stem)
    else:
        return {}
    last = path.stat().st_mtime
    if state == '处理中' and (not up or time.time() - last > 300):
        state = '进度待确认'
    return dict(state=state, messages=[s[:6000] for s in messages[-5:]], last=last,
                thread=path.stem if name == 'Codex' else path.parent.name)
