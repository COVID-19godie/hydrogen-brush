"""Run python -m examples.batched_strokes SESSION on a fresh experimental canvas.

Each request paints one stage. If a request is interrupted, inspect the layer
before retrying. Undo the affected batch only if applied, or replay completed
stages on a fresh canvas. A checkpoint preview alone cannot restore wet paint.
"""
import argparse
import json
from urllib.parse import quote

from brush_cli import _http_json


def script(start, end, seed=2026):
    if not (0 <= start < end <= 120 and isinstance(seed, int) and seed >= 0):
        raise ValueError("invalid stroke interval or seed")
    return f"""paths = []
for i in range({start}, {end}):
    x = 0.05 + (i % 12) * 0.075
    y = 0.1 + (i // 12) * 0.082
    rise = 0.024 * math.sin(i * 0.34)
    paths.append(dict(points=[[x, y], [x+0.04, y+rise], [x+0.072, y+rise*0.6]],
                      color=[48+i%80, 116+i//3, 140-i//2], size_px=5,
                      seed={seed}+i))
c.stroke("study", "oil_flat", paths, stage="blockin", capture_every=0)
"""


def run(send, *, batch_size=40, seed=2026):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    requests = 0
    for start in range(0, 120, batch_size):
        result = send({"code": script(start, min(120, start + batch_size), seed)})
        if not result.get("ok"):
            raise RuntimeError(f"Inspect the study layer before retrying stage {requests+1}")
        requests += 1
    return {"requests": requests, "planned_strokes": 120, "layers": result["layers"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    session = quote(parser.parse_args().session, safe="")
    print(json.dumps(run(lambda body: _http_json(
        "POST", f"/sessions/{session}/batch_script", body, timeout=180))))
