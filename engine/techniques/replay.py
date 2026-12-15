"""Durable journal and strict replay for reviewed oil trials."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from engine.mypaint_canvas import MyPaintCanvas
from .sequences import draw


def sources(reference, run):
    paths = {'reference': reference}
    for name in ('review.ora', 'regions.json', 'labels.png'):
        path = run / name
        if not path.exists():
            path = run / ('final' if name == 'review.ora' else 'intermediate') / name
        paths[name] = path
    return paths


def identity(paths):
    root = Path(__file__).resolve().parents[1]
    engine = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        engine.update(str(path.relative_to(root)).encode())
        engine.update(hashlib.sha256(path.read_bytes()).digest())
    inputs = {}
    for name, path in paths.items():
        with path.open('rb') as stream:
            inputs[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(schema='hydrogen.oil', version=1, engine_sha256=engine.hexdigest(), inputs=inputs)


def state(canvas):
    layers = canvas.list_layers()
    for meta, layer in zip(layers, canvas.layers):
        meta['rgba'] = hashlib.sha256(canvas._get_layer_rgba(layer).tobytes()).hexdigest()
        meta['oil'] = None if layer.oil is None else hashlib.sha256(layer.oil.tobytes()).hexdigest()
    return dict(layers=layers, rgb=hashlib.sha256(canvas.render().tobytes()).hexdigest())


def scalar(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


class Journal:
    def __init__(self, out, signature, options):
        self.path = out / 'trace.jsonl'
        self.digest = hashlib.sha256()
        self.write('start', signature=signature, options=options)

    def write(self, event, **data):
        line = (json.dumps(dict(event=event, **data), default=scalar, allow_nan=False) + '\n').encode()
        with self.path.open('xb' if event == 'start' else 'ab') as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        self.digest.update(line)

    def finish(self, canvas):
        self.write('finish', sha256=self.digest.hexdigest(), result=state(canvas))


def events(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for line in stream:
            row = json.loads(line)
            if row['event'] == 'finish':
                if row['sha256'] != digest.hexdigest() or stream.read(1):
                    raise ValueError('Damaged journal')
                yield row
                return
            digest.update(line)
            yield row
    raise ValueError('Incomplete journal')


def replay(reference, run, journal, out):
    paths = sources(reference, run)
    rows = events(journal)
    header = next(rows)
    if header['event'] != 'start' or header['signature'] != identity(paths):
        raise ValueError('Input, schema or engine mismatch')
    labels = np.asarray(Image.open(paths['labels.png']))
    total = 0
    with closing(MyPaintCanvas.from_ora(paths['review.ora'])) as canvas:
        pending = None
        applied = []
        for row in rows:
            event = row['event']
            if event == 'stroke_batch' and pending is None:
                pending = row
            elif event in ('applied', 'trial') and pending is not None:
                applied.append((pending, row))
                pending = None
            elif event == 'undone' and pending is None:
                applied.clear()
            elif event == 'trial_failed' and pending is None:
                pass
            elif event == 'accepted' and pending is None and applied:
                for command, result in applied:
                    if result['event'] != 'applied':
                        raise ValueError('Cannot commit trial commands')
                    mask = labels == command['region']
                    canvas.selection_mask = mask.astype(np.float32)[:, :, None]
                    count = draw(canvas, command['layer'], command['brush'], command['strokes'])
                    if not count or count != result['drawn']:
                        raise ValueError('Stroke count mismatch')
                    total += count
                    canvas.timeline.clear()
                    canvas._undo_stack.clear()
                applied.clear()
            elif event == 'finish' and pending is None and not applied:
                canvas.clear_selection()
                if state(canvas) != row['result']:
                    raise ValueError('Layer, oil or RGB mismatch')
                out.mkdir(parents=True, exist_ok=False)
                canvas.render().save(out / 'painting.png')
                canvas.export_ora(out / 'painting.ora')
                return dict(verified=True, strokes=total, rgb=row['result']['rgb'])
            else:
                raise ValueError(f'Unexpected or failed event: {event}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('reference', 'run', 'journal', 'out'):
        parser.add_argument(arg, type=Path)
    print(json.dumps(replay(**vars(parser.parse_args()))))
