from contextlib import closing

import pytest
from PIL import Image

from engine.techniques.replay import Journal, MyPaintCanvas, identity, replay, sources
from engine.techniques.sequences import draw, restore


@pytest.fixture
def study(tmp_path):
    ref = tmp_path / 'ref.png'
    Image.new('RGB', (72, 48)).save(ref)
    Image.new('L', (72, 48), 1).save(tmp_path / 'labels.png')
    (tmp_path / 'regions.json').write_text('[{}, {"name":"test"}]')
    with closing(MyPaintCanvas(72, 48, grain=0)) as c:
        c.export_ora(tmp_path / 'review.ora')
    signature = identity(sources(ref, tmp_path))
    with closing(MyPaintCanvas.from_ora(tmp_path / 'review.ora')) as c:
        log = c.oil_journal = Journal(tmp_path, signature, {})
        log.region = 1
        strokes = [dict(points=[[.1,.5,.9],[.9,.5,.9]], color=[40,90,150], size_px=12)]
        draw(c, 'discard', 'oil_flat', strokes)
        restore(c)
        draw(c, 'keep', 'oil_flat', strokes, commit=True)
        log.write('accepted')
        log.finish(c)
    return ref, tmp_path, log.path, tmp_path / 'out'


def test_replay(study):
    assert replay(*study)['strokes'] == 1


def test_mismatch(study):
    study[0].write_bytes(b'changed')
    with pytest.raises(ValueError, match='mismatch'):
        replay(*study)
    assert not study[-1].exists()


def test_interrupted(study):
    ref, root, path, out = study
    original = identity(sources(ref, root))
    path.write_bytes(b''.join(path.read_bytes().splitlines(True)[:-1]))
    with pytest.raises(ValueError, match='Incomplete'):
        replay(*study)
    assert not out.exists()
    assert original == identity(sources(ref, root))
