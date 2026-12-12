import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("torch")
from examples.oil_benchmark import metrics, propose


def test_identity():
    a = np.zeros((93, 81, 3), np.uint8)
    a[20:55] = 255
    result = metrics(a, a)
    assert result['edge_f1'] == 1
    assert result['deltaE76'] == result['rgb_mae'] == 0


def test_last_partial_cell():
    ref = np.full((93, 81, 3), 130, np.uint8)
    error = np.zeros(ref.shape[:2])
    rng = np.random.default_rng(1)
    assert not propose(ref, error, 8, rng)
    error[-1,-1] = 100
    strokes = propose(ref, error, 8, rng)
    assert len(strokes) == 1
    st = strokes[0]
    assert st['size_px'] >= 3
    start, _, end = np.array(st['points'])[:,:2]*[81,93]
    assert np.linalg.norm(end-start) > st['size_px']
    np.testing.assert_allclose((start+end)/2, [80,92])
