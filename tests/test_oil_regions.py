import numpy as np
import pytest

from engine.techniques.planners.regions import rank, select

SIZE = 96
BANDS = [(40, 90, 150), (220, 180, 60), (60, 160, 90)]


def scene():
    """Three hard-edged vertical bands, each one labelled."""
    reference = np.zeros((SIZE, SIZE, 3), np.uint8)
    labels = np.zeros((SIZE, SIZE), np.int32)
    width = SIZE // len(BANDS)
    for index, color in enumerate(BANDS):
        reference[:, index * width:(index + 1) * width] = color
        labels[:, index * width:(index + 1) * width] = index
    items = [dict(name=name, kind='flat') for name in ('sky', 'field', 'hedge')]
    return reference, labels, items


def test_same_seed_reproduces_the_selection():
    reference, labels, items = scene()
    current = reference.copy()
    current[:SIZE // 2, :SIZE // 3] += 40  # half of the sky is wrong, the rest is already right

    first = rank(reference, current, labels, items, seed=7, samples=256)
    assert first == rank(reference, current, labels, items, seed=7, samples=256)
    assert select(reference, current, labels, items, seed=7, samples=256) == [0]
    # The seed is really used: another seed samples other pixels and sees another error.
    assert rank(reference, current, labels, items, seed=8, samples=256) != first


def test_orders_by_remaining_error_and_coverage():
    reference, labels, items = scene()
    current = reference.copy()
    current[:, :SIZE // 3] += 40            # sky: every pixel wrong, nothing covered yet
    current[:SIZE // 2, SIZE // 3:2 * SIZE // 3] += 12  # field: a small step over half the band

    records = rank(reference, current, labels, items, seed=3)
    assert [r['index'] for r in records] == [0, 1, 2]
    assert records[0]['error'] == 40.0 and records[0]['coverage'] == 0.0
    assert 0.0 < records[1]['coverage'] < 1.0 and records[1]['error'] < records[0]['error']
    assert records[2]['skip'] is True and records[2]['reason'] == 'satisfied'
    assert select(reference, current, labels, items, seed=3) == [0, 1]


def test_regions_without_a_real_border_are_low_confidence():
    reference = np.full((SIZE, SIZE, 3), 40, np.uint8)
    reference[:, SIZE // 2:] = (220, 180, 60)
    labels = np.zeros((SIZE, SIZE), np.int32)
    labels[:, SIZE // 4:SIZE // 2] = 1
    labels[:, SIZE // 2:] = 2
    items = [dict(name='flat'), dict(name='edge'), dict(name='light')]
    current = reference + 30

    records = rank(reference, current, labels, items, seed=1)
    flat = next(r for r in records if r['name'] == 'flat')
    assert flat['border'] == 0.0 and flat['confidence'] == 0.0
    assert flat['skip'] is True and flat['reason'] == 'low_confidence'
    assert flat['error'] > 0.0, 'a skipped region must still report its metrics'

    assert sorted(select(reference, current, labels, items, seed=1)) == [1, 2]
    assert 0 in select(reference, current, labels, items, seed=1, min_confidence=0)


def test_empty_and_tiny_regions_are_skipped():
    reference, labels, items = scene()
    labels[:2, :2] = len(items)
    items = items + [dict(name='speck'), dict(name='ghost')]
    current = reference + 30

    records = {r['name']: r for r in rank(reference, current, labels, items, seed=0)}
    assert records['speck']['area'] == 4 and records['speck']['reason'] == 'too_small'
    assert records['ghost']['area'] == 0 and records['ghost']['reason'] == 'empty'
    assert records['ghost']['share'] == 0.0 and records['ghost']['score'] == 0.0


def test_canvas_spanning_region_has_no_border_to_verify():
    reference = np.full((SIZE, SIZE, 3), 120, np.uint8)
    labels = np.zeros((SIZE, SIZE), np.int32)
    record = rank(reference, reference + 30, labels, [dict(name='all')])[0]

    assert record['border'] is None
    assert record['boundary'] == record['compact'] > 0.0
    assert record['skip'] is False


def test_rejects_misaligned_inputs():
    reference, labels, items = scene()
    current = reference.copy()

    with pytest.raises(ValueError):
        rank(reference, current[:SIZE // 2], labels, items)
    with pytest.raises(ValueError):
        rank(reference[:, :, :2], current[:, :, :2], labels, items)
    with pytest.raises(ValueError):
        rank(reference, current, labels[:SIZE // 2], items)
    with pytest.raises(ValueError):
        rank(reference, current, labels, items, samples=0)
    with pytest.raises(ValueError):
        rank(reference, current, labels, items + ['not a region'])
