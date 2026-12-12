import numpy as np
import pytest

from engine.mypaint_canvas import MyPaintCanvas
from engine.techniques.decision import rank
from engine.techniques.sequences import evaluate, workflow
from engine.techniques.trial import compete


PATH = dict(points=[[.1,.5,.9],[.9,.5,.9]],color=[40,90,150],size_px=12,seed=2,opacity=.7)


@pytest.fixture
def canvas():
    c = MyPaintCanvas(72,48,grain=0)
    try:
        yield c
    finally:
        c.close()


def test_failed_prefix_does_not_stop_recipe(canvas):
    scores = iter([False, True])
    history, commands = evaluate(canvas, 'test', workflow('wet_on_wet',[PATH]),
                                 lambda: dict(eligible=next(scores)))
    assert len(commands) == 2 and not history[0]['eligible'] and history[1]['eligible']
    assert canvas._find_idx('test') == -1
    assert not canvas.timeline and not canvas._undo_stack


def test_exception_restores_existing_film(canvas):
    canvas.draw_brush_strokes('test','detail','oil_flat',[PATH])
    canvas.timeline.clear()
    canvas._undo_stack.clear()
    pixels = np.array(canvas.render())
    film = canvas.layers[canvas._find_idx('test')].oil.copy()
    def fail():
        if len(canvas._undo_stack) == 2:
            raise RuntimeError('stop')
        return {}
    with pytest.raises(RuntimeError, match='stop'):
        evaluate(canvas,'test',workflow('wet_on_wet',[PATH]),fail)
    np.testing.assert_array_equal(pixels, np.asarray(canvas.render()))
    np.testing.assert_array_equal(film, canvas.layers[canvas._find_idx('test')].oil)
    assert not canvas.timeline and not canvas._undo_stack


def test_complete_recipe_against_exact_render(canvas):
    before = np.array(canvas.render())
    for _, brush, strokes in workflow('wet_on_wet',[PATH]):
        canvas.draw_brush_strokes('test','detail',brush,strokes,capture_every=0)
    ref = np.array(canvas.render())
    canvas.undo(2)
    canvas.timeline.clear()
    result, log = compete(canvas,'test',[PATH],['wet_on_wet'],np.ones((48,72),bool),
                          ref,before,sequences=True)
    assert log['planner']=='sequence' and log['drawn']==2
    np.testing.assert_array_equal(result,ref)


def test_goals():
    assert rank('contours',1,.01,0,0) > rank('balanced',1,.01,0,0)
    assert rank('texture',1,0,.1,.1) > rank('balanced',1,0,.1,.1)
