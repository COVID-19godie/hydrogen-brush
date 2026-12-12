"""Paint three diagnostic cards through the normal canvas API."""
from pathlib import Path

from engine.mypaint_canvas import MyPaintCanvas


def card(folder):
    folder.mkdir(parents=True,exist_ok=True)
    c = MyPaintCanvas(880,540,bg_color=(229,215,189),grain=0)
    c.oil_strength = .55
    for i,brush in enumerate(('oil_flat','oil_dry','oil_impasto','oil_knife')):
        y = .095+i*.182
        st = dict(points=[[.075,y,.84],[.36,y-.027,.97],[.68,y+.026,.91],[.925,y,.8]],
                  size_px=72,seed=15,color=[42,93,116],paint_load=.91)
        c.draw_brush_strokes('swatches','detail',brush,[st])
    for i,n in enumerate((1,2,4)):
        x = i/3
        st = dict(points=[[x+.067,.86,.93],[x+.27,.825,.87]],color=[196,122,58],
                  size_px=76,seed=30)
        c.draw_brush_strokes('swatches','detail','oil_impasto',[st]*n)
    c.render().save(folder/'swatches.png')
    c.render(light_angle=135).save(folder/'swatches_reverse.png')
    c.render(relief=False).save(folder/'swatches_flat.png')
    c.close()
    c = MyPaintCanvas(880,320,bg_color=(240,232,217),grain=0)
    for y,layer,wet in ((.265,'dry',0.),(.735,'wet',1.)):
        c.draw_brush_strokes(layer,'detail','oil_flat',[dict(
            points=[[.37,y-.16,.96],[.37,y+.16,.96]],size_px=132,
            color=[248,196,42],wetness=wet)])
        c.draw_brush_strokes(layer,'detail','oil_flat',[dict(
            points=[[.075,y,.96],[.94,y,.96]],size_px=74,
            color=[32,101,184],pickup=.65,paint_load=1.)])
    c.render().save(folder/'pickup.png')
    c.close()


if __name__=='__main__':
    card(Path('sessions/oil_cards'))
