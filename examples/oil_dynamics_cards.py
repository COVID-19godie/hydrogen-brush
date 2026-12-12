"""Reproduce paired controls for paint transport and elastic brush motion."""
from pathlib import Path
import numpy as np
from engine.mypaint_canvas import MyPaintCanvas


def paint(c, brush, **args):
    st = dict(seed=45,organic=0.,color=[43,99,125],wetness=1.,size_px=105)
    st.update(args)
    return c.draw_brush_strokes('paint','detail',brush,[st],capture_every=0)


def main():
    folder = Path('sessions/oil_dynamics')
    folder.mkdir(exist_ok=True,parents=True)
    c = MyPaintCanvas(920,420,grain=0,bg_color=(231,217,196))
    c.oil_strength=.58
    for y in [.25,.75]:
        for x,col in [(.19,[42,114,125]),(.5,[192,106,49]),(.81,[66,89,135])]:
            paint(c,'oil_knife',points=[[x,y-.16,1.],[x,y+.16,1.]],color=col,size_px=252,thickness=1.1)
    c.dry_oil('paint')
    for x,col in [(.19,[42,114,125]),(.5,[192,106,49]),(.81,[66,89,135])]:
        paint(c,'oil_knife',points=[[x,.59,1.],[x,.91,1.]],color=col,size_px=252,thickness=1.1)
    h = c.layers[c._find_idx('paint')].oil[:,:,0]
    start = h.sum(dtype=float)
    for y in [.25,.75]:
        paint(c,'oil_knife',points=[[.04,y,.88],[.35,y-.06,.95],[.58,y+.06,.95],[.96,y,.82]],
              size_px=72,scrape=True,push=.85)
    after = c.layers[c._find_idx('paint')].oil[:,:,0]
    assert not np.array_equal(after,h)
    print('height before and after',start,after.sum(dtype=float))
    c.render().save(folder/'knife.png')
    c.render(light_angle=135).save(folder/'opposite.png')
    c.export_ora(folder/'knife.ora')
    c.close()
    c = MyPaintCanvas(920,460,grain=0,bg_color=(231,217,196))
    c.oil_strength=.47
    for y,flex in [(.25,0),(.75,1)]:
        pts=[[.07,y+.09,.45],[.24,y-.11,.95],[.34,y+.10,.92],
             [.46,y-.12,.68],[.55,y+.08,.93],[.70,y-.06,.94],[.94,y-.04,.24]]
        paint(c,'oil_impasto',points=pts,size_px=108,elasticity=flex,bristle_count=24)
    c.render().save(folder/'bend.png')
    c.close()


if __name__=='__main__':
    main()
