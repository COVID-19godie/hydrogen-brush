"""Non-destructive oil brush checks. Run from the repository root."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from engine.mypaint_canvas import MyPaintCanvas
from engine.canvas_geometry import _blend_layer
out=Path('sessions/monet_oil')
out.mkdir(exist_ok=True,parents=True)
c=MyPaintCanvas(600,720,grain=0)
for i,b in enumerate(['blend_paint','impressionism','imp_details','dry_brush','calligraphy','smudge_paint']):
 name='test'+str(i)
 c.draw_brush_strokes(name,'detail',b,[dict(points=[[x/600,(i+.5)/6,.95],[(x+l)/600,(i+.5)/6,.95]],size_px=s,taper=False,organic=0,color=[40,80,120],opacity=1) for x,l,s in [(40,160,32),(275,65,24),(410,24,12),(490,80,5)]],capture_every=0)
 a=c._get_layer_rgba(c.layers[c._find_idx(name)])[:,:240,3]
 print(b,'width at alpha>=32',np.ptp(np.where(a>=32)[0])+1)
c.render().save(out/'swatches.png')
c.close()
c=MyPaintCanvas(192,128,grain=0)
for count,op in [(0,.8),(15,0)]:
 name=str(count)
 n=c.draw_dab_cluster(name,'detail','calligraphy',.5,.5,.5,.5,count=count,size_px=12,opacity=op)
 print('count,opacity',count,op,'returned',n,'painted pixels',np.count_nonzero(c._get_layer_rgba(c.layers[c._find_idx(name)])[:,:,3]))
for strength in [.22,.5]:
 c.create_layer('flat'+str(strength))
 layer=c.layers[c._find_idx('flat'+str(strength))]
 arr=np.full((128,192,4),[100,100,100,255],np.uint8)
 c._np_to_layer(layer.ptr,arr)
 c._mark_dirty(c._find_idx(layer.name))
 print('flat',c._get_layer_rgba(layer)[64,96].tolist())
 c.apply_impasto(layer.name,strength=strength)
 print(strength,c._get_layer_rgba(layer)[64,96].tolist())
base=np.array([[[0,1,.5],[.2,.4,.6]]],np.float32)
top=np.array([[[0,0,0,0],[255,0,0,255]]],np.uint8)
print('pigment transparent and opaque',_blend_layer(base,top,'pigment',1)*255)
c.close()
import tempfile,zipfile
from xml.etree import ElementTree
with tempfile.TemporaryDirectory() as folder:
 c=MyPaintCanvas(128,128,grain=0,bg_color=(44,132,186))
 c.create_layer('yellow',mix_mode='pigment',opacity=.5)
 layer=c.layers[c._find_idx('yellow')]
 c._np_to_layer(layer.ptr,np.full((128,128,4),[246,206,36,255],np.uint8))
 c._mark_dirty(c._find_idx(layer.name))
 fn=Path(folder)/'mix.ora'
 c.export_ora(fn)
 with zipfile.ZipFile(fn) as z:
  print(ElementTree.fromstring(z.read('stack.xml')).find("stack/layer[@name='yellow']").attrib)
 restored=MyPaintCanvas.from_ora(fn)
 restored.set_paper_style(grain=0)
 print('ORA pixel',c.render().getpixel((64,64)),restored.render().getpixel((64,64)))
 restored.close()
 c.close()
