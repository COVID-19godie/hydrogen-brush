"""Run from repository root: .venv/bin/python examples/monet_oil.py"""
import math, random, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.mypaint_canvas import MyPaintCanvas
out=Path('sessions/monet_oil')
out.mkdir(exist_ok=True,parents=True)
W,H=1448,1800
c=MyPaintCanvas(W,H,bg_color=(168,151,130),grain=.85)
r=random.Random(217)
u,choice=r.uniform,r.choice
buf={}
total=0
def rgb(h):
 return list(bytes.fromhex(h)) if isinstance(h,str) else h
def tint(h,j):
 d=r.gauss(0,j)
 return [max(0,min(255,round(v+d+r.gauss(0,j*.53)))) for v in rgb(h)]
def line(h,s,p,op=.85,b='calligraphy',tap=False):
 buf.setdefault(b,[]).append(dict(points=[[x/W,y/H,u(.77,1)] for x,y in p],size_px=s,color=rgb(h),opacity=op,taper=tap,organic=.12,sharp=len(p)==2))
def mark(x,y,h,s,a,l,j=9,op=.81,hairs=0):
 a=math.radians(a)
 dx,dy=math.cos(a),math.sin(a)
 d=u(-.15,.15)*s
 def path(off,len1,len2):
  return [(x+dx*t-dy*k,y+dy*t+dx*k) for t,k in [(-len1,off),(0,off+d),(len2,off)]]
 col=tint(h,j)
 line(col,s,path(0,l*.5,l*.5),op)
 for _ in range(hairs):
  line(tint(col,14),u(1,2.6),path(u(-.43,.43)*s,l*u(.34,.68),l*u(.32,.62)),u(.32,.74),'smudge_paint',True)
def flush(name):
 global total
 for b,st in buf.items():
  total+=c.draw_brush_strokes(name,'detail',b,st,capture_every=0)
  c._undo_stack.clear()
  c.timeline.clear()
 buf.clear()
 print(name,total,flush=True)
 c.render().resize((724,900)).save(out/'preview.png')
def path(h,s,*p,op=.85,b='smudge_paint'):
 line(h,s,list(zip(p[::2],p[1::2])),op,b)
def area(p,pal,s,a,n=1):
 pts=np.array(p,np.int32).reshape(-1,2)
 x,y,w,h=cv2.boundingRect(pts)
 for scale,density in [(1.5,4),(.75,2.6),(.32,1.6)]:
  for _ in range(int(w*h*density*n/(s*s*scale))):
   X,Y=u(x,x+w),u(y,y+h)
   dist=cv2.pointPolygonTest(pts,(X,Y),True)
   if dist<0: continue
   size=min(s*scale*u(.62,1.3),dist*.95+3)
   angle=a(X,Y) if callable(a) else a
   mark(X,Y,choice(pal.split()),size,angle+u(-16,16),min(size*u(1.1,2.8),dist*2+5),7,.86,int(scale<1))
# Open sky, slanted cobalt strokes, warmer towards the horizon
for s,n in [(88,1750),(39,3800),(14,5400)]:
 for i in range(n):
  x,y=u(-24,W+24),u(-24,1370)
  k=max(0,min(1,y/1240))
  col=[66+110*k,100+100*k,137+65*k]
  warm=max(0,1-min(x,W-x)/330)*k
  col=[v*(1-warm)+t*warm for v,t in zip(col,[199,177,151])]
  mark(x,y,col,s*u(.55,1.4),-32+27*k+u(-23,23),s*u(1,3),12,.75,int(s<40))
flush('01 Sky')
for x,y,w,h,n in [(257,245,170,84,155),(244,451,210,153,440),(439,567,220,142,480),(628,527,180,108,300),(365,809,170,50,120),(1192,492,196,70,150),(1181,307,73,56,46),(1024,214,60,14,16),(913,382,116,33,65),(1301,867,167,65,60),(217,90,190,50,46)]:
 for i in range(n):
  X,Y=r.gauss(x,w*.62),r.gauss(y,h*.63)
  f=math.sin(X*.036+Y*.027)+math.cos(Y*.065-X*.013)
  pal='f6e9c8 ebdcbc e2d6c1 fff1d1' if f>.34 else 'a69f99 b6b3ae c9c5ba e1d5c2'
  if X<260:pal='b9afa3 98969c d6caba d4c3aa'
  s=u(5,27)
  mark(X,Y,choice(pal.split()),s,u(-23,23)+(52 if X<210 else 0),u(15,65),9,u(.32,.76),5)
for i in range(1350):
 x,y=u(12,1440),u(0,1170)
 h=choice(["e5d7bd","a7a2a1","c6bfb7"]) if ((x-402)/408)**2+((y-483)/245)**2<1 else [67+y*.088,107+y*.077,146+y*.052]
 path(tint(h,10),u(16,66),x,y,x+u(15,85),y-u(-14,42),op=u(.13,.38),b="blend_paint")
flush('02 Clouds')
# Parasol, ribs converging on its crown
area([358,221,427,157,495,78,622,26,750,28,807,71,858,103,853,134,934,182,883,234,808,279,770,327,700,319,652,342,605,375,531,320,448,344,423,262],
'354939 344937 395235 445238 2d4538 555635 3e583f',29,lambda x,y:math.degrees(math.atan2(y-70,x-627)))
area([442,332,541,181,642,145,775,304,694,315,606,366,535,311],'205246 275544 3d6047 225447 54623d',17,78,.75)
for x,y in [(367,220),(445,344),(605,375),(770,326),(931,185)]:
 path('30342b',5,626,75,(x+626)/2,(y+75)/2-30,x,y,op=.68)
for col,s in [('aba59a',26),('d8c0a0',12),('f5d9ac',4)]:
 path(col,s,462,118,513,73,597,51,626,32,704,34,770,45,op=.84)
path('eee1c0',5,600,50,620,30,628,11)
path('263e2d',7,443,342,514,318,566,339,606,373,661,332,709,319,775,325)
path('493431',9,626,81,685,306,751,562)
path('a27d5e',2,634,113,695,351,748,542)
flush('03 Parasol')
# Boy and straw hat
area([304,1267,330,1111,376,1061,421,1060,463,1109,490,1228,459,1271],'435b69 3e5369 51677a 616c75',17,78)
area([363,1005,408,982,441,1008,417,1060,390,1074,370,1047],'9b5546 87534a 784943',9,73)
path('463735',10,372,1010,382,1015,388,1015)
path('493c38',8,403,1017,414,1020)
path('814339',4,392,1042,404,1043)
path('51493b',15,370,1031,350,1017,372,991,426,993,448,1024,433,1040)
area([347,1012,373,969,411,956,428,962,453,1026,401,995,369,995],'546755 7d896c a99166',9,2)
path('a73534',9,368,988,399,981,429,991)
path('ffe4a3',4,395,961,417,964,437,984)
path('dbc097',4,354,1002,392,990,428,999,451,1019)
path('293d56',18,367,1076,397,1092,418,1065)
path('ffe3a1',5,422,1066,454,1092,472,1137)
path('b19867',9,348,1204,416,1178,454,1189)
flush('04 Boy')
# Dress
area([511,1188,608,1032,680,907,690,851,752,730,967,702,1065,818,1035,833,1080,958,1044,1050,1079,1248,977,1348,679,1293],
'627689 778697 736f7a 68778a 596883 728595 637f96',38,lambda x,y:-29-43*(x-650)/450)
area([525,1183,658,1218,792,1281,883,1286,786,1340,614,1253,521,1214],'514a39 3e392f 675a42 383831',17,28)
for x,y,cx,cy,X,Y in [(742,749,711,828,679,895),(971,740,802,814,694,876),(983,777,861,871,637,970),(981,830,809,953,555,1134),(980,869,872,965,652,1223),(975,917,859,1094,754,1275),(937,970,907,1101,857,1287),(1017,988,983,1149,1000,1271),(1010,760,1047,843,1058,943)]:
 for i in range(74):
  t=u(0,1)
  xx=(1-t)**2*x+2*t*(1-t)*cx+t*t*X
  yy=(1-t)**2*y+2*t*(1-t)*cy+t*t*Y
  a=math.atan2((cy-y)*(1-t)+(Y-cy)*t,(cx-x)*(1-t)+(X-cx)*t)
  d=r.gauss(0,15)
  pal='3e4960 465974 555363 514954' if d<0 else '98a5b0 8e9092 6295bb 9d939c a19784'
  mark(xx-d*math.sin(a),yy+d*math.cos(a),choice(pal.split()),u(3,17),math.degrees(a)+u(-7,7),u(16,89),9,u(.24,.64),2)
for k in range(15):
 x=u(-7,7)
 path(choice(['fff3d2','ded1ce','c5bac5']),u(1,6),981+x,736,1024+x,769,1058+x,804,1027+x,818,1056+x,865,1046+x,899,op=.55)
path('ede6d0',6,713,830,684,864,677,893)
path('393f48',9,514,1177,574,1185,609,1212)
flush('05 Skirt')
# Profile in reflected sky light
area([788,313,813,279,903,294,918,356,877,393,858,431,832,416,807,396,810,367,797,355],'64544a 705f52 796556 534b43',12,12)
area([784,321,794,288,838,263,914,276,951,323,911,379,886,366,884,333,828,304,800,334],'393432 423e38 49443e',10,23)
path('392f2c',6,809,339,819,337,830,341)
path('3f3532',6,846,343,858,343,868,348)
path('aa8965',5,830,348,824,365,834,366)
path('563932',5,818,383,839,381,848,384)
path('424c60',18,791,295,843,262,887,259,963,284)
path('183348',8,814,282,858,273,907,291)
path('aaa693',6,789,296,835,277,886,289,938,330,978,331)
area([715,736,767,653,746,611,782,551,806,488,846,441,890,398,933,429,978,514,949,635,1000,667,1048,713,1017,731,957,727,905,756,801,743,750,753],
'777e7f 808786 7c8994 818d92 627b8b 8e8b7a',23,-53)
area([757,648,842,629,951,585,937,639,888,692,853,725,728,740],'969170 928d71 948968 86887e',16,-17,.45)
path('444d55',10,732,742,818,740,896,752,964,722,1019,727)
path('26384a',13,884,405,851,451,814,463,785,493)
path('345573',9,825,442,812,478,780,500)
path('565660',12,896,427,850,447,813,486)
path('785549',14,752,569,758,628,737,638)
area([747,530,777,552,787,584,757,623,738,597,737,553],'694d46 846559 71544e',8,65)
path('4c3834',6,717,421,755,567,770,594)
for i in range(5):
 path('ac8770',4,742,545+i*9,754,556+i*8,763,571+i*6)
for i in range(30):
 x=u(-9,9)
 path(choice(['f8e7c7','fff8de','dfdccf']),u(1,5),947+x,634+u(-6,9),970+x,660,1012+x,681+u(-6,9),1041+x,713,1018+x,720,op=.6)
for i in range(90):
 y=u(292,391)
 path(choice(['b5bdc4','8597a8','d0cabe','91a4b2']),u(1,7),795,y+u(-6,6),859,y-21,930,y-17,982,y-12,1020,y-44,op=u(.06,.24))
flush('06 Veil and jacket')
# Broken grasses, long cast shadow and buttercups
def field(x,y):
 if abs(x-(688-.42*(y-1290))) < 200+65*math.sin(y*.026+x*.009):
  return '183c34 1f4039 243a3b 3c3437 2d3237 41443d 234032 343b47 584342'
 if math.sin(x*.014+y*.011)+math.sin(x*.026-y*.019)>.45:
  return '465330 757332 88822a 6c6d36 726046 897d45 486034 99913d 585440'
 return '203f31 4a572d 51563a 345535 57523a 686c43 715339 355343 424631'
for s,n in [(52,1300),(23,3300),(9,6600),(4,5000)]:
 for i in range(n):
  x=u(-30,1477)
  y=u(1247+x*.055+r.gauss(0,24),1850)
  a=74+24*math.sin(x/96+y/89)+u(-23,23)
  mark(x,y,choice(field(x,y).split()),u(.52,1.3)*s,a,s*u(1.2,3.5),15,.82,int(s==9))
flush('07 Meadow')
for i in range(2900):
 x=u(0,W)
 y=u(1210,1800)
 if y<1300 and 510<x<1060:continue
 a=math.radians(u(47,98)+math.sin(x/84)*17)
 l=u(24,139)
 h=choice((field(x,y)+' 86833e 756179 396257 9a895a').split())
 dx,dy=l*math.cos(a),l*math.sin(a)
 line(tint(h,16),u(1,8),[(x,y+20),(x-dx*.31,y-dy*.47),(x-dx,y-dy)],u(.45,.94),'smudge_paint',True)
 mark(x-dx,y-dy,h,u(2,9),math.degrees(a)+u(-40,40),u(6,28))
for x,y in [(52,1190),(184,1140),(346,1159),(357,1221),(408,1203),(447,1261),(653,1118),(685,1161),(782,1140),(832,1169),(884,1182),(908,1170),(936,1164),(952,1136),(973,1212),(900,1259),(936,1241),(1055,1226),(1114,1162)]+[(u(0,W),u(1270,1770)) for _ in range(86)]:
 path('6f792c',3,x,y,x+12,y+49,x+u(-14,52),y+110)
 for i in range(11):
  pal='bba017 e2b91b e5c428 b1a119 ffd24a' if y<1270 else '9e8717 9f9827 6e771c'
  mark(r.gauss(x,6),r.gauss(y,4),choice(pal.split()),u(3,9),u(-85,40),u(4,14))
flush('08 Buttercups')
# Lost edges, reflected light on sleeve and veil, small facial planes
def glaze(h,s,op,*p):
 path(h,s,*p,op=op,b='blend_paint')
glaze('827769',39,.92,856,398,859,420,879,408)
glaze('82705e',42,.85,815,327,821,367,841,400,868,370,865,336)
glaze('a0886d',19,.65,816,322,813,348,810,366,827,373)
glaze('514845',24,.7,818,310,861,315,887,335,900,354)
path('51433a',8,808,340,817,337,825,341)
path('493a32',7,842,342,851,340,862,346)
path('37333a',6,815,342,820,344)
path('343136',6,845,345,852,346)
path('b19879',5,831,345,824,361,831,364)
path('754e45',5,819,383,832,382,844,385)
glaze('929ca6',14,.48,795,384,814,367,853,355,915,360,980,335)
glaze('6e8292',26,.56,807,385,855,379,915,377,975,354)
glaze('5a6879',20,.84,826,457,860,429,889,402,912,409)
glaze('9d9685',35,.57,871,446,916,430,946,461)
for i in range(130):
 d=r.gauss(0,21)
 h=choice((['8f907e','999279','a6a392'] if d>0 else ['798a93','637b8a','758894']))
 t=u(0,1)
 x=925-43*t-100*t*t+d*.45
 y=485+224*t-88*t*t+d
 mark(x,y,h,u(4,16),-69+61*t+u(-10,10),u(14,51),6,.46,2)
glaze('8c8c79',24,.65,781,652,855,655,930,623)
glaze('737b81',28,.66,781,607,813,591,851,563)
glaze('8b796a',15,.62,747,541,777,575,757,612)
glaze('956256',31,.73,385,1009,392,1036,414,1038,413,1014)
path('503d3d',7,378,1012,388,1016)
path('573e39',7,402,1017,413,1022)
path('ae6b52',5,392,1022,390,1033,397,1034)
for i in range(260):
 x,y=choice([(1003,704),(1020,807),(869,849),(922,968),(707,1021),(818,1092),(739,914)])
 mark(r.gauss(x,32),r.gauss(y,28),choice(['929299','74889c','9a9b9c','717d90']),u(6,17),u(-64,0),u(12,48),7,u(.15,.36),1)
flush('09 Reflected light')
c.render(include_guides=False).save(out/'monet.png')
c.export_ora(out/'monet.ora')
