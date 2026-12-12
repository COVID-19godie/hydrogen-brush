import argparse,hashlib,json
from pathlib import Path
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
seen=set();errors=[];count=0
for line_no,line in enumerate((a.root/'manifest.jsonl').read_text().splitlines(),1):
 try:
  r=json.loads(line); key=r['id']
  if key in seen:errors.append(f'{line_no}: duplicate id {key}')
  seen.add(key); folder=a.root/key
  for name in ('before','after'):
   path=folder/(name+'.png'); digest=hashlib.sha256(path.read_bytes()).hexdigest()
   if digest!=r['sha256'][name]:errors.append(f'{line_no}: {name} hash mismatch')
   with Image.open(path) as im:
    if im.size!=(r['size'],r['size']) or im.mode!='RGB':errors.append(f'{line_no}: invalid {name} image')
  if len(r['action']['strokes'])!=1:errors.append(f'{line_no}: expected one stroke')
  count+=1
 except Exception as e:errors.append(f'{line_no}: {e}')
print(json.dumps({'samples':count,'errors':errors},ensure_ascii=False))
raise SystemExit(bool(errors))
