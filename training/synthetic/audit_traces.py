"""Read-only inventory of painting traces. Does not copy or modify sessions."""
import argparse,collections,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('sessions'));a=p.parse_args()
seen={}; projects=collections.defaultdict(lambda:{'files':[],'sha':None,'events':0,'strokes':0,'stages':collections.Counter(),'layers':collections.Counter(),'replayable':True})
for f in sorted(a.root.rglob('trace.json'))+sorted(a.root.rglob('trace.jsonl')):
 try:
  raw=f.read_bytes();sha=hashlib.sha256(raw).hexdigest()
  d=json.loads(raw) if f.name=='trace.json' else {'trace':[json.loads(x) for x in raw.decode().splitlines() if x.strip()]}
  tr=d.get('trace',[]);init=next((e.get('args',{}) for e in tr if e.get('action')=='init'),{})
  sid=d.get('session_id') or init.get('session_id') or str(f.parent)
  project=projects[sid];project['files'].append(str(f));project['sha']=sha;project['duplicate_of']=seen.get(sha)
  if sha not in seen:seen[sha]=str(f)
  else:continue
  project['events']=len(tr)
  for e in tr:
   act=e.get('action');args=e.get('args',{})
   if act=='stroke':
    arr=args.get('strokes',[]);project['strokes']+=len(arr)
    project['stages'][args.get('stage') or 'unknown']+=len(arr)
    project['layers'][args.get('layer') or 'unknown']+=len(arr)
    if not isinstance(arr,list):project['replayable']=False
  if not isinstance(tr,list):project['replayable']=False
 except Exception as e:projects[str(f)]={'files':[str(f)],'error':str(e)}
out=[]
for sid,v in projects.items():
 out.append({'session':sid,**v,'stages':dict(v['stages']),'layers':dict(v['layers']),'unique':v.get('duplicate_of') is None})
print(json.dumps({'trace_files':sum(len(v['files']) for v in projects.values()),'unique_sessions':sum(v.get('unique',False) for v in out),'unique_strokes':sum(v.get('strokes',0) for v in out if v.get('unique')),'sessions':out},ensure_ascii=False,indent=2))
