// The task board has its own navigation state. Only explicit button presses mutate Git.
const rd=(()=>{
 let db,tab='总览',filter={mod:'',owner:'',days:'',status:'',q:''},loading=false,docIndex=0
 const tabs=['总览','任务看板','路线图','训练计划','验收中心','Git 记录','模型统计']
 const eventNames={import:'历史导入',create:'创建',edit:'修改',assign:'分配',unassign:'撤销分配',start:'开工',progress:'进展',block:'阻塞',resume:'恢复',submit:'提交验收',review:'记录审查',approve:'通过',rework:'返工',metrics:'更新用量',cancel:'取消',reopen:'重开',hold:'暂缓'}
 const metricNames={input_tokens:'输入 Token',output_tokens:'输出 Token',cost:'实际费用 ¥',estimate:'估算费用 ¥',quality:'绘画评分'}
 const node=(cls,...nodes)=>{const box=el('div','',cls);box.append(...nodes.filter(Boolean));return box}
 const tag=(str,cls='')=>el('span',str,'rd-tag '+cls)
 const stamp=s=>s?new Date(s).toLocaleString('zh-CN',{hour12:false}):'未知'
 const state=t=>tag(t.status,({'已完成':'green','待验收':'orange','阻塞':'red','返工':'red','进行中':'blueish','已分配':'blueish'})[t.status])
 const summary=items=>{
  const active=items.filter(t=>t.status!=='取消'),done=active.filter(t=>t.status==='已完成').length
  return {total:active.length,done,pct:active.length?Math.round(100*done/active.length):0}
 }
 const task=id=>db.tasks.find(t=>t.id===id)
 const owners=()=>[...new Set(['Codex','Gemini','MiniMax','人工',...db.tasks.map(t=>t.assignee).filter(Boolean)])]
 const title=(s)=>el('h3',s)
 function section(name,...children){return node('rd-panel',title(name),...children)}
 function progress(items){
  const s=summary(items)
  const bar=Object.assign(el('progress'),{max:100,value:s.pct})
  return node('rd-line',bar,el('small',s.done+' / '+s.total+' · '+s.pct+'%'))
 }
 async function request(body){
  const r=await fetch('/rd',body?{method:'POST',headers:{'Content-Type':'application/json','X-Studio':'1'},body:JSON.stringify(body)}:{})
  const v=await r.json().catch(()=>({}))
  if(!r.ok)throw Error(typeof v.detail==='string'?v.detail:'连接失败，请刷新管理台。')
  return v
 }
 async function load(poll=false){
  if(loading)return
  loading=true
  try{
   const data=await request()
   if(page!=='研发中心')return
   if(poll&&(modal.open||document.activeElement.matches('input,textarea,select')))return
   if(poll&&db&&db.head===data.head&&JSON.stringify(db.branches)===JSON.stringify(data.branches)&&JSON.stringify(db.tasks)===JSON.stringify(data.tasks))return
   db=data;render()
  }catch(e){if(page==='研发中心')err(e)}
  finally{loading=false}
 }
 function show(name,...children){
  display(name,node('rd-dialog',...children))
 }
 function feedback(e){
  if(!modal.open)return err(e)
  detail.querySelector('.rd-alert')?.remove()
  const note=el('p',e.message,'rd-alert')
  detail.append(note);note.scrollIntoView({block:'nearest'})
 }
 let saving=false
 async function write(body,returnTask=true){
  if(saving)return
  saving=true
  try{
   const result=await request(body)
   db=await request()
   if(page!=='研发中心')return
   render()
   if(result?.task&&returnTask)openTask(task(result.task.id))
   else show('操作成功',el('p',({setup:'验收口令已设置。',push:'已向 origin 推送管理分支。',planSync:'已更新管理分支规划快照。'})[body.action]||'已保存到本地 Git。'))
  }catch(e){feedback(e)}finally{saving=false}
 }
 function jump(name,extra={}){
  if(modal.open)modal.close()
  tab=name;filter={mod:'',owner:'',days:'',status:'',q:'',...extra}
  render();scrollTo(0,0)
 }
 function card(t){
  const b=btn('',()=>openTask(t),'rd-card')
  b.append(node('rd-line',el('small',t.id),tag(t.priority,t.priority==='P0'?'orange':''),state(t)),
           el('b',t.title),el('small',t.assignee||'未分配'))
  if(t.missing.length)b.append(el('small','等待 '+t.missing.join('、'),'rd-warn'))
  if(t.status==='阻塞')b.append(el('small',t.events.at(-1).note,'rd-warn'))
  if(t.branch)b.append(el('small',t.branch))
  return b
 }
 function rows(items){return items.length?node('rd-cards',...items.map(card)):el('p','暂无匹配的任务。','rd-muted')}
 function kpi(label,value,action){
  const b=btn('',action,'rd-kpi');b.append(el('small',label),el('strong',String(value)));return b
 }
 function overview(box){
  const all=db.tasks,s=summary(all)
  const doneToday=all.filter(t=>t.status==='已完成'&&t.events.some(e=>e.action==='approve'&&new Date(e.at).toDateString()===new Date().toDateString())).length
  const kpis=node('rd-kpis',kpi('项目完成度',s.pct+'%',()=>jump('任务看板')),kpi('已完成',s.done+' / '+s.total,()=>jump('任务看板',{status:'已完成'})))
  for(const status of ['进行中','阻塞','待验收'])kpis.append(kpi(status,all.filter(t=>t.status===status).length,()=>jump(status==='待验收'?'验收中心':'任务看板',{status})))
  kpis.append(kpi('今日验收通过',doneToday,()=>jump('任务看板',{status:'已完成'})))
  const live=all.filter(t=>['进行中','已分配','返工','阻塞'].includes(t.status))
  const ready=all.filter(t=>t.status==='待办'&&!t.missing.length&&!t.overlaps.length).sort((a,b)=>a.priority.localeCompare(b.priority)||a.id.localeCompare(b.id))
  const active=section('当前协作',rows(live),el('small','按任务汇报显示。客户端运行情况见 Agent 管理。'))
  const next=section('可立即分配',rows(ready.slice(0,4)),btn('查看全部待办 →',()=>jump('任务看板',{status:'待办'})))
  const modules=node('rd-modules')
  for(const [id,name] of Object.entries(db.modules)){
   const group=all.filter(t=>t.module===id)
   const b=btn('',()=>jump('任务看板',{mod:id}),'rd-module')
   b.append(node('rd-line',el('b',name),el('small',id)),progress(group))
   modules.append(b)
  }
  box.append(kpis,node('rd-duo',active,next),section('研发模块',modules))
 }
 function matching(t){
  return (!filter.mod||filter.mod===t.module)&&(!filter.owner||filter.owner===t.assignee)&&(!filter.status||filter.status===t.status)&&
    (!filter.q||[t.id,t.title,t.goal,t.assignee].join(' ').toLowerCase().includes(filter.q.toLowerCase()))&&
    (!filter.days||new Date(t.events.at(-1).at).getTime()>=Date.now()-Number(filter.days)*86400000)
 }
 function board(box,stats=false){
  const toolbar=node('rd-actions'),result=node('rd-results')
  const drawResult=()=>{
   const items=db.tasks.filter(matching)
   result.replaceChildren()
   if(stats)return statistics(result,items)
   for(const status of db.states){
    if(filter.status&&filter.status!==status)continue
    const group=items.filter(t=>t.status===status).sort((a,b)=>a.priority.localeCompare(b.priority))
    if(group.length)result.append(section(status+' · '+group.length,rows(group)))
   }
   if(!result.children.length)result.append(el('p','没有匹配的任务。'))
  }
  const options={mod:[['','全部模块'],...Object.entries(db.modules)],owner:[['','全部模型'],...owners().map(x=>[x,x])]}
  if(stats)options.days=[['','全部时间'],['7','近 7 天'],['30','近 30 天'],['90','近 90 天']]
  else options.status=[['','全部状态'],...db.states.map(x=>[x,x])]
  for(const [key,choices] of Object.entries(options)){
   const s=combo(choices,filter[key]);s.onchange=()=>{filter[key]=s.value;drawResult()};toolbar.append(s)
  }
  if(!stats){
   const q=Object.assign(el('input'),{type:'search',placeholder:'搜索编号、目标、模型',value:filter.q})
   q.oninput=()=>{filter.q=q.value;drawResult()};toolbar.append(q)
  }
  box.append(toolbar,result);drawResult()
 }
 function statistics(box,items){
  const units=(n,suffix='')=>n==null?'未知':Number(n.toFixed(3)).toLocaleString('zh-CN')+suffix
  const average=arr=>arr.length?arr.reduce((a,b)=>a+b,0)/arr.length:null
  const time=t=>{
   let start=null,ms=0,found=false
   for(const e of t.events){
    if(['start','resume'].includes(e.action))start=Date.parse(e.at)
    if(['block','submit'].includes(e.action)&&start!==null){ms+=Date.parse(e.at)-start;start=null;found=true}
   }
   return found?ms/60000:null
  }
  box.append(el('p','按最近任务事件筛选。费用和 Token 来自手动登记，未知值不计为零。历史导入不推算验收轮次。','rd-muted'))
  const groups=new Map()
  for(const t of items.filter(t=>t.assignee&&t.status!=='取消')){
   const k=t.assignee+' · '+db.modules[t.module]
   if(!groups.has(k))groups.set(k,[])
   groups.get(k).push(t)
  }
  if(!groups.size)box.append(el('p','尚无符合条件的模型任务。'))
  for(const [name,list] of groups){
   const done=list.filter(t=>t.status==='已完成')
   const judged=list.filter(t=>t.reports[0]?.outcome)
   const costs=done.map(t=>t.metrics.cost).filter(Number.isFinite)
   const values={'完成 / 负责':done.length+' / '+list.length,'首次验收通过率':judged.length?Math.round(100*judged.filter(t=>t.reports[0].outcome==='已完成').length/judged.length)+'% · '+judged.length+' 件':'未知','返工次数':list.flatMap(t=>t.events).filter(e=>e.action==='rework').length,'平均工作耗时':units(average(done.map(time).filter(Number.isFinite)),' 分钟')}
   for(const [k,label] of Object.entries(metricNames)){
    const xs=list.map(t=>t.metrics[k]).filter(Number.isFinite)
    values[label]=xs.length?units(k==='quality'?average(xs):xs.reduce((a,b)=>a+b,0))+' · '+xs.length+' 件':'未知'
   }
   values['合格任务平均成本']=units(average(costs),' 元')+' · '+costs.length+'/'+done.length
   box.append(section(name,node('rd-data',...Object.entries(values).map(([k,v])=>node('rd-cell',el('small',k),el('b',String(v)))))))
  }
 }
 function documentView(box){
  const paths=Object.keys(db.docs)
  const sel=combo(paths.map((s,i)=>[String(i),s]),String(docIndex))
  const doc=el('div','','rd-document')
  sel.onchange=()=>{
   docIndex=Number(sel.value);doc.replaceChildren()
   let code=null
   for(const line of db.docs[paths[docIndex]].split('\n')){
    if(line.startsWith('```')){
     if(code){doc.append(code);code=null}else code=el('pre')
    }else if(code)code.textContent+=line+'\n'
    else if(line.startsWith('#'))doc.append(el(line.startsWith('###')?'h4':'h3',line.replace(/^#+ /,'')))
    else if(line.trim())doc.append(el('p',line.replace(/\[([^\]]+)\]\([^)]+\)/g,'$1').replace(/\*\*|`/g,'').replace(/^- \[ \]/,'☐').replace(/^- \[x\]/,'☑')))
   }
  }
  sel.onchange()
  box.append(node('rd-actions',sel,db.local&&btn('检查规划差异',syncPlans,'on')),doc)
 }
 async function syncPlans(){
  try{
   const data=await request({action:'planPreview'})
   show('规划快照',el('pre',data.diff||'管理分支与当前项目规划一致。'),data.diff&&btn('确认提交以上文档差异',()=>write({action:'planSync',digest:data.digest,confirm:true},false),'blue'))
  }catch(e){feedback(e)}
 }
 function gitPage(box){
  const history=section('管理分支 · '+db.branch,el('small',db.management))
  for(const [sha,at,subject] of db.history)history.append(node('rd-entry',el('code',sha),el('span',subject),el('small',stamp(at))))
  const dev=section('本地分支')
  for(const [name,b] of Object.entries(db.branches))dev.append(node('rd-entry',el('code',b.sha),el('span',name+(b.checked?' · 工作区已挂载':'')),el('small',stamp(b.time))))
  box.append(dev,history)
  if(db.local)box.append(btn('手动同步管理分支到 origin',()=>owner('push'),'on'))
 }
 function render(){
  if(page!=='研发中心')return
  const panel=node('rd')
  const top=node('rd-top',el('h1','研发中心'),tag('本地 Git','green'),btn('＋ 新建任务',()=>editor(),'blue push'))
  const bar=node('rd-tabs',...tabs.map(n=>btn(n,()=>jump(n),n===tab?'on':'')))
  panel.append(top,bar)
  if(!db.hasOwner&&db.local)panel.append(node('rd-line rd-alert',el('span','首次验收前请在 Mac 设置独立的管理口令。'),btn('设置口令',()=>owner('setup'))))
  $('content').replaceChildren(panel)
  if(tab==='总览')overview(panel)
  if(tab==='任务看板')board(panel)
  if(tab==='路线图')documentView(panel)
  if(tab==='训练计划'){
   panel.append(node('rd-actions',el('span','先跑基线，四阶段逐级验收。'),btn('查看训练文档',()=>{docIndex=1;jump('路线图')},'on')))
   db.phases.forEach((n,i)=>{
    const group=db.tasks.filter(t=>t.phase===i)
    panel.append(section(n,progress(group),rows(group)))
   })
  }
  if(tab==='验收中心'){
   const pending=db.tasks.filter(t=>t.status==='待验收')
   panel.append(section('等待你验收 · '+pending.length,rows(pending)),section('返工中',rows(db.tasks.filter(t=>t.status==='返工'))))
  }
  if(tab==='Git 记录')gitPage(panel)
  if(tab==='模型统计')board(panel,true)
 }
 const input=(value='',multi=false)=>Object.assign(el(multi?'textarea':'input'),{value})
 const op=(t,action,data={})=>write({action,id:t.id,revision:t.revision,...data})
 function editor(t={}){
  const module=combo(Object.entries(db.modules),t.module||'WEB')
  module.disabled=!!t.id
  const priority=combo(['P0','P1','P2','P3'].map(x=>[x,x]),t.priority||'P1')
  const phase=combo([['','不属于训练计划'],...db.phases.map((x,i)=>[String(i),x])],String(t.phase??''))
  const fields={title:'任务名称',goal:'目标',acceptance:'验收条件',scope:'允许范围（相对路径，每行一项）',forbidden:'禁止修改',depends:'依赖编号（逗号分隔）'}
  const controls={}
  const labels=Object.entries(fields).map(([k,name])=>{
   const v=t[k]||''
   controls[k]=input(Array.isArray(v)?v.join(k==='scope'?'\n':','):v,!['title','depends'].includes(k))
   return field(name,controls[k])
  })
  show(t.id||'新建任务',node('rd-line',field('模块',module),field('优先级',priority),field('训练阶段',phase)),...labels,btn('保存任务',()=>{
   const values=Object.fromEntries(Object.entries(controls).map(([k,v])=>[k,v.value.trim()]))
   values.scope=values.scope.split(/\n/).map(x=>x.trim()).filter(Boolean)
   values.depends=values.depends.split(/[,，\s]+/).filter(Boolean)
   op(t,t.id?'edit':'create',{...values,module:module.value,priority:priority.value,phase:phase.value===''?null:Number(phase.value)})
  },'blue'))
 }
 function owner(action,t){
  const name={setup:'设置口令',approve:'验收通过',rework:'退回返工',push:'推送管理分支'}[action]
  const pin=input(),again=input(),note=input('',true)
  pin.type=again.type='password'
  show(name,el('p',t?t.id+' · '+t.title:action==='push'?'将规划、所有任务及报告推送至 origin 的 '+db.branch+' 分支。':'请使用至少六位独立口令。'),
   t&&field('验收意见',note),field('管理口令',pin),action==='setup'&&field('再次输入',again),btn('确认'+name,()=>{
    if(action==='setup'&&pin.value!==again.value)return feedback(Error('两次口令不同'))
    if(!confirm('确定'+name+'？'))return
    op(t||{},action,{note:note.value,pin:pin.value,confirm:true,head:db.head})
   },'blue'))
 }
 function assignment(t){
  const who=input('Codex'),branch=input('codex/'+t.id),note=input('',true)
  const list=el('datalist');list.id='rd-models';who.setAttribute('list',list.id)
  for(const x of owners())list.append(new Option(x,x))
  const [override,label]=check('已协调重叠范围',false)
  show('分配 '+t.id,list,field('执行模型（可自填）',who),field('开发分支（仅提交作品或报告时留空）',branch),
   t.overlaps.length&&node('rd-alert',el('p','范围重叠 '+t.overlaps.join('、')),label),field('分配说明或协调理由',note),
   btn('确认分配',()=>op(t,'assign',{assignee:who.value,branch:branch.value,note:note.value,override:override.checked}),'blue'))
 }
 function usage(t){
  const controls={}
  show('累计用量 · '+t.id,el('small','未知留空，评分范围 0–100。'),
   ...Object.entries(metricNames).map(([k,n])=>field(n,controls[k]=Object.assign(input(t.metrics[k]??''),{type:'number',min:0}))),
   btn('保存用量',()=>op(t,'metrics',Object.fromEntries(Object.entries(controls).map(([k,c])=>[k,c.value===''?null:Number(c.value)]))),'blue'))
 }
 function handoff(t,review){
  const quote=s=>"'"+s.replaceAll("'","'\\''")+"'"
  const args=t.id+' --actor '+quote(t.assignee)
  const report=t.reports.at(-1)
  const lines=[t.id+' · '+t.title,t.goal,'验收条件 '+t.acceptance,'允许范围 '+t.scope.join('、'),'禁止修改 '+t.forbidden,'开发分支 '+(t.branch||'无')]
  if(review)lines.push('请只读审查并返回问题和验证建议，不修改文件或验收状态。',JSON.stringify(report))
  else lines.push('执行人 '+t.assignee+'。先核对工作区及分支。','brush-task show '+t.id,
   t.status==='阻塞'?'brush-task resume '+args:t.status==='进行中'?'继续当前任务':'brush-task start '+args,
   report?.decision||'','自行测试并返修，受阻时运行 brush-task block '+args+' "原因"',
   '完成后替换下列占位内容并交接，不推送、不合并、不自行验收。',
   'brush-task submit '+args+(t.branch?' --commit "提交号"':' --artifact "成果相对路径"')+' --summary "摘要" --tests "验证结果" --issues "遗留问题"')
  const text=input(lines.join('\n'),true),msg=el('small')
  text.rows=14
  show('手动交接',text,btn('复制指令',async()=>{
   try{await navigator.clipboard.writeText(text.value);msg.textContent='已复制'}
   catch{text.focus();text.select();msg.textContent=document.execCommand('copy')?'已复制':'请长按复制'}
  },'blue'),msg)
 }
 function openTask(t){
  const actions=node('rd-actions'),s=t.status
  const add=(name,cb)=>actions.append(btn(name,cb))
  if(['待办','已分配','暂缓'].includes(s))add('编辑',()=>editor(t))
  if(s==='待办'&&!t.missing.length)add('分配任务',()=>assignment(t))
  if(['已分配','进行中','阻塞','返工'].includes(s))add('交接指令',()=>handoff(t,false))
  if(s==='待验收'){
   add('审查指令',()=>handoff(t,true))
   if(db.hasOwner)for(const a of ['approve','rework'])add(eventNames[a],()=>owner(a,t))
  }
  for(const [a,states] of Object.entries({review:['待验收'],hold:['待办','已分配','阻塞'],cancel:['待办','已分配','阻塞','暂缓'],unassign:['已分配'],reopen:['暂缓','取消']})){
   if(states.includes(s))add(eventNames[a],()=>{const note=prompt(eventNames[a]+' · 请填写说明');if(note)op(t,a,{note})})
  }
  add('记录用量',()=>usage(t))
  show(t.id+' · '+t.title,node('rd-line',state(t),tag(t.priority),el('b',t.assignee||'未分配')),actions,
   t.missing.length&&el('p','等待 '+t.missing.join('、'),'rd-alert'),
   section('目标',el('p',t.goal),title('验收条件'),el('p',t.acceptance),el('p','允许范围 '+t.scope.join('、')),el('p','禁止修改 '+t.forbidden),el('p','依赖 '+(t.depends.join('、')||'无'))),
   ...t.reports.slice().reverse().map(r=>section('交接 · '+r.actor+' · '+stamp(r.at),el('code',r.commit||r.artifact),el('p',r.summary),el('p','验证 '+r.tests),el('p','遗留 '+r.issues),el('p',r.decision||''))),
   t.branch&&section(t.branch,el('small',t.dirty==null?'未挂载工作区':'范围内未提交文件 '+t.dirty),el('p',(t.changed||[]).join('\n')),title('分支最近提交'),...(t.commits||[]).map(([id,at,msg])=>el('p',id+' '+msg))),
   section('任务记录',...t.events.slice().reverse().map(e=>node('rd-entry',el('small',stamp(e.at)),el('b',e.actor+' · '+eventNames[e.action]),el('span',e.note)))))
 }
 setInterval(()=>{if(page==='研发中心'&&!document.hidden&&!modal.open)load(true)},15000)
 return {load}
})()
