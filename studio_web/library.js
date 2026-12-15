// Loaded after player helpers, before the first refresh.
let library={works:[],models:[]}, shown=[], selectedWorks=new Set(), waiting=false
const management=$('management')
const money=n=>n<0?'−'+size(-n):size(n)
const modelName=id=>{
 const m=library.models.find(x=>x.id===id)
 return m?[m.name,m.version].filter(Boolean).join(' '):'未分类'
}
function combo(options,value=''){
 const input=el('select')
 for(const [id,label] of options)input.add(new Option(label,id))
 input.value=value
 return input
}
function field(title,input){
 const label=el('label',title)
 label.append(input)
 return label
}
function check(title,on=true){
 const input=Object.assign(el('input'),{type:'checkbox',checked:on})
 return [input,field(title,input)]
}
function display(title,...nodes){
 detail.replaceChildren(el('h3',title),...nodes)
 if(!modal.open)modal.showModal()
}
async function api(path,body){
 const r=await fetch('/library'+path,body?{method:'POST',headers:{'Content-Type':'application/json','X-Studio':'1'},body:JSON.stringify(body)}:{})
 if(!r.ok){
  const e=await r.json().catch(()=>({}))
  throw Error(typeof e.detail==='string'?e.detail:'请求失败，请刷新检查连接和输入')
 }
 return r.json()
}
async function loadLibrary(){
 library=await api('')
 const f=$('byModel'),v=f.value
 f.replaceChildren(new Option('全部模型',''),new Option('未分类','none'),...library.models.map(m=>new Option(modelName(m.id),m.id)))
 f.value=[...f.options].some(x=>x.value===v)?v:''
 $('health').textContent=library.health?'':'无法确认画室状态，文件操作已暂停'
}
function modalError(e){display('无法完成操作',el('p',e.message))}
async function task(body){
 if(waiting)return
 waiting=true
 modal.oncancel=e=>e.preventDefault()
 modal.firstElementChild.disabled=true
 try{
  const progress=el('p','正在检查…')
  display(body.action==='preview'?'正在试压缩并校验原件':'正在处理',progress)
  const key=await api('/jobs',body)
  while(true){
   const j=await api('/jobs/'+key)
   if(j.finished)return j
   progress.textContent=(j.total?j.done+' / '+j.total+'　':'')+(j.current||'扫描中…')
   await new Promise(r=>setTimeout(r,500))
  }
 }catch(e){modalError(e)}
 finally{waiting=false;modal.oncancel=null;modal.firstElementChild.disabled=false}
}
async function perform(action,extra={},ids=[...selectedWorks]){
 const r=await task({action,ids,...extra})
 if(!r)return
 selectedWorks.clear()
 await refresh()
 if(r.errors?.length)display('以下操作未完成',el('pre',r.errors.join('\n')))
 else display(action==='purge'?'已永久删除':'处理完成',el('p','已处理 '+r.done+' 件作品。'))
}
function editModel(m={}){
 const input=(type,value)=>Object.assign(el('input'),{type,value})
 const name=input('text',m.name||''),version=input('text',m.version||''),color=input('color',m.color||'#435bf0'),position=input('number',m.position??library.models.length+1)
 const form=el('div','','model-form')
 form.append(field('模型名称',name),field('版本',version),field('颜色',color),field('显示顺序',position))
 async function saveModel(remove){
  if(remove&&!confirm('删除此分类？所属作品将回到未分类，文件保持原位。'))return
  try{
   await api('/model',{id:m.id||'',name:remove?m.name:name.value,version:version.value,color:color.value,position:Number(position.value),remove})
   await loadLibrary();draw();modelManager()
  }catch(e){modalError(e)}
 }
 display(m.id?'编辑模型':'新建模型',form,btn('保存',()=>saveModel(false),'blue'),btn('返回',modelManager))
 if(m.id)detail.append(btn('删除分类',()=>saveModel(true),'danger'))
}
function modelManager(){
 display('模型管理',el('p','实际绘画模型由你指定。调整分类不移动原文件。'),btn('＋ 新建模型',()=>editModel(),'blue'))
 for(const m of library.models){
  const row=el('div','','bar'),dot=el('b','●')
  dot.style.color=m.color
  row.append(dot,el('span',modelName(m.id)),el('small',library.works.filter(w=>w.model===m.id).length+' 件'),btn('编辑',()=>editModel(m),'push'))
  detail.append(row)
 }
}
function assign(){
 const sel=combo([['','未分类'],...library.models.map(m=>[m.id,modelName(m.id)])])
 display('指定模型 · '+selectedWorks.size+' 件',sel,btn('应用分类',()=>perform('assign',{model:sel.value}),'blue'),btn('管理模型',modelManager))
}
function breakdown(data){
 const box=el('div','','breakdown')
 const total=Object.values(data).reduce((a,b)=>a+b,0)
 for(const [name,n] of Object.entries(data).sort((a,b)=>b[1]-a[1])){
  const bar=el('progress')
  bar.max=total||1;bar.value=n
  box.append(el('span',name),bar,el('span',size(n)))
 }
 return box
}
function storage(){
 const models=new Map(),types=new Map()
 let total=0,saved=0,trash=0
 for(const w of library.works){
  const n=w.size||0
  total+=n
  if(w.trash)trash+=n
  if(w.original)saved+=w.original-n
  const label=modelName(w.model)
  models.set(label,(models.get(label)||0)+n)
  for(const [type,count] of Object.entries(w.types||{}))types.set(type,(types.get(type)||0)+count)
 }
 const dup=el('div')
 display('存储管理中心',el('h2',size(total)+' · 作品及回收站'),el('p','归档净节省 '+money(saved)+'　回收站 '+size(trash)),
  btn('扫描在库重复文件',async()=>{
   const j=await task({action:'scan'})
   if(!j)return
   if(j.errors)return display('扫描失败',el('pre',j.errors.join('\n')))
   display('重复文件',el('p',j.duplicates.length+' 组 · 理论重复量 '+size(j.recoverable)+'，未删除任何文件。'),
    el('pre',j.duplicates.map(list=>list.join('\n')).join('\n\n')||'未发现重复文件'),btn('返回',storage))
  },'blue'),btn('按大小整理',()=>{modal.close();$('sort').selectedIndex=2;navigate('我的作品')}),
  btn('查看回收站',()=>{modal.close();navigate('回收站')}),
  dup,el('h4','各模型占用'),breakdown(Object.fromEntries(models)),el('h4','文件类型 · 已归档作品按压缩包统计'),breakdown(Object.fromEntries(types)),
  el('small','仅统计作品目录文件大小，不含共享素材、临时试压缩和数据库。'))
}
function archive(){
 const local=library.local
 const mode=combo(local?[['lean','精简归档'],['full','完整归档'],['final','仅留成品']]:[['full','完整归档']],local?'lean':'full')
 const crf=combo([['0','原画质'],['24','标准 · CRF 24'],['28','省空间 · CRF 28'],['32','极限 · CRF 32']],'28')
 const [ora,oraRow]=check('保留 ORA 工程'),[video,videoRow]=check('保留延时摄影',false)
 const quality=field('视频质量',crf),desc=el('p')
 function update(){
  oraRow.hidden=mode.value!=='lean'
  videoRow.hidden=mode.value!=='final'
  quality.hidden=mode.value==='full'||mode.value==='final'&&!video.checked
  desc.textContent={full:'完整保留所有文件，可逐文件校验恢复。',lean:'去除已识别临时分析图，整理笔触并无损压缩过程图。可选择保留工程。',final:'仅保留成品、参考图和未识别文件。将移除已识别的笔触、图层、工程、过程图及分析记录。'}[mode.value]
 }
 video.onchange=mode.onchange=update;update()
 display('归档 '+selectedWorks.size+' 件作品',mode,desc,oraRow,videoRow,quality,el('p','先在临时目录试压缩，确认前原件保持不变。'),
  btn('预览空间与文件变化',async()=>{
   const j=await task({action:'preview',ids:[...selectedWorks],mode:mode.value,ora:ora.checked,video:video.checked,crf:Number(crf.value)})
   if(!j)return
   const list=el('div')
   let savings=0
   for(const r of j.results||[]){
    savings+=r.info.original-r.info.size
    list.append(el('h4',r.source+'　'+size(r.info.original)+' → '+size(r.info.size)))
    if(r.removed.length)list.append(el('b','将永久移除'),el('pre',r.removed.join('\n')))
    if(r.changed.length)list.append(el('b','将转换，原文件字节不可恢复'),el('pre',r.changed.join('\n')))
   }
   display('预计净节省 '+money(savings),list)
   if(j.errors?.length)detail.append(el('pre','跳过以下作品\n'+j.errors.join('\n')))
   if(!j.ticket)return
   const cancel=()=>{api('/jobs',{action:'cancel',ticket:j.ticket}).catch(()=>{})}
   modal.addEventListener('close',cancel,{once:true})
   detail.append(el('p','预览保留 30 分钟。归档后请先恢复再继续编辑。'),btn('取消',()=>modal.close()),btn('确认归档 '+j.results.length+' 件',()=>{
    if(mode.value!=='full'&&!confirm('再次确认：上述移除或转换的原文件无法通过恢复归档找回。继续？'))return
    modal.removeEventListener('close',cancel)
    perform('commit',{ticket:j.ticket,confirm:true},[])
   },'blue'))
  },'blue'))
}
function purge(works){
 const ids=works.map(w=>w.id)
 display('永久删除 '+ids.length+' 件作品',el('pre',works.map(w=>w.source).join('\n')),btn('取消',()=>modal.close()),btn('永久删除',()=>{
  if(confirm('永久删除以上 '+ids.length+' 件作品？此操作无法撤销。'))perform('purge',{confirm:true},ids)
 },'danger'))
}
function actions(){
 const bar=$('bulk'),picked=shown.filter(w=>selectedWorks.has(w.id))
 const all=shown.length&&picked.length===shown.length
 bar.replaceChildren(btn(all?'取消全选':'全选',()=>{selectedWorks=all?new Set():new Set(shown.map(w=>w.id));draw()}),el('small','已选 '+picked.length+' / '+shown.length))
 if(page==='回收站'&&library.local&&library.works.some(w=>w.trash))bar.append(btn('清空回收站',()=>purge(library.works.filter(w=>w.trash)),'danger'))
 if(!picked.length)return
 bar.append(btn('指定模型',assign,'on'))
 if(!library.health)return
 if(picked.some(w=>['会话开启','绘制中','受保护'].includes(w.status))){
  bar.append(el('small','请先取消选择受保护或会话未关闭的作品'))
  return
 }
 if(picked.every(w=>!w.trash&&w.state==='active'))bar.append(btn('归档',archive,'blue'))
 if(picked.every(w=>w.trash||w.state==='archive'))bar.append(btn('恢复',()=>perform('restore'),'on'))
 if(picked.every(w=>!w.trash))bar.append(btn('移入回收站',()=>{if(confirm('将选中的 '+picked.length+' 件作品移入回收站？'))perform('trash')},'danger'))
 if(picked.every(w=>w.trash)&&library.local)bar.append(btn('永久删除所选',()=>purge(picked),'danger'))
}
function filterWorks(q){
 const state=$('byState').value,model=$('byModel').value,days=+$('byTime').value,cap=$('bySize').value
 shown=library.works.filter(w=>{
  if(page==='回收站'){if(!w.trash)return false}
  else if(page==='已归档'){if(w.trash||w.state!=='archive')return false}
  else {
   if(w.trash||w.state!=='active')return false
   if(page==='实时画室'){
    if(!['会话开启','绘制中'].includes(w.status)||w.test)return false
   }else if(state==='测试记录'){if(!w.test)return false}
   else if(w.test||state==='可整理'&&(!['已完成','未完成'].includes(w.status)||Date.now()/1000-w.time<60)
       ||state&&state!=='可整理'&&w.status!==state)return false
  }
  if(model&&(w.model||'none')!==model)return false
  if(days&&Date.now()/1000-w.time>days*86400)return false
  const n=w.size/1048576
  if(cap==='s'&&n>=10||cap==='m'&&(n<10||n>=100)||cap==='l'&&n<100)return false
  return !q||w.source.toLowerCase().includes(q)||modelName(w.model).toLowerCase().includes(q)
 })
 selectedWorks=new Set(shown.filter(w=>selectedWorks.has(w.id)).map(w=>w.id))
 actions()
}
function decorate(box,pic,d){
 const w=d.w
 const tag=el('span',modelName(w.model),'author')
 const color=library.models.find(m=>m.id===w.model)?.color||'#9099aa'
 tag.style.borderLeft='4px solid '+color
 const state=btn(w.status,()=>{
  display(d.name,el('p','原始来源 '+w.source+' · '+modelName(w.model)),el('small',w.count+' 个文件 · 最近写入 '+new Date(d.t*1000).toLocaleString()),el('h4',w.status+' · '+size(d.n)),breakdown(w.types||{}))
  if(['会话开启','绘制中'].includes(w.status))detail.append(el('p','画室仍持有这个作品。请在原画室完成并关闭会话后再归档或删除。'))
  if(w.original)detail.append(el('p',({full:'完整归档',lean:'精简归档',final:'仅留成品'})[w.mode]+' · 原大小 '+size(w.original)+' · 净节省 '+money(w.original-w.size)))
 },'state')
 state.addEventListener('click',e=>e.stopPropagation())
 const check=Object.assign(el('input'),{type:'checkbox',checked:selectedWorks.has(w.id),className:'select-work',title:'选择 '+d.name})
 check.onclick=e=>{e.stopPropagation();if(check.checked)selectedWorks.add(w.id);else selectedWorks.delete(w.id);actions()}
 box.append(check,tag,state)
 if(w.state==='archive')pic.replaceChildren(Object.assign(el('img'),{src:'/library/cover/'+w.id,alt:d.name,loading:'lazy',onerror:()=>pic.replaceChildren(el('span','已归档'))}))
 if(w.trash||w.state==='archive'||w.status==='受保护')box.onclick=()=>state.click()
}
$('models').onclick=modelManager
$('storage').onclick=storage
for(const id of ['byState','byTime','bySize','byModel'])$(id).onchange=()=>draw()
