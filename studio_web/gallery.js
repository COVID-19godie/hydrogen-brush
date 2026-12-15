let page=location.pathname==='/research'?'研发中心':'我的作品',art=null,current=null,epoch=0,listView=false,returnY=0,player=null,settings={}
const home='我的作品',navItems=['我的作品','实时画室','研发中心','Agent 管理','已归档','回收站','设置']
const icons=[
'M3 6h7l2 2h9v12H3z M3 10h18',
'M2 12h4l3-7 5 14 3-7h5',
'M3 4h18v16H3z M9 4v16 M15 4v16 M5 8h2 M11 12h2 M17 9h2',
'M5 7h14v12H5z M12 7V3 M9 12v2 M15 12v2 M2 11v4 M22 11v4',
'M3 4h18v5H3z M5 9v11h14V9 M10 13h4',
'M3 6h18 M6 6l1 15h10l1-15 M9 6V3h6v3 M10 10v7 M14 10v7',
'M3 6h6m4 0h8 M3 12h12m4 0h2 M3 18h3m4 0h11 M9 4h4v4H9z M15 10h4v4h-4z M6 16h4v4H6z']
const filters=['byState','byModel','byTime','bySize','query','sort']
function icon(i){
 const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg'),path=document.createElementNS(ns,'path')
 svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('aria-hidden','true')
 path.setAttribute('d',icons[i]);svg.append(path);return svg
}
function navButton(name){
 const b=btn(name,()=>navigate(name),page===name?'on':'')
 b.prepend(icon(navItems.indexOf(name)))
 return b
}
function menu(){
 const more=btn('更多',()=>display('更多',...navItems.slice(4).map(n=>btn(n,()=>{modal.close();navigate(n)}))),navItems.indexOf(page)>=4?'more on':'more')
 more.prepend(icon(6))
 $('side').replaceChildren(...navItems.map(navButton),more)
}
function err(e){$('error').hidden=false;$('error').textContent=e.message||'工作台连接中断，请刷新或重新扫码。'}
function clean(){
 epoch++
 pause()
 if(player){
  player.stopped=true
  clearTimeout(player.timer)
  api('/player/'+player.token+'/close',{}).catch(()=>{})
  if(player.blob)URL.revokeObjectURL(player.blob)
  player=null
 }
 $('studio').hidden=true
 $('stage').replaceChildren()
 delete $('stage').dataset.sig
 $('error').hidden=true
 $('content').replaceChildren()
 $('grid').replaceChildren()
 $('info').textContent=''
 $('crumb').replaceChildren()
 $('status').hidden=true
 $('prefs').hidden=true
 $('home').hidden=true
}
function leave(){
 current=null;art=null;files=[];work='';cat=''
 resetPlayer()
}
function navigate(name){
 settings[page]=filters.map(id=>$(id).value)
 leave()
 selectedWorks.clear()
 page=name
 history.replaceState(null,'',page==='研发中心'?'/research':'/')
 filters.forEach((id,i)=>$(id).value=settings[name]?.[i]??(id==='sort'?'最近修改':''))
 $('byState').value=['已归档','回收站'].includes(page)?page:page==='实时画室'?'':$('byState').value
 draw();scrollTo(0,0)
 if(name==='Agent 管理')agents().catch(err)
}
function back(){
 leave();draw()
 requestAnimationFrame(()=>scrollTo(0,returnY))
}
function shell(){
 menu()
 $('space').replaceChildren(el('small','作品占用'),el('strong',size(library.works.reduce((sum,w)=>sum+(w.size||0),0))),btn('存储管理',storage))
}
function draw(){
 if(current&&art){renderWork();return}
 clean();shell()
 $('crumb').append(el('span','氢画室'),el('small','/'),el('b',page))
 if(page==='研发中心'){rd.load();return}
 if(page==='设置'){$('prefs').hidden=false;$('pairSettings').hidden=!library.local;return}
 if(page==='Agent 管理'){$('status').hidden=false;return}
 $('home').hidden=false
 $('title').textContent=page
 management.hidden=false
 $('byState').hidden=page!==home
 filterWorks($('query').value.trim().toLowerCase())
 $('count').textContent=shown.length+' 件'
 $('grid').className=listView?'grid list':'grid'
 const cmp=(a,b)=>[b.time-a.time,a.source.split('/')[1].localeCompare(b.source.split('/')[1],'zh',{numeric:true}),b.size-a.size][$('sort').selectedIndex]
 for(const w of shown.sort(cmp)){
  const [owner,name]=w.source.split('/')
  const box=el('div','','item'),pic=el('div','','preview')
  box.tabIndex=0;box.title=w.source
  box.onclick=()=>openWork(w)
  box.onkeydown=e=>{if(e.target===box&&e.key==='Enter')box.click()}
  const fallback=()=>pic.replaceChildren(icon(0),el('small','暂无成图'))
  if(w.cover&&!w.trash)pic.append(Object.assign(el('img'),{loading:'lazy',alt:name,src:url({p:'sessions/'+w.source+'/'+w.cover,t:w.coverTime},'thumb'),onerror:fallback}))
  else fallback()
  if(w.previewOnly)pic.append(el('span','过程快照','badge'))
  const label=el('div','','label')
  label.append(icon(0),el('b',name))
  box.append(pic,label,el('small',size(w.size||0),'bytes'))
  decorate(box,pic,{w,name,n:w.size||0,t:w.time||0})
  $('grid').append(box)
 }
 if(!shown.length)$('info').textContent=page==='实时画室'?'暂无开启的绘画会话。':'这里暂无作品，请检查筛选条件。'
}
function fileFor(n){return files.find(f=>f.name===n)}
function folder(kind){return files.filter(f=>f.kind===kind)}
function renderFiles(result){
 art=result
 files=art.files.map(f=>({...f,p:work+f.name,image:/\.(png|jpe?g|webp|gif|ora)$/i.test(f.name),video:/\.(mov|mp4)$/i.test(f.name)}))
}
async function openWork(w){
 if(!current)returnY=scrollY
 clean();leave()
 current=w;work='sessions/'+w.source+'/'
 const id=epoch
 $('content').append(el('p','正在读取作品…'))
 try{
  const result=await api('/work/'+w.id)
  if(id!==epoch)return
  renderFiles(result)
  if(page==='实时画室')cat='过程图'
  renderWork();scrollTo(0,0)
 }catch(e){if(epoch===id){back();err(e)}}
}
function go(kind){
 cat=kind
 renderWork();scrollTo(0,0)
}
function breadcrumbs(){
 const name=current.source.split('/')[1]
 $('crumb').append(btn('← '+page,back),el('small','/'),btn(name,()=>go('')))
 if(['分层工程','笔触数据','日志数据'].includes(cat))$('crumb').append(el('small','/'),btn('工程文件',()=>go('工程文件')))
 if(cat)$('crumb').append(el('small','/'),el('b',cat))
}
function download(f,label='下载'){return Object.assign(el('a',label,'blue'),{href:url(f,'download')})}
function preview(f){
 pause()
 const idx=visibleFiles.indexOf(f),body=el('div'),tools=el('div','','tools')
 display(f.name,body,el('footer',size(f.n)+' · '+new Date(f.t*1000).toLocaleString()),tools)
 if(f.image||f.video)body.append(Object.assign(el(f.video?'video':'img'),{controls:true,src:url(f,'view'),alt:f.name}))
 else fetch(url(f,'view')).then(r=>r.text()).then(t=>body.append(el('pre',t+(f.n>65536?'\n… 仅显示前 64 KiB':''))))
 if(idx>0)tools.append(btn('上一项',()=>preview(visibleFiles[idx-1])))
 if(idx>=0&&idx<visibleFiles.length-1)tools.append(btn('下一项',()=>preview(visibleFiles[idx+1])))
 tools.append(download(f))
}
function compare(f){
 const refs=folder('参考图'),body=el('div','','compare')
 const left=el('img'),right=Object.assign(el('img'),{src:url(f,'view'),alt:'成图'})
 body.append(left,right)
 const selector=combo(refs.map(r=>[r.name,r.name]),refs[0]?.name)
 selector.onchange=()=>left.src=url(fileFor(selector.value),'view')
 if(refs.length)selector.onchange()
 else selector.hidden=true
 const pick=Object.assign(el('input'),{type:'file',accept:'image/png,image/jpeg,image/webp'})
 pick.onchange=()=>{
  if(!pick.files.length)return
  const reader=new FileReader()
  reader.onload=()=>left.src=reader.result
  reader.readAsDataURL(pick.files[0])
 }
 left.alt='请从本机选择参考图'
 display('参考图与画面',selector,field('本机选图',pick),body)
}
function covers(){
 const sel=combo([['','自动选择'],...art.finals.map(n=>[n,n])],art.manual)
 const image=el('img')
 sel.onchange=()=>image.src=url(fileFor(sel.value||art.finals[0]),'view')
 sel.onchange()
 const key=current.id
 display('作品封面',image,sel,btn('保存封面',async()=>{
  try{await api('/work/'+key+'/cover',{name:sel.value});modal.close();await refresh()}catch(e){modalError(e)}
 },'blue'))
}
function folders(entries){
 const grid=el('div','','folders')
 for(const [name,desc] of entries){
  const b=btn('',()=>go(name))
  b.append(icon(0),el('b',name),el('small',desc))
  grid.append(b)
 }
 $('content').append(grid)
}
function overview(){
 const f=fileFor(art.cover)
 const hero=el('div','','hero'),meta=el('div','','meta')
 visibleFiles=art.finals.map(fileFor)
 if(f){
  const img=Object.assign(el('img'),{src:url(f,'view'),alt:f.name,onclick:()=>preview(f)})
  hero.append(img)
 }else hero.append(el('span','暂无成图'))
 const name=current.source.split('/')[1]
 meta.append(el('small',art.previewOnly?'未完成 · 最新快照':art.finals.length?'最终成图':'作品资料'),el('h1',name),el('b',modelName(current.model)))
 const line=[art.dimensions.join(' × '),art.count?art.count.toLocaleString()+' 条笔触记录':'',size(current.size)].filter(Boolean)
 meta.append(el('p',line.join(' · ')),el('small','来源 '+current.source.split('/')[0]+'　'+new Date(current.time*1000).toLocaleDateString('zh-CN')))
 if(f){
  const tools=el('div','','tools')
  tools.append(btn('查看原图',()=>preview(f)),download(f,art.previewOnly?'下载快照':'下载成品'),btn('参考图对照',()=>compare(f)))
  if(art.finals.length)tools.append(btn('设置封面',covers))
  meta.append(tools)
 }
 const top=el('div','','overview')
 top.append(hero,meta);$('content').append(top)
 const entries=[['参考图',folder('参考图').length+' 张'],['过程图',art.steps.length+' 张'],['绘画日志',art.logs.length+' 条'],['逐笔回放',art.reason?'不可用':'点击校验'],['延时摄影',folder('延时摄影').length+' 个视频'],['图层',folder('图层').length+' 层'],['工程文件','笔触与分层工程'],['分析报告',folder('分析报告').length+' 项'],['其他文件',folder('其他文件').length+' 项']]
 if(art.finals.length>1)entries.unshift(['成品',art.finals.length+' 张'])
 folders(entries)
}
function logs(){
 const list=el('div','','journal')
 if(!art.logs.length)list.append(el('p','没有绘画记录。'))
 let previous=''
 for(const e of art.logs){
  if(previous!==e.source){
   list.append(el('h4',e.source.endsWith('qa_history.jsonl')?'检查与审稿 · '+e.source:'绘制操作 · '+e.source))
   previous=e.source
  }
  const row=el('div')
  row.append(el('small',e.wall?new Date(e.wall*1000).toLocaleString('zh-CN'):e.time!=null?'+'+Number(e.time).toFixed(1)+' 秒':'—'),el('b',e.action),el('span',e.text))
  list.append(row)
 }
 $('content').append(list)
}
function videoView(){
 const items=folder('延时摄影').sort((a,b)=>Number(b.name.endsWith('/timelapse.mp4'))-Number(a.name.endsWith('/timelapse.mp4'))||b.t-a.t)
 if(!items.length){$('info').textContent='没有延时摄影。';return}
 const video=Object.assign(el('video'),{controls:true,playsInline:true,preload:'metadata'})
 const list=el('div','','video-list')
 function select(f){
  video.src=url(f,'view')
  list.replaceChildren(...items.map(x=>{
   const label=x===items[0]&&/(^|\/)timelapse\.mp4$/i.test(x.name)?'最终版':'历史版本'
   return btn(label+' · '+x.name,()=>select(x),x===f?'on':'')
  }),download(f))
 }
 select(items[0]);$('content').append(video,list)
}
function renderWork(){
 clean();shell();breadcrumbs()
 const body=$('content')
 if(!cat){overview();return}
 body.append(el('h2',cat))
 if(cat==='绘画日志')return logs()
 if(cat==='逐笔回放')return replayView()
 if(cat==='延时摄影')return videoView()
 if(cat==='工程文件')return folders(['分层工程','笔触数据','日志数据'].map(n=>[n,folder(n).length+' 项']))
 visibleFiles=cat==='过程图'?art.steps.map(fileFor):folder(cat).sort((a,b)=>a.name.localeCompare(b.name,'zh',{numeric:true}))
 if(cat==='过程图'){
  if(page==='实时画室')body.append(el('small','最近快照 '+(visibleFiles.length?new Date(visibleFiles.at(-1).t*1000).toLocaleString('zh-CN'):'尚未保存')))
  setupPanel(visibleFiles)
 }
 $('grid').className='grid files'
 for(const [i,f] of visibleFiles.entries()){
  const b=btn('',()=>cat==='过程图'?(pause(),choose(i)):preview(f),'item')
  b.title=f.p
  const pic=el('div','','preview')
  if(f.image)pic.append(Object.assign(el('img'),{src:url(f,'thumb'),alt:f.name,loading:'lazy'}))
  else pic.textContent=f.name.split('.').pop().toUpperCase()
  b.append(pic,el('b',(cat==='过程图'?String(i+1).padStart(2,'0')+' · ':'')+f.name.split('/').pop()),el('small',size(f.n)))
  if(f.layer)b.append(el('small',(f.layer.visible?'显示':'隐藏')+' · '+Math.round(Number(f.layer.opacity)*100)+'% · '+f.layer.blend))
  if(cat==='过程图'&&selected===f.p)b.classList.add('current')
  $('grid').append(b)
 }
 if(!visibleFiles.length)$('info').textContent='这个文件夹暂时为空。'
}
function replayView(){
 const body=$('content'),msg=el('p',art.reason||'校验将在独立画布上重放记录，成图像素完全一致后才能播放。大型作品需要等待。')
 body.append(msg)
 if(art.reason)return
 const id=epoch
 const verify=btn('校验并打开',async()=>{
  verify.disabled=true;msg.textContent='正在重放并核对成图…'
  try{
   const data=await api('/work/'+current.id+'/verify',{})
   if(epoch!==id){api('/player/'+data.token+'/close',{}).catch(()=>{});return}
   const p=player={...data,pos:0,running:false}
   verify.remove()
   const frame=el('img','','playback'),tools=el('div','','tools')
   const slide=Object.assign(el('input'),{type:'range',min:0,max:p.total,value:0})
   const speed=combo([['0.5','0.5×'],['1','1×'],['2','2×'],['4','4×']],'1')
   function stop(){clearTimeout(p.timer);p.running=false;play.textContent='播放'}
   async function seek(n){
    clearTimeout(p.timer)
    p.target=Math.min(p.total,Math.max(0,n))
    if(p.busy||p.stopped)return
    p.busy=true
    const index=p.target
    msg.textContent='正在定位第 '+index+' 笔…'
    try{
     const r=await fetch('/library/player/'+p.token+'/'+index)
     if(!r.ok)throw Error((await r.json()).detail)
     const blob=await r.blob()
     if(p.stopped)return
     if(p.blob)URL.revokeObjectURL(p.blob)
     frame.src=p.blob=URL.createObjectURL(blob)
     slide.value=p.pos=index
     msg.textContent='成图校验通过 · 第 '+index+' / '+p.total+' 笔'
     if(index===p.total)stop()
     p.busy=false
     if(p.target!==index)return seek(p.target)
     if(p.running)p.timer=setTimeout(()=>seek(p.pos+1),350/Number(speed.value))
    }catch(e){stop();msg.textContent=e.message;tools.replaceChildren(btn('重新校验',()=>go(cat)))}
   }
   const play=btn('播放',()=>{if(p.running)return stop();p.running=true;play.textContent='暂停';seek(p.pos===p.total?0:p.pos+1)},'blue')
   slide.onchange=()=>{stop();seek(+slide.value)}
   tools.append(btn('上一笔',()=>{stop();seek(p.pos-1)}),play,btn('下一笔',()=>{stop();seek(p.pos+1)}),speed,slide)
   body.append(frame,tools);seek(0)
  }catch(e){msg.textContent=e.message;verify.disabled=false;verify.textContent='重新校验'}
 },'blue')
 body.append(verify)
}
async function refresh(){
 const id=epoch
 try{
  await loadLibrary()
  if(id!==epoch)return
  $('phone').hidden=!library.local
  if(current){
   const w=library.works.find(w=>w.id===current.id)
   if(w&&!w.trash&&w.state==='active'){
    const result=await api('/work/'+w.id)
    if(epoch!==id)return
    current=w;renderFiles(result);renderWork()
   }else back()
  }else draw()
  if(page==='Agent 管理')await agents()
 }catch(e){err(e)}
}
$('refresh').onclick=refresh
$('phone').onclick=()=>display('手机连接',Object.assign(el('img'),{src:'/pair'}),el('p','在同一可信 Wi-Fi 中扫码。配对后可访问文件、消息与草稿，管理分类、归档和回收站。请勿分享二维码。'))
$('pairSettings').onclick=$('phone').onclick
$('query').oninput=$('sort').onchange=draw
for(const id of ['tiles','rows'])$(id).onclick=()=>{
 listView=id==='rows'
 $('tiles').classList.toggle('on',!listView)
 $('rows').classList.toggle('on',listView)
 draw()
}
let syncing=false
setInterval(async()=>{
 if(document.hidden||modal.open||syncing||!current||cat!=='过程图')return
 const id=epoch
 syncing=true
 try{
  const data=await api('/work/'+current.id)
  if(epoch!==id)return
  if(JSON.stringify(data.files)!==JSON.stringify(art.files)){
   const running=!!playing
   renderFiles(data);renderWork()
   if(running&&frames.length>1)$('play').click()
  }
 }catch(e){err(e)}
 finally{syncing=false}
},3000)
setInterval(()=>{if(!document.hidden&&!modal.open&&!current&&page==='Agent 管理')agents().catch(err)},10000)
setInterval(()=>{if(!document.hidden&&!modal.open&&!current&&page!=='Agent 管理'&&page!=='设置'&&page!=='研发中心'&&!selectedWorks.size)refresh()},30000)
refresh()
