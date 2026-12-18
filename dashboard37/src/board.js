'use strict';
if(!Element.prototype.replaceChildren){
 Object.defineProperty(Element.prototype,'replaceChildren',{configurable:true,writable:true,value:function(...items){this.textContent='';this.append(...items)}})
}
const $=x=>document.getElementById(x);
const states={pending:'Baxışda',checked:'Yoxlanıb',rejected:'Yanlış'};
const names={D00:'Uzununa çat',D10:'Eninə çat',D20:'Torvari çat',D40:'Çuxur'};
const origins={live:'Canlı kamera',photo:'Yüklənmiş foto',sample:'Sınaq · Validasiya'};
const tokenKey='roadguard.operator.37';
let auth='',revision='',rows=[],current=null,meta=null,photo=null,epoch=0,activeBox=0,draw=true;
let historyMode=false,follow=true,filter='all',page=0,sequence=0,lastId=0,first=true;
let timer=0,notifier=0,thumbs=new Map(),reportData=[],reportLabel='';
const size=12;
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n}
function fmt(ms,short=false){
 const d=new Date(ms),p=x=>String(x).padStart(2,'0');
 return p(d.getDate())+'.'+p(d.getMonth()+1)+(short?'':'.'+d.getFullYear())+' · '+p(d.getHours())+':'+p(d.getMinutes())+':'+p(d.getSeconds())
}
function dateKey(ms){const d=new Date(ms);return [d.getFullYear(),String(d.getMonth()+1).padStart(2,'0'),String(d.getDate()).padStart(2,'0')].join('-')}
function percentage(n){return (100*n).toFixed(1).replace('.',',')+'%'}
function toast(msg){clearTimeout(notifier);$('toast').textContent=msg;$('toast').hidden=false;notifier=setTimeout(()=>{$('toast').hidden=true},3200)}
function alertLine(msg){$('error').textContent=msg;$('error').hidden=!msg}
function privateLogin(){
 zoom(false);auth='';revision='';first=true;sequence++;clearTimeout(timer);epoch++;
 try{sessionStorage.removeItem(tokenKey)}catch(e){}
 $('app').hidden=true;$('barActions').hidden=true;$('modal').hidden=true;$('gate').hidden=false;
 $('loginError').textContent='Panel kodunu yoxlayın. Server yenidən açılıbsa, yeni kodu daxil edin.';
 $('items').replaceChildren();$('geo').replaceChildren();$('frame').width=0;rows=[];photo=null;current=null;meta=null;lastId=0;
 for(const url of thumbs.values())URL.revokeObjectURL(url);thumbs.clear()
}
async function api(path='',method='GET',image=false){
 const ctl=new AbortController(),t=setTimeout(()=>ctl.abort(),8000),key=auth;
 try{
  const r=await fetch('/api/panel'+path,{cache:'no-store',headers:{'X-Panel':key},method,signal:ctl.signal});
  if(r.status===401&&key===auth){privateLogin();throw Error('Panel kodu etibarsızdır.')}
  if(!r.ok)throw Error('Sorğu alınmadı ('+r.status+').');
  return await (image?r.blob():r.json())
 }finally{clearTimeout(t)}
}
function pulse(state,text){$('signal').className='signal '+state;$('signal').textContent=text}
async function poll(refresh=false){
 clearTimeout(timer);const seq=++sequence;
 if(!auth)return;
 try{
  const data=await api(refresh?'':'?after='+encodeURIComponent(revision));
  if(seq!==sequence)return;
  $('gate').hidden=true;$('app').hidden=false;$('barActions').hidden=false;
  $('loginError').textContent='';alertLine('');
  try{sessionStorage.setItem(tokenKey,auth)}catch(e){}
  pulse(data.signal?'live':'ok',data.signal?'Kadrlar gəlir':'Panel aktiv');
  $('disk').textContent=(data.used/1048576).toFixed(1)+' / '+data.cap/1048576+' MB · '+data.limit+' qeyd limiti';
  if(data.used>=data.cap*.93||(data.rows||rows).length>=data.limit)alertLine('Yaddaş limiti yaxınlaşır. Hesabatı və lazım olan şəkilləri saxlayın.');
  if(data.rows){
   const previous=lastId;
   revision=data.rev;rows=data.rows;lastId=rows.length?rows[0].id:0;
   if(!first&&lastId>previous&&(!follow||historyMode||!accept(rows[0])))toast('Yeni qeyd · #'+lastId);
   if(lastId>previous&&follow)page=0;
   first=false;render()
  }
 }catch(e){
  if(seq!==sequence)return;
  pulse('off','Əlaqə kəsildi');
  if($('app').hidden)$('loginError').textContent='Serverə qoşulmaq alınmadı. Yenidən yoxlanılır…';
  else alertLine('Serverlə əlaqə kəsildi. Son qeydlər göstərilir. Yenidən qoşulur…')
 }finally{
  if(seq===sequence&&auth)timer=setTimeout(()=>poll(),document.hidden?3000:800)
 }
}
function accept(r){
 if(historyMode&&$('day').value&&dateKey(r.stamp)!==$('day').value)return false;
 if($('damage').value&&!r.labels.includes($('damage').value))return false;
 if(filter==='sample')return r.source==='sample';
 return filter==='all'||(r.state===filter&&r.source!=='sample')
}
function badge(r){const key=r.source==='sample'?'sample':r.state;return el('span','pill '+key,key==='sample'?'Sınaq':states[key])}
function showSummary(){
 const field=rows.filter(r=>r.source!=='sample');
 $('total').textContent=field.length;
 for(const s of Object.keys(states))$(s).textContent=field.filter(r=>r.state===s).length;
 const samples=rows.length-field.length;
 $('foot').textContent='Hər qeyd bir kadrdır. Eyni zədə təkrarlana bilər.'+(samples?' Sınaq kadrları ('+samples+') saylara daxil deyil.':'')
}
async function thumb(id,img){
 try{
  if(thumbs.has(id)){img.src=thumbs.get(id);return}
  const raw=await api('/'+id+'/frame?small=true','GET',true);
  if(!img.isConnected)return;
  if(!thumbs.has(id))thumbs.set(id,URL.createObjectURL(raw));
  img.src=thumbs.get(id)
 }catch(e){img.alt=''}
}
function render(){
 showSummary();
 $('pageTitle').textContent=historyMode?'Tarixçə':'Müşahidələr';
 $('eyebrow').textContent=historyMode?'TEAM 22   /   BÜTÜN TARİXLƏR':'TEAM 22   /   YOL ÖRTÜYÜ';
 $('history').querySelector('span').textContent=historyMode?'Müşahidələr':'Tarixçə';
 $('history').classList.toggle('on',historyMode);
 $('dateTools').hidden=!historyMode;
 $('resume').setAttribute('aria-pressed',String(follow));
 $('resume').querySelector('span').textContent=follow?'Son qeyd':'Canlıya qayıt';
 for(const b of $('filters').children)b.setAttribute('aria-pressed',String(b.dataset.filter===filter));
 const result=rows.filter(accept);
 page=Math.min(page,Math.max(0,Math.ceil(result.length/size)-1));
 const visible=result.slice(page*size,(page+1)*size);
 if(!follow&&current&&result.some(r=>r.id===current)){
  page=Math.floor(result.findIndex(r=>r.id===current)/size);
  visible.splice(0,visible.length,...result.slice(page*size,(page+1)*size))
 }
 const next=follow||!visible.some(r=>r.id===current)?(visible[0]?visible[0].id:null):current;
 const list=$('items'),oldScroll=list.scrollTop;
 list.replaceChildren();
 for(const [id,url] of thumbs)if(!visible.some(x=>x.id===id)){URL.revokeObjectURL(url);thumbs.delete(id)}
 for(const row of visible){
  const button=el('button','item'),img=el('img'),text=el('span');
  button.setAttribute('aria-pressed',String(next===row.id));img.alt='';
  text.append(el('b','',names[row.labels[0]]+(row.n>1?' +'+(row.n-1):'')),el('small','',fmt(row.stamp,true)));
  button.append(img,text,badge(row));
  button.onclick=()=>{follow=false;current=row.id;render();if(window.innerWidth<=760)$('details').scrollIntoView({block:'start'})};
  list.append(button);thumb(row.id,img)
 }
 list.scrollTop=follow?0:oldScroll;
 if(!visible.length)list.append(el('div','none',rows.length?'Bu seçimə uyğun qeyd yoxdur.':'Hələ qeyd yoxdur.'));
 $('prev').disabled=page===0;$('next').disabled=(page+1)*size>=result.length;
 $('which').textContent=result.length>size?(page*size+1)+'–'+(page*size+visible.length)+' / '+result.length:result.length+' qeyd';
 const entry=rows.find(x=>x.id===next);
 if(entry){
  $('state').replaceChildren(badge(entry));
  for(const b of document.querySelectorAll('[data-action]'))b.hidden=entry.source==='sample'||b.dataset.action===entry.state;
  $('verifyHint').textContent=entry.source==='sample'?'Bu, məlum validasiya kadrıdır. Hesabatdan ayrıdır.':'Şəkildəki zədəni vizual yoxlayın.';
  $('details').hidden=false;$('blank').hidden=true
 }else{
  $('details').hidden=true;$('blank').hidden=false;
  $('emptyTitle').textContent=rows.length?'Uyğun müşahidə yoxdur':'İlk müşahidə gözlənilir';
  $('emptyHelp').textContent=rows.length?'Digər filtr və ya tarix seçin.':'Telefonda “Panelə avtomatik göndər” seçimini açıq saxlayın. Zədə aşkarlanan kimi şəkil və nəticə burada görünəcək.'
 }
 current=next;
 if(!entry){zoom(false);epoch++;photo=null;meta=null;$('geo').replaceChildren();return}
 if(!meta||meta.id!==current)openRecord(entry)
}
function zoom(enabled){
 $('imageView').classList.toggle('big',enabled);
 document.body.classList.toggle('inspecting',enabled);
 const msg=enabled?'Kiçilt':'Kadrı böyüt';
 $('zoom').setAttribute('aria-label',msg);$('zoom').title=msg;
 $('zoom').querySelector('path').setAttribute('d',enabled?'M3 9h6V3M21 9h-6V3M21 15h-6v6M3 15h6v6':'M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6')
}
function pin(){
 if(!follow)return;
 follow=false;$('resume').setAttribute('aria-pressed','false');
 $('resume').querySelector('span').textContent='Canlıya qayıt'
}
$('zoom').onclick=()=>{pin();zoom(!$('imageView').classList.contains('big'))};
$('frame').onclick=()=>{if(meta)$('zoom').click()};
function controls(ready){
 for(const b of document.querySelectorAll('#details button[data-action],#savePng,#remove,#boxes,#zoom'))b.disabled=!ready
}
async function openRecord(r){
 zoom(false);const n=++epoch;meta=null;photo=null;draw=true;activeBox=0;controls(false);
 $('source').textContent=origins[r.source];$('recordId').textContent='#'+String(r.id).padStart(4,'0');
 $('focusTitle').textContent=names[r.labels[0]];$('timestamp').textContent=fmt(r.stamp);
 $('found').replaceChildren();$('frame').width=0;$('geo').replaceChildren();$('model').textContent='Yüklənir…';$('ms').textContent='';
 try{
  const [detail,raw]=await Promise.all([api('/'+r.id+'/detail'),api('/'+r.id+'/frame','GET',true)]);
  const img=new Image(),url=URL.createObjectURL(raw);
  try{img.src=url;await img.decode()}finally{URL.revokeObjectURL(url)}
  if(n!==epoch||r.id!==current)return;
  photo=img;meta={...detail,id:r.id};
  $('model').textContent=meta.title;$('ms').textContent=meta.ms+' ms';
  locationPanel(meta.gps,r.source);
  meta.boxes.forEach((b,i)=>{
   const line=el('button','find');
   line.append(el('span','',b.code),document.createTextNode(names[b.code]),el('strong','',percentage(b.confidence)));
   line.onclick=()=>{pin();activeBox=i;draw=true;paint()};$('found').append(line)
  });
  paint();controls(true)
 }catch(e){if(n===epoch){$('model').textContent='Kadrı açmaq alınmadı. Qeydi yenidən seçin.';toast('Kadr yüklənmədi.')}}
}
function paint(){
 if(!meta||!photo)return;
 const c=$('frame'),g=c.getContext('2d'),W=c.width=photo.naturalWidth,H=c.height=photo.naturalHeight;
 g.drawImage(photo,0,0);
 $('boxes').textContent=draw?'Çərçivələri gizlət':'Çərçivələri göstər';
 $('focusTitle').textContent=names[meta.boxes[activeBox].code];
 Array.from($('found').children).forEach((el,i)=>el.setAttribute('aria-pressed',String(i===activeBox)));
 if(!draw)return;
 const fs=Math.min(Math.max(15,Math.round(Math.max(W,H)*.027)),Math.max(9,W/17));
 g.font='bold '+fs+'px "Segoe UI",Arial,sans-serif';
 const order=meta.boxes.map((b,i)=>i).filter(i=>i!==activeBox);order.push(activeBox);
 for(const i of order){
  const b=meta.boxes[i], [l,t,r,d]=b.box, color=i===activeBox?'#d7eb56':'#69e4d3';
  g.strokeStyle=color;g.lineWidth=Math.max(2,fs*(i===activeBox ? .19 : .1));
  g.strokeRect(l*W,t*H,(r-l)*W,(d-t)*H);
  if(i!==activeBox&&meta.boxes.length>5)continue;
  const txt=names[b.code]+'  '+percentage(b.confidence),w=Math.min(W,g.measureText(txt).width+fs*.8),h=fs*1.46;
  const x=Math.max(0,Math.min(l*W,W-w)),y=t*H>=h?t*H-h:Math.min(t*H,H-h);
  g.fillStyle=color;g.fillRect(x,y,w,h);g.fillStyle='#0f1817';g.fillText(txt,x+fs*.4,y+fs*1.08,w-fs*.8)
 }
}
function locationPanel(g,source){
 const host=$('geo'),box=el('div','location');
 host.replaceChildren(box);
 box.append(document.querySelector('.right>.line svg').cloneNode(true));
 if(!g){
  box.append(el('b','',source==='live'?'GPS məlumatı yoxdur':'Məkan əlavə edilməyib'),
   el('p','',source==='live'?'Yeni kadrlar üçün telefonda GPS paylaşımına icazə verin.':'GPS yalnız canlı çəkilişdə qeyd olunur.'));
  return
 }
 const coords=g.lat.toFixed(6)+', '+g.lon.toFixed(6);
 box.append(el('b','coords',coords),el('p','', 'Telefonun GPS dəqiqliyi ±'+Math.round(g.accuracy)+' m'));
 const open=el('button','','Xəritəni göstər');
 box.append(open);
 const line=el('p','gpsNote','Xəritə açılarkən bu koordinatlar OpenStreetMap xidmətinə göndəriləcək.');
 host.append(line);
 open.onclick=()=>{
  const frame=el('iframe');frame.title='Telefonun təxmini mövqeyi';frame.referrerPolicy='no-referrer';
  const delta=Math.max(.0015,Math.min(.03,g.accuracy/60000));
  const dx=delta/Math.max(.15,Math.cos(g.lat*Math.PI/180));
  const bounds=[g.lon-dx,g.lat-delta,g.lon+dx,g.lat+delta].join(',');
  frame.src='https://www.openstreetmap.org/export/embed.html?bbox='+encodeURIComponent(bounds)+'&layer=mapnik&marker='+encodeURIComponent(g.lat+','+g.lon);
  box.classList.add('mapped');box.replaceChildren(frame);
  const link=el('a','','Böyük xəritə');link.target='_blank';link.rel='noopener noreferrer';
  link.href='https://www.openstreetmap.org/?mlat='+g.lat+'&mlon='+g.lon+'#map=17/'+g.lat+'/'+g.lon;
  line.replaceChildren(document.createTextNode(coords+' · ±'+Math.round(g.accuracy)+' m · '),link,el('br'),document.createTextNode('© OpenStreetMap iştirakçıları'))
 }
}
async function edit(action){
 const id=current;if(!id||!meta||meta.id!==id)return;
 if(action==='delete'&&!confirm('№'+id+' qeydi, şəkli və varsa GPS məlumatı noutbukdan silinsin? Bu əməliyyatı geri qaytarmaq olmur.'))return;
 follow=false;controls(false);
 try{
  await api('/'+id+'/'+action,'POST');toast(action==='delete'?'Qeyd silindi.':'№'+id+' · '+states[action]);
  await poll(true)
 }catch(e){toast('Dəyişiklik saxlanmadı.')}finally{if(meta&&meta.id===current)controls(true)}
}
function download(blob,name){
 const a=el('a');a.href=URL.createObjectURL(blob);a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000)
}
$('savePng').onclick=()=>{
 if(!meta)return;const id=meta.id;
 $('frame').toBlob(b=>{if(b)download(b,'RoadGuard_'+id+'.png')},'image/png')
};
$('boxes').onclick=()=>{pin();draw=!draw;paint()};
$('remove').onclick=()=>edit('delete');
for(const b of document.querySelectorAll('.review button'))b.addEventListener('pointerdown',pin);
for(const b of document.querySelectorAll('[data-action]'))b.onclick=()=>edit(b.dataset.action);
function resetList(){
 page=0;current=null;follow=!historyMode;$('items').scrollTop=0;render()
}
for(const b of $('filters').children)b.onclick=()=>{filter=b.dataset.filter;resetList()};
$('history').onclick=()=>{historyMode=!historyMode;filter='all';$('damage').value='';$('day').value='';resetList()};
$('damage').onchange=resetList;$('day').onchange=resetList;
$('clearDay').onclick=()=>{$('day').value='';resetList()};
$('resume').onclick=()=>{historyMode=false;filter='all';$('damage').value='';$('day').value='';resetList()};
for(const [id,delta] of [['prev',-1],['next',1]])$(id).onclick=()=>{
 page+=delta;follow=false;current=null;$('items').scrollTop=0;render()
};
function report(){
 const group=rows.filter(r=>accept(r)&&r.source!=='sample');
 reportData=group.map(r=>r.id);
 const holder=$('reportRows');holder.replaceChildren();$('exportGPS').checked=false;$('reportError').textContent='';
 reportLabel=(historyMode&&$('day').value?$('day').value:'Bütün tarixlər')+' · '+$('damage').selectedOptions[0].textContent+' · '+$('filters').querySelector('[aria-pressed=true]').textContent;
 $('reportInfo').textContent=reportLabel;
 const lines=[['Müşahidə sayı',group.length],...Object.keys(states).map(k=>[states[k],group.filter(r=>r.state===k).length]),
  ...Object.keys(names).map(k=>[k+' · '+names[k],group.filter(r=>r.labels.includes(k)).length])];
 for(const [k,v] of lines){const line=el('div','line');line.append(el('span','',k),el('b','',v));holder.append(line)}
 $('csv').disabled=$('json').disabled=!group.length;
 $('modal').hidden=false;$('close').focus()
}
async function exportRecords(kind){
 try{
  const ids=new Set(reportData),gps=$('exportGPS').checked;
  const data=(await api('/report'+(gps?'?gps=true':''))).filter(x=>ids.has(x.id)&&x.source!=='sample');
  if(data.length!==ids.size)throw Error("changed");
  if(!gps)for(const rec of data)delete rec.gps;
  const base='RoadGuard_'+dateKey(Date.now());
  if(kind==='json'){
   download(new Blob([JSON.stringify({filter:reportLabel,exported:new Date().toISOString(),observations:data},null,2)],{type:'application/json'}),base+'.json');
   return
  }
  const csv=[['ID','Vaxt (UTC)','Mənbə','Status','Model','Siniflər','Çərçivə sayı','Ən yüksək bal','Model (ms)']];
  if(gps)csv[0].push('Enlik','Uzunluq','Dəqiqlik (m)');
  for(const r of data){
   const a=[r.id,new Date(r.stamp).toISOString(),origins[r.source],states[r.state],r.title,r.boxes.map(b=>b.code).join(' '),r.boxes.length,r.boxes[0].confidence.toFixed(4),r.ms];
   if(gps)a.push(...(r.gps?[r.gps.lat,r.gps.lon,r.gps.accuracy]:['','','']));
   csv.push(a)
  }
  const text=csv.map(row=>row.map(v=>'"'+String(v).replace(/"/g,'""')+'"').join(',')).join('\r\n');
  download(new Blob(['\uFEFF',text],{type:'text/csv;charset=utf-8'}),base+'.csv')
 }catch(e){$('reportError').textContent='Hesabat saxlanmadı. Paneldəki məlumatı yeniləyib təkrar sınayın.'}
}
$('report').onclick=report;
$('close').onclick=()=>{$('modal').hidden=true;$('report').focus()};
$('print').onclick=()=>window.print();
$('csv').onclick=()=>exportRecords('csv');$('json').onclick=()=>exportRecords('json');
window.addEventListener('keydown',e=>{if(e.key==='Escape'){zoom(false);if(!$('modal').hidden)$('close').click()}});
$('login').onsubmit=e=>{e.preventDefault();auth=$('pass').value.toLowerCase().trim();$('pass').value='';poll(true)};
let fragment=location.hash.slice(1);
if(fragment){history.replaceState(null,'',location.pathname);auth=fragment;fragment=''}
else{try{auth=sessionStorage.getItem(tokenKey)||''}catch(e){}}
if(auth)poll(true);
