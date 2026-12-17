"use strict";
const $=id=>document.getElementById(id);
const colors={D00:'#ffd766',D10:'#58e5fc',D20:'#c2a1ff',D40:'#ff956c'};
const video=$('video'),canvas=$('canvas'),ctx=canvas.getContext('2d');
let token='',catalog={},stream=null,live=false,generation=0,last=null,busy=false,custom=false,drawLabels=true;
let frames=[],gps=null,compared=[],sending=null,frameNo=0;
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
function status(msg,error=false){$('status').textContent=msg;$('status').classList.toggle('error',error)}
function key(){return $('model').value}
function limits(k=key()){
 return custom?Object.fromEntries(Object.keys(colors).map(c=>[c,Number($('threshold').value)/100])):catalog[k].limits;
}
function settings(){
 const team=key()!=='quito';
 $('modelValue').textContent=catalog[key()].title;
 $('origin').textContent=team?(key()==='team-s'?'Team 22 · primary checkpoint':'Team 22 · lightweight comparator'):'External model · exploratory validation only';
 $('hint').textContent=custom?'Applied to all four classes':team?'Cracks 0.25 · Potholes 0.20':'All classes 0.25';
 $('value').textContent=custom?(+$('threshold').value/100).toFixed(2):'Default';
}
function buttons(){
 $('start').disabled=live||busy;$('stop').disabled=!live;
 $('upload').disabled=live||busy;$('example').disabled=live||busy;
 $('compare').disabled=live||busy||!last||Object.keys(catalog).length<2;
 $('model').disabled=busy||live;
 for(const x of ['capture','export'])$(x).disabled=!last||busy;
}
function setBusy(value){busy=value;buttons()}
function request(url,options={}){
 return fetch(url,{...options,cache:'no-store',headers:{...options.headers,'X-RoadGuard':token}}).then(async r=>{
  if(!r.ok)throw Error((await r.json().catch(()=>({}))).detail||'Could not reach the host.');
  return r;
 });
}
async function connect(){
 token=$('pin').value.trim().toLowerCase();
 try{
  catalog=await (await request('/api/models')).json();
  if(!Object.keys(catalog).length)throw Error('No verified weights on host.');
  $('model').replaceChildren();
  for(const [k,m] of Object.entries(catalog))$('model').add(new Option(m.title,k));
  $('pin').value='';$('gate').hidden=true;$('main').hidden=false;
  $('connection').textContent='Host connected';$('connection').classList.add('ok');
  settings();buttons();
  if(!window.isSecureContext)status('Camera access requires the private HTTPS address. Photo upload is available.',true);
 }catch(e){$('gateMsg').textContent=e.message}
}
$('form').onsubmit=e=>{e.preventDefault();connect()};
if(location.hash.length>1){$('pin').value=location.hash.slice(1);history.replaceState(null,'',location.pathname);connect()}
function capture(src,w,h,maxSide){
 const c=document.createElement('canvas'),r=Math.min(1,maxSide/Math.max(w,h));
 c.width=Math.max(1,Math.round(w*r));c.height=Math.max(1,Math.round(h*r));
 c.getContext('2d').drawImage(src,0,0,c.width,c.height);return c;
}
function jpeg(c){return new Promise((ok,fail)=>c.toBlob(b=>b?ok(b):fail(Error('JPEG conversion failed.')),'image/jpeg',.9))}
function filter(r,ls){return r.boxes.filter(b=>b.confidence>=ls[b.code])}
function draw(c,boxes,show){
 canvas.width=c.width;canvas.height=c.height;
 canvas.classList.toggle('portrait',c.height>c.width);
 ctx.drawImage(c,0,0);canvas.hidden=false;$('empty').hidden=true;
 if(!show)return;
 const W=c.width,H=c.height,fs=Math.max(13,Math.round(Math.max(W,H)*.023));
 ctx.font='bold '+fs+'px system-ui';ctx.lineWidth=Math.max(2,fs*.145);
 for(const b of boxes){
  const [a,d,e,f]=b.box,x=a*W,y=d*H;
  ctx.strokeStyle=ctx.fillStyle=colors[b.code];ctx.strokeRect(x,y,(e-a)*W,(f-d)*H);
  const label=b.name+' '+Math.round(b.confidence*100)+'%',tw=ctx.measureText(label).width+12;
  const lx=Math.max(0,Math.min(W-tw,x)),ly=Math.max(0,y-fs-9);
  ctx.fillRect(lx,ly,tw,fs+8);ctx.fillStyle='#0a2026';ctx.fillText(label,lx+6,ly+fs+1);
 }
}
function render(){
 if(!last)return;
 const shown=filter(last.result,limits());
 draw(last.source,shown,drawLabels);
 $('count').textContent=shown.length;
 $('latency').textContent=Math.round(last.result.ms);
 $('frameName').textContent=last.name;
 const list=$('detections');list.replaceChildren();
 if(!shown.length){let p=document.createElement('p');p.textContent='No boxes above threshold. Damage may still be present.';list.appendChild(p)}
 for(const b of shown){
  let div=document.createElement('div');div.className='finding';
  let dot=document.createElement('i');dot.style.background=colors[b.code];
  let text=document.createElement('span');text.textContent=b.code+' · '+b.name;
  let score=document.createElement('span');score.className='score';score.textContent=Math.round(100*b.confidence)+'%';
  div.append(dot,text,score);list.appendChild(div);
 }
 buttons()
}
function clearFrame(){
 last=null;compared=[];frames=[];$('results').replaceChildren();
 canvas.hidden=true;$('empty').hidden=false;$('detections').textContent='Waiting for a frame.';
 $('frameName').textContent='No frame';$('mode').textContent='Ready';
 for(const n of ['count','latency','delay','fps'])$(n).textContent='—';
 buttons();
}
async function infer(blob,model){
 const ctl=new AbortController();sending=ctl;
 const timer=setTimeout(()=>ctl.abort(),15000);
 try{
  const res=await request('/api/detect/'+model,{method:'POST',body:blob,headers:{'Content-Type':'image/jpeg'},signal:ctl.signal});
  return await res.json()
 }finally{clearTimeout(timer);if(sending===ctl)sending=null}
}
async function analyse(src,blob,name,start,gen,stamp,isLive){
 const result=await infer(blob,key());
 if(gen!==generation)return;
 if(result.width!==src.width||result.height!==src.height||result.model!==key())throw Error('Frame alignment check failed.');
 if(isLive&&performance.now()-start>3000)throw Error('Delay exceeded 3 seconds. Check the connection and restart.');
 last={result,source:src,blob,name,stamp,live:isLive,delay:null};
 const record=last;
 render();$('mode').textContent=isLive?'Live · processed frames':'Still image';
 await new Promise(resolve=>requestAnimationFrame(()=>resolve()));
 if(gen!==generation||last!==record)return;
 record.delay=Math.round(performance.now()-start);
 $('delay').textContent=record.delay;
 frames.push({time:performance.now(),model_ms:result.ms,display_ms:record.delay});
 if(frames.length>300)frames.shift();
 const windowed=frames.slice(-12);
 $('fps').textContent=isLive&&windowed.length>1?((windowed.length-1)*1000/Math.max(1,windowed.at(-1).time-windowed[0].time)).toFixed(1):'—';
}
function stop(message,error=false){
 generation++;live=false;
 if(stream)stream.getTracks().forEach(track=>track.stop());
 stream=null;video.pause();video.srcObject=null;
 if(sending)sending.abort();
 $('mode').textContent=last?'Stopped · last frame':'Ready';$('fps').textContent='—';
 buttons();status(message||'Camera stopped. The last processed frame remains available.',error)
}
$('stop').onclick=()=>stop();
async function startLive(){
 if(!navigator.mediaDevices?.getUserMedia||!window.isSecureContext){status('Use the private HTTPS URL in Safari or Chrome and allow camera access.',true);return}
 clearFrame();live=true;buttons();const gen=++generation;
 status('Waiting for camera permission…');
 try{
  const media=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:1280},height:{ideal:720}}});
  if(gen!==generation){media.getTracks().forEach(t=>t.stop());return}
  stream=media;video.srcObject=stream;await video.play();
  if(gen!==generation)return;
  const track=media.getVideoTracks()[0];
  track.onended=()=>{if(gen===generation)stop('Camera disconnected. Restart to continue.',true)};
  const front=track.getSettings().facingMode==='user';
  status((front?'Rear camera unavailable. Front camera selected. ':'')+'One frame at a time. Each overlay matches its captured frame.');
  let side=960,slow=0;
  while(live&&gen===generation){
   if(video.readyState<2||!video.videoWidth){await pause(60);continue}
   const t=performance.now(),stamp=new Date().toISOString(),src=capture(video,video.videoWidth,video.videoHeight,side);
   const blob=await jpeg(src);if(gen!==generation)return;
   await analyse(src,blob,'Camera · '+(++frameNo),t,gen,stamp,true);
   if(gen!==generation)return;
   const dt=performance.now()-t;slow=slow?slow*.7+dt*.3:dt;
   side=slow>450?640:slow>225?800:960;
   await pause(Math.max(0,85-dt,Math.min(140,slow*.08)));
  }
 }catch(e){if(gen===generation)stop(e.name==='NotAllowedError'?'Camera permission denied. Allow camera access in browser settings and retry.':e.message||'Live detection interrupted.',true)}
}
$('start').onclick=startLive;
document.addEventListener('visibilitychange',()=>{if(document.hidden&&live)stop('Camera stopped when the page was hidden.')});
window.addEventListener('pagehide',()=>{if(live)stop()});
async function still(file,reference=false){
 if(live||busy)return;
 setBusy(true);clearFrame();const gen=++generation;
 try{
  status('Processing image…');
  if(reference)file=await (await request('/api/reference')).blob();
  if(!file||file.size>26000000)throw Error('Choose a readable photo under 26 MB.');
  const uri=URL.createObjectURL(file),img=new Image();
  try{img.src=uri;await img.decode()}finally{URL.revokeObjectURL(uri)}
  const t=performance.now(),c=capture(img,img.naturalWidth,img.naturalHeight,1600);
  const blob=reference?file:await jpeg(c);
  await analyse(c,blob,reference?'Czech_001278 · validation':file.name,t,gen,new Date().toISOString(),false);
  status(reference?'Reference frame only. It is part of the Czech validation split.':'Still frame processed. Inspect the overlay and save the result if needed.');
 }catch(e){status(e.name==='EncodingError'?'Could not read this image. Try JPEG or PNG.':e.message,true)}
 finally{setBusy(false)}
}
$('example').onclick=()=>still(null,true);
$('upload').onclick=()=>$('file').click();
$('file').onchange=e=>{const f=e.target.files[0];e.target.value='';if(f)still(f)};
$('labels').onclick=()=>{drawLabels=!drawLabels;$('labels').textContent=drawLabels?'Hide boxes':'Show boxes';render()};
$('threshold').oninput=()=>{custom=true;settings();render()};
$('reset').onclick=()=>{custom=false;$('threshold').value=25;settings();render()};
$('model').onchange=async()=>{
 if(live||busy)return;
 const prev=last;clearFrame();custom=false;$('threshold').value=25;settings();
 if(!prev)return;
 setBusy(true);
 try{await analyse(prev.source,prev.blob,prev.name,performance.now(),++generation,prev.stamp,false);status('Same frame processed with '+catalog[key()].title+'.')}
 catch(e){status(e.message,true)}finally{setBusy(false)}
};
$('compare').onclick=async()=>{
 if(!last||live||busy)return;
 setBusy(true);compared=[];$('results').replaceChildren();
 try{
  for(const [k,m] of Object.entries(catalog)){
   const result=k===key()?last.result:await infer(last.blob,k);
   const boxes=filter(result,m.limits);
   compared.push({model:k,sha256:m.sha256,thresholds:m.limits,ms:result.ms,boxes});
   const div=document.createElement('div');div.className='row';
   const title=document.createElement('b');title.textContent=m.title;
   const info=document.createElement('span');info.textContent=boxes.length+' boxes · '+Math.round(result.ms)+' ms';
   div.append(title,info);$('results').appendChild(div);
  }
  status('Comparison complete. Counts alone cannot establish accuracy.');
 }catch(e){status(e.message,true)}finally{setBusy(false)}
};
$('gps').onchange=()=>{
 gps=null;
 if(!$('gps').checked){$('gpsState').textContent='Location removed.';return}
 if(!navigator.geolocation){$('gpsState').textContent='Location unavailable.';$('gps').checked=false;return}
 $('gpsState').textContent='Waiting for permission…';
 navigator.geolocation.getCurrentPosition(p=>{
  if(!$('gps').checked)return;
  gps={latitude:p.coords.latitude,longitude:p.coords.longitude,accuracy_m:p.coords.accuracy,measured_at:new Date(p.timestamp).toISOString()};
  $('gpsState').textContent='Device location attached until unchecked.';
 },()=>{$('gps').checked=false;gps=null;$('gpsState').textContent='Location unavailable. Detection still works.'},{timeout:10000,maximumAge:0})
};
function save(blob,name){
 const href=URL.createObjectURL(blob),a=document.createElement('a');a.href=href;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(href),60000);
}
const baseName=()=>('RoadGuard_'+key()+'_'+last.stamp.replace(/[^0-9]/g,''));
$('capture').onclick=()=>{
 if(!last)return;
 const name=baseName();const saved=document.createElement('canvas');
 saved.width=canvas.width;saved.height=canvas.height;saved.getContext('2d').drawImage(canvas,0,0);
 saved.toBlob(b=>{if(b)save(b,name+'.png')},'image/png')
};
function percentile(items,p){return items.length?[...items].sort((x,y)=>x-y)[Math.ceil(items.length*p)-1]:null}
$('export').onclick=()=>{
 if(!last)return;
 const info={model:key(),title:catalog[key()].title,sha256:catalog[key()].sha256,frame:last.name,captured_at:last.stamp,
  thresholds:limits(),size:[last.source.width,last.source.height],box_format:'normalized xyxy',predictions:filter(last.result,limits()),
  server_inference_ms:last.result.ms,capture_to_render_ms:last.delay,processed_fps:frames.length>1?Number(((frames.length-1)*1000/Math.max(1,frames.at(-1).time-frames[0].time)).toFixed(2)):null,
  samples:frames.length,median_ms:percentile(frames.map(x=>x.display_ms),.5),p95_ms:percentile(frames.map(x=>x.display_ms),.95),
  session_model_ms:frames.map(x=>x.model_ms),session_display_ms:frames.map(x=>x.display_ms),comparison:compared,device:navigator.userAgent};
 if(gps&&$('gps').checked)info.device_location=gps;
 save(new Blob([JSON.stringify(info,null,2)],{type:'application/json'}),baseName()+'.json');
};
