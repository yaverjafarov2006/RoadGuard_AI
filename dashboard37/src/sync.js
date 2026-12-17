// Independent of the existing local GPS-to-JSON control.
if(!Element.prototype.replaceChildren){
 Object.defineProperty(Element.prototype,'replaceChildren',{configurable:true,writable:true,value:function(...items){this.textContent='';this.append(...items)}})
}
let surveyId='', fix=null, watchId=null, locRun=0, sentCount=0, recentSend='';
function randomId(){
 return Array.from(crypto.getRandomValues(new Uint8Array(8)),v=>v.toString(16).padStart(2,'0')).join('')
}
function shareNote(text,bad=false){
 $('shareState').textContent=text;$('shareState').classList.toggle('error',bad)
}
function endLocation(){
 locRun++;
 if(watchId!==null)navigator.geolocation.clearWatch(watchId);
 watchId=null;fix=null;
 $('locState').textContent=$('locShare').checked?'GPS yalnız canlı baxış zamanı işləyir.':'Məkan paylaşılmır.'
}
function beginLocation(){
 endLocation();
 if(!$('locShare').checked||!$('publish').checked)return;
 if(!navigator.geolocation){$('locState').textContent='GPS əlçatan deyil.';$('locShare').checked=false;return}
 const id=locRun;
 $('locState').textContent='GPS icazəsi gözlənilir…';
 try{
 watchId=navigator.geolocation.watchPosition(p=>{
  if(id!==locRun||!$('locShare').checked)return;
  fix=p;$('locState').textContent='Canlı GPS · ±'+Math.round(p.coords.accuracy)+' m · yalnız yeni qeydlər'
 },e=>{
  if(id!==locRun)return;fix=null;
  if(e.code===1){$('locShare').checked=false;endLocation()}
  $('locState').textContent='Məkan alınmadı. Aşkarlama davam edir.'
 },{enableHighAccuracy:true,timeout:12000,maximumAge:4000})
 }catch(e){fix=null;$('locShare').checked=false;$('locState').textContent='GPS əlçatan deyil.'}
}
function newSurvey(){surveyId=randomId();recentSend='';beginLocation()}
$('locShare').onchange=()=>{
 if(!$('locShare').checked){endLocation();return}
 if(live)beginLocation();else $('locState').textContent='Canlı baxışda GPS icazəsi soruşulacaq.'
};
$('publish').onchange=()=>{
 const on=$('publish').checked;
 $('locShare').disabled=!on;
 if(!on){$('locShare').checked=false;endLocation()}
 else surveyId=randomId();
 shareNote(on?'Yeni aşkarlamalar noutbukda saxlanacaq.':'Avtomatik göndərmə söndürülüb.')
};
function shareHeaders(kind){
 if(!kind||!$('publish').checked)return null;
 if(!surveyId)surveyId=randomId();
 const out={'X-RG-Source':kind,'X-RG-Stream':surveyId,'X-RG-Conf':custom?$('threshold').value:'default'};
 if(kind==='live'&&fix&&$('locShare').checked){
  const age=Date.now()-fix.timestamp;
  if(age>=0&&age<=15000)out['X-RG-GPS']=[fix.coords.latitude,fix.coords.longitude,fix.coords.accuracy,Math.round(age)].join(',');
  else $('locState').textContent='Yeni GPS ölçməsi gözlənilir. Köhnə məkan göndərilmir.'
 }
 return out
}
function shareResult(r){
 if(r.state==='saved'){
  $('savedTotal').textContent=String(++sentCount);
  recentSend='#'+r.id+(r.source==='sample'?' · Sınaq':'')+' · Paneldə saxlanıldı'+(r.gps?' · GPS':'');
  shareNote(recentSend)
 }else if(r.state==='full')shareNote('Panel yaddaşı dolub. Yeni kadr saxlanmadı.',true);
 else if(r.state==='error')shareNote('Panelə yazılmadı. Noutbuku yoxlayın.',true);
 else if(r.state==='repeat'&&recentSend)shareNote(recentSend+' · Təkrar kadr');
 else if(r.state==='empty'&&!live)shareNote('Həddi keçən zədə yoxdur. Qeyd yaradılmadı.')
}
