// Run with Node 18+. No camera, network, model, or browser permissions needed.
'use strict';
const vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const elements=new Map();
function $(name){
 if(!elements.has(name))elements.set(name,{classList:{toggle(){}},checked:false});
 return elements.get(name)
}
let success,end=false;
const context=vm.createContext({
 $,crypto:require('node:crypto').webcrypto,Element:class {},
 custom:false,live:false,navigator:{geolocation:{
   watchPosition(cb){success=cb;return 9},
   clearWatch(id){assert.equal(id,9);end=true}
 }}
});
const run=s=>vm.runInContext(s,context);
run(fs.readFileSync(path.join(__dirname,'..','src','sync.js'),'utf8'));
assert.equal(run("shareHeaders('live')"),null);
$('publish').checked=true;
$('publish').onchange();
assert.equal(run("shareHeaders('')"),null);
assert.equal(run("shareHeaders('live')['X-RG-GPS']"),undefined);
context.live=true;
$('locShare').checked=true;
$('locShare').onchange();
const fix={coords:{latitude:0,longitude:0,accuracy:10},timestamp:Date.now()};
success(fix);
let live=run("shareHeaders('live')");
assert.match(live['X-RG-Stream'],/^[a-f0-9]{16}$/);
assert.match(live['X-RG-GPS'],/^0,0,10,/);
assert.equal(live['X-RG-Conf'],'default');
assert.equal(run("shareHeaders('photo')['X-RG-GPS']"),undefined);
assert.equal(run("shareHeaders('sample')['X-RG-GPS']"),undefined);
context.custom=true;$('threshold').value='35';
assert.equal(run("shareHeaders('live')['X-RG-Conf']"),'35');
success({...fix,timestamp:Date.now()-16000});
assert.equal(run("shareHeaders('live')['X-RG-GPS']"),undefined);
$('publish').checked=false;$('publish').onchange();
assert.equal(end,true);
success(fix);
assert.equal(run("shareHeaders('live')"),null);
$('publish').checked=true;$('publish').onchange();
assert.equal(run("shareHeaders('live')['X-RG-GPS']"),undefined);
assert.notEqual(run("shareHeaders('live')['X-RG-Stream']"),live['X-RG-Stream']);
console.log('PASS | publish, model compare isolation, consent, GPS freshness, stream reset, threshold');
