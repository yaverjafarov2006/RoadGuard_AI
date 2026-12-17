"""FastAPI extension for RoadGuard 23. The original model and camera code are verified first."""
import asyncio
import hashlib
import hmac
import json
import math
import re
import secrets
import time

from fastapi import HTTPException, Request, Response
from fastapi.responses import FileResponse
from starlette.requests import ClientDisconnect
from store import Store, sane_box


def thumbnail(data):
    import numpy as np
    import cv2
    image=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    h,w=image.shape[:2]
    r=min(1,192/max(w,h))
    small=cv2.resize(image,(max(1,round(w*r)),max(1,round(h*r))),interpolation=cv2.INTER_AREA)
    ok,buf=cv2.imencode(".jpg",small,[cv2.IMWRITE_JPEG_QUALITY,80])
    if not ok:
        raise OSError("Could not encode preview")
    return buf.tobytes()


def location(value):
    if not value:
        return None
    try:
        lat,lon,accuracy,age=map(float,value.split(","))
        if (-90<=lat<=90 and -180<=lon<=180 and 0<=accuracy<50000 and 0<=age<=15000
            and all(map(math.isfinite,(lat,lon,accuracy,age)))):
            return dict(lat=round(lat,6),lon=round(lon,6),accuracy=round(accuracy,1),age_ms=round(age))
    except (TypeError,ValueError,OverflowError):
        pass
    return None


def phone(original,work):
    # Only edit temporary copies. Reject a different client rather than silently miswire it.
    html=(original/"index.html").read_text("utf-8")
    js=(original/"app.js").read_text("utf-8")
    css=(original/"style.css").read_text("utf-8")
    def once(s,a,b):
        if s.count(a)!=1:
            raise RuntimeError("Unexpected Step 23 UI. The original kit has not been changed.")
        return s.replace(a,b,1)
    html=once(html,"Research build · 23","RoadGuard · 37")
    html=once(html,"<section class=\"card lower\" id=\"bench\">",'''<section class="card share">
<div class="row"><label class="check"><input id="publish" type="checkbox" checked>Panelə avtomatik göndər</label><span id="savedTotal">0</span></div>
<small id="shareState" role="status">Zədə görünən kadrlar noutbuka yazılır.</small>
<label class="check"><input id="locShare" type="checkbox">Canlı baxışda GPS-i panelə göndər</label>
<small id="locState">Məkan paylaşılmır.</small>
</section><section class="card lower" id="bench">''')
    html=once(html,"Location is optional and stays on this device.","This option is for the local JSON file only.")
    html=once(html,"Your camera stays off until you start detection.",
              "Detected frames are saved to the paired laptop when auto-send is enabled. "
              "You can switch it off before capturing. Location sharing is off by default.")
    js=once(js,"async function infer(blob,model){","async function infer(blob,model,kind=''){")
    js=once(js,"const res=await request('/api/detect/'+model,{method:'POST',body:blob,headers:{'Content-Type':'image/jpeg'},signal:ctl.signal});",
            """const opts=shareHeaders(kind);
  const res=await request((opts?'/api/survey/':'/api/detect/')+model,{method:'POST',body:blob,
  headers:{'Content-Type':'image/jpeg',...(opts||{})},signal:ctl.signal});""")
    js=once(js,"gen,stamp,isLive){","gen,stamp,isLive,kind=''){")
    js=once(js,"const result=await infer(blob,key());","const result=await infer(blob,key(),kind);\n if(result.panel)shareResult(result.panel);")
    js=once(js,"t,gen,stamp,true);","t,gen,stamp,true,'live');")
    js=once(js,"t,gen,new Date().toISOString(),false);","t,gen,new Date().toISOString(),false,reference?'sample':'photo');")
    js=once(js,"clearFrame();live=true;buttons();","clearFrame();newSurvey();live=true;buttons();")
    js=once(js,"generation++;live=false;","generation++;live=false;endLocation();")
    # Original detection rendering, comparison, thresholds and camera size policy are unmodified.
    js=once(js,"if(location.hash.length>1)",(work/"sync.js").read_text("utf-8")+"\nif(location.hash.length>1)")
    js=js.replace("frames.at(-1).time","frames[frames.length-1].time").replace("windowed.at(-1).time","windowed[windowed.length-1].time")
    css+="""
.share{margin-top:12px;border-color:#badbd4;padding:14px 17px}
.share .check{margin:5px 0}.share small{display:block;line-height:1.4}
#savedTotal{padding:2px 9px;background:#dbf4e7;color:#145b53;border-radius:8px;font-size:13px;font-weight:700}
#locShare,#publish{accent-color:#11655b}.share>label.check{margin-top:10px}.share small{font-size:12px;margin-left:26px}.share .row{gap:5px}.share .row label{font-weight:650}
#shareState.error{color:#ae3923}
@media(max-width:840px){.grid>div>.share{order:-1;margin:0 0 12px;padding:9px 15px}}
"""
    for name,val in (("index.html",html),("style.css",css),("app.js",js)):
        (work/name).write_text(val,encoding="utf-8")


def install(server,work,path,make_thumb=thumbnail):
    phone(server.APP,work)
    server.APP=work
    storage=Store(path,make_thumb)
    admin=secrets.token_hex(8)
    app=server.web
    reference=server.digest(server.HOME/"reference.jpg")

    def guard(req):
        supplied=req.headers.get("x-panel","").encode()
        if not hmac.compare_digest(admin.encode(),supplied):
            raise HTTPException(401,"Panel kodunu yoxlayın.")
    def get(ident,col):
        item=storage.read(ident,col)
        if item is None:
            raise HTTPException(404,"Müşahidə tapılmadı.")
        return item

    @app.exception_handler(ClientDisconnect)
    async def disconnected(request,exc):
        return Response(status_code=499)

    @app.middleware("http")
    async def policy(request,call_next):
        resp=await call_next(request)
        if request.url.path=="/dashboard":
            resp.headers["Content-Security-Policy"]=(
                "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
                "frame-src https://www.openstreetmap.org; frame-ancestors 'none'; "
                "object-src 'none'; base-uri 'none'; form-action 'none'")
            resp.headers["Permissions-Policy"]="camera=(), geolocation=(), microphone=()"
        return resp

    @app.get("/dashboard")
    def dashboard():
        return FileResponse(work/"board.html",media_type="text/html")

    @app.get("/board.js")
    def script():
        return FileResponse(work/"board.js",media_type="text/javascript")

    @app.get("/board.css")
    def styles():
        return FileResponse(work/"board.css",media_type="text/css")

    @app.post("/api/survey/{key}")
    async def survey(key:str,request:Request):
        server.auth(request)
        if key not in server.models:
            raise HTTPException(404,"Unknown model")
        h=request.headers
        if h.get("content-type")!="image/jpeg":
            raise HTTPException(415,"JPEG required")
        source=h.get("x-rg-source")
        stream=h.get("x-rg-stream","")
        if source not in ("live","photo","sample") or not re.fullmatch("[a-f0-9]{16}",stream):
            raise HTTPException(400,"Invalid source")
        conf=h.get("x-rg-conf","default")
        limits=server.models[key]["limits"]
        if conf!="default":
            if not re.fullmatch(r"[0-9]{1,2}",conf) or not 5<=int(conf)<=95:
                raise HTTPException(400,"Invalid confidence")
            limits={c:int(conf)/100 for c in server.CODES}
        gps=location(h.get("x-rg-gps")) if source=="live" else None
        buf=bytearray()
        async for chunk in request.stream():
            if len(chunk)+len(buf)>server.MAX:
                raise HTTPException(413,"Frame too large")
            buf.extend(chunk)
        if not buf.startswith(b"\xff\xd8\xff"):
            raise HTTPException(400,"Invalid JPEG")
        if source=="sample" or hashlib.sha256(buf).hexdigest()==reference:
            source,gps="sample",None
        stamp=int(time.time()*1000)
        def process():
            result=server.infer(key,buf)
            selected=sorted([b for b in result["boxes"] if sane_box(b) and b["confidence"]>=limits[b["code"]]],
                            key=lambda b:-b["confidence"])
            meta=dict(stamp=stamp,source=source,model=key,title=server.models[key]["title"],
                      sha256=server.models[key]["sha256"],ms=result["ms"],width=result["width"],
                      height=result["height"],boxes=selected,limits=limits,gps=gps)
            try:
                result["panel"]=dict(storage.observe(meta,bytes(buf) if selected else b"",stream),
                                     source=source,gps=bool(gps))
            except Exception as exc:
                print("Observation save failed:",type(exc).__name__,flush=True)
                result["panel"]={"state":"error"}
            return result
        return await asyncio.to_thread(process)

    @app.get("/api/panel")
    def snapshot(request:Request,after:str=""):
        guard(request)
        return storage.snapshot(after)

    @app.get("/api/panel/report")
    def report(request:Request,gps:bool=False):
        guard(request)
        result=[]
        for n,state,meta in storage.report():
            if meta['source']=='sample':
                continue
            if not gps:
                meta.pop('gps',None)
            result.append({"id":n,"state":state,**meta})
        return result

    @app.get("/api/panel/{ident}/detail")
    def detail(ident:int,request:Request):
        guard(request)
        return json.loads(get(ident,"meta"))

    @app.get("/api/panel/{ident}/frame")
    def frame(ident:int,request:Request,small:bool=False):
        guard(request)
        return Response(get(ident,"thumb" if small else "image"),media_type="image/jpeg")

    @app.post("/api/panel/{ident}/{action}")
    def change(ident:int,action:str,request:Request):
        guard(request)
        try:
            found=storage.edit(ident,action)
        except ValueError:
            raise HTTPException(400,"Yanlış əməliyyat.")
        if not found:
            raise HTTPException(404,"Müşahidə tapılmadı.")
        return {"ok":True}
    return admin
