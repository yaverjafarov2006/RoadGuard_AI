"""A private, local SQLite store. Every row is one observed frame, not a unique defect."""
from contextlib import contextmanager
import json
import math
import secrets
import sqlite3
import threading
import time

BYTE_LIMIT = 512 * 1024 * 1024
ROW_LIMIT = 2500
STATES = ("pending", "checked", "rejected")


def sane_box(b):
    x1,y1,x2,y2 = b["box"]
    return (b["code"] in ("D00","D10","D20","D40") and 0 <= b["confidence"] <= 1
            and 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1)


def overlap(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])
    return w*h/max(1e-9,area-w*h)


def distance(a,b):
    lat=math.radians((a["lat"]+b["lat"])/2)
    return 111200*math.hypot(a["lat"]-b["lat"],(a["lon"]-b["lon"])*math.cos(lat))


class Tracks:
    """Suppress overlapping consecutive boxes, separately per live camera and model."""
    def __init__(self):
        self.streams={}

    def duplicate(self,key,boxes,gps,now):
        self.streams={k:v for k,v in self.streams.items() if now-v[0]<4}
        if key not in self.streams:
            return False
        seen,prior,origin,created=self.streams[key]
        if now-seen>2.4:
            return False
        if gps and not origin:
            return False
        if gps and origin and max(gps["accuracy"],origin["accuracy"])<=12:
            if distance(gps,origin)>max(18,gps["accuracy"]+origin["accuracy"]):
                return False
        threshold=.12 if now-created<.9 else .30
        available=prior[:]
        for b in boxes:
            score,i=max(((overlap(b["box"],x["box"]),i) for i,x in enumerate(available)
                         if x["code"]==b["code"]),default=(0,-1))
            if score<threshold:
                return False
            available.pop(i)
        self.streams[key]=now,boxes,origin,created
        return True

    def remember(self,key,boxes,gps,now):
        if len(self.streams)>=64:
            self.streams.pop(next(iter(self.streams)))
        self.streams[key]=now,boxes,gps,now


class Store:
    def __init__(self,path,thumbnail,clock=time.monotonic):
        self.path=path
        self.thumbnail=thumbnail
        self.clock=clock
        self.tracks=Tracks()
        self.lock=threading.RLock()
        self.revision=secrets.token_hex(8)
        self.last_phone=None
        with self.db() as con:
            con.execute('''CREATE TABLE IF NOT EXISTS observations(
                id INTEGER PRIMARY KEY AUTOINCREMENT, state TEXT NOT NULL,
                meta TEXT NOT NULL, image BLOB NOT NULL, thumb BLOB NOT NULL, size INTEGER NOT NULL
            )''')
            self.count,self.used=con.execute("SELECT COUNT(*),COALESCE(SUM(size),0) FROM observations").fetchone()

    @contextmanager
    def db(self):
        con=sqlite3.connect(self.path,timeout=4)
        try:
            with con:
                yield con
        finally:
            con.close()

    def observe(self,meta,frame,stream):
        now=self.clock()
        source=meta["source"]
        live=source=="live"
        key=(stream,meta["model"])
        boxes=meta["boxes"]
        with self.lock:
            self.last_phone=now
            if not boxes:
                return dict(state="empty")
            if live and self.tracks.duplicate(key,boxes,meta["gps"],now):
                return dict(state="repeat")
            if self.count>=ROW_LIMIT or len(frame)+self.used>BYTE_LIMIT:
                return dict(state="full")
            thumb=self.thumbnail(frame)
            size=len(frame)+len(thumb)
            if size+self.used>BYTE_LIMIT:
                return dict(state="full")
            with self.db() as con:
                row=con.execute("""INSERT INTO observations(state,meta,image,thumb,size)
                                   VALUES('pending',?,?,?,?)""",
                                (json.dumps(meta,allow_nan=False,separators=(',',':')),frame,thumb,size))
                ident=row.lastrowid
            self.count+=1
            self.used+=size
            if live:
                self.tracks.remember(key,boxes,meta["gps"],now)
            self.revision=secrets.token_hex(8)
            return dict(state="saved",id=ident)

    def snapshot(self,after):
        with self.lock:
            info=dict(rev=self.revision,signal=self.last_phone is not None and self.clock()-self.last_phone<6,
                      used=self.used,cap=BYTE_LIMIT,limit=ROW_LIMIT)
            if self.revision==after:
                return info
            with self.db() as con:
                rows=con.execute("SELECT id,state,meta FROM observations ORDER BY id DESC").fetchall()
            # Keep polling light. Send box details only when the reviewer opens the frame.
            result=[]
            for ident,state,s in rows:
                m=json.loads(s)
                boxes=m.pop("boxes")
                result.append(dict(id=ident,state=state,source=m["source"],stamp=m["stamp"],
                                model=m["model"],gps=bool(m["gps"]),n=len(boxes),
                                labels=list(dict.fromkeys(b["code"] for b in boxes)),
                                score=boxes[0]["confidence"]))
            return dict(info,rows=result)

    def read(self,ident,column):
        if column not in ("image","thumb","meta"):
            raise KeyError(column)
        with self.lock,self.db() as con:
            row=con.execute(f"SELECT {column} FROM observations WHERE id=?",(ident,)).fetchone()
        return row[0] if row else None

    def edit(self,ident,state):
        if state not in STATES+("delete",):
            raise ValueError("Unknown state")
        with self.lock:
            with self.db() as con:
                row=con.execute("SELECT size FROM observations WHERE id=?",(ident,)).fetchone()
                if not row:
                    return False
                if state=="delete":
                    con.execute("DELETE FROM observations WHERE id=?",(ident,))
                else:
                    con.execute("UPDATE observations SET state=? WHERE id=?",(state,ident))
            if state=="delete":
                self.used-=row[0]
                self.count-=1
                self.tracks.streams.clear()
            self.revision=secrets.token_hex(8)
            return True

    def report(self):
        with self.lock,self.db() as con:
            return [(n,status,json.loads(m)) for n,status,m in con.execute(
              "SELECT id,state,meta FROM observations ORDER BY id DESC")]
