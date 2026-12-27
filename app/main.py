import asyncio, hashlib, hmac, io, ipaddress, json, mimetypes, os, socket, sqlite3, tempfile
from urllib.parse import urlparse
import httpx
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as PImage, Paragraph, SimpleDocTemplate
from xml.sax.saxutils import escape
from . import detectors as d

MAX = 100 * 1024 * 1024
TYPES = {"image": {".jpg", ".jpeg", ".png", ".webp", ".bmp"},
         "video": {".mp4", ".mov", ".avi", ".mkv", ".webm"},
         "audio": {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".weba"}}
KEY = os.getenv("VERISIGHT_KEY", "change-me").encode()

def db(sql, args=()):
    with closing(sqlite3.connect("history.db")) as c, c:
        cur = c.execute(sql, args)
        return cur.lastrowid if sql.startswith("INSERT") else cur.fetchall()

@asynccontextmanager
async def lifespan(_):
    db("CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY, kind TEXT, verdict TEXT, report TEXT)")
    await asyncio.to_thread(d.load_models)
    yield

app = FastAPI(title="VeriSight Pro", lifespan=lifespan)
Path("static/outputs").mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "templates/index.html")

def kind_of(name):
    return next((k for k, v in TYPES.items() if Path(name).suffix.lower() in v), None)

async def process(name, chunks):
    kind = kind_of(name)
    if not kind: raise HTTPException(415, "Unsupported file type.")
    with tempfile.TemporaryDirectory() as tmp:
        path, size = Path(tmp) / f"upload{Path(name).suffix.lower()}", 0
        with path.open("wb") as out:
            async for chunk in chunks:
                size += len(chunk)
                if size > MAX: raise HTTPException(413, "File exceeds 100 MB.")
                out.write(chunk)
        try:
            result = await asyncio.to_thread(getattr(d, f"{kind}_scan"), path)
        except d.Unavailable as e:
            raise HTTPException(503, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))
        except Exception as e:
            print(f"Scan failed: {e!r}")
            raise HTTPException(422, "Could not read this file. It may be corrupted.")
        report = {"filename": name, "kind": kind, "sha256": d.sha256(path), "size": size,
                  "time": datetime.now(timezone.utc).isoformat(),
                  "verdict": d.verdict(result["score"]), **result}
    report["signature"] = hmac.new(KEY, json.dumps(report, sort_keys=True).encode(), hashlib.sha256).hexdigest()
    rid = db("INSERT INTO scans(kind,verdict,report) VALUES(?,?,?)", (kind, report["verdict"], json.dumps(report)))
    return {"id": rid, **report}

@app.post("/api/scan")
async def scan(file: UploadFile = File(...)):
    async def chunks():
        while c := await file.read(1 << 20): yield c
    return await process(file.filename or "", chunks())

def check_url(url):
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise HTTPException(400, "Enter a direct http or https link.")
    try: ips = {a[4][0] for a in socket.getaddrinfo(u.hostname, None)}
    except OSError: raise HTTPException(400, "Host not found.")
    if not all(ipaddress.ip_address(i).is_global for i in ips):
        raise HTTPException(400, "Private or local addresses are blocked.")

@app.post("/api/url")
async def scan_url(body: dict):
    url = str(body.get("url", ""))
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            for _ in range(4):
                check_url(url)
                async with client.stream("GET", url) as r:
                    if r.is_redirect:
                        url = str(r.next_request.url); continue
                    r.raise_for_status()
                    name = Path(urlparse(url).path).name
                    if not kind_of(name):
                        mime = r.headers.get("content-type", "").split(";")[0]
                        name = "download" + (mimetypes.guess_extension(mime) or "")
                    return await process(name, r.aiter_bytes())
    except httpx.HTTPError:
        raise HTTPException(502, "Download failed.")
    raise HTTPException(400, "Too many redirects.")

@app.get("/api/history")
def history(verdict: str = "", kind: str = "", q: str = ""):
    rows = db("SELECT id,report FROM scans WHERE (?='' OR verdict=?) AND (?='' OR kind=?) ORDER BY id DESC LIMIT 200",
              (verdict, verdict, kind, kind))
    out = [{"id": i, **json.loads(r)} for i, r in rows]
    return [r for r in out if q.lower() in r["filename"].lower()]

def get(rid):
    row = db("SELECT report FROM scans WHERE id=?", (rid,))
    if not row: raise HTTPException(404, "Scan not found.")
    return json.loads(row[0][0])

@app.get("/api/report/{rid}.json")
def json_report(rid: int):
    return Response(json.dumps(get(rid), indent=2), media_type="application/json",
                    headers={"Content-Disposition": f"attachment; filename=verisight_{rid}.json"})

@app.get("/api/report/{rid}.pdf")
def pdf_report(rid: int):
    r, st, buf = get(rid), getSampleStyleSheet(), io.BytesIO()
    flow = [Paragraph("VeriSight Pro forensic report", st["Title"])]
    for k, v in r.items():
        if k not in ("maps", "timeline"):
            flow.append(Paragraph(f"<b>{escape(k)}</b>: {escape(str(v))}", st["BodyText"]))
    for name, url in r["maps"].items():
        if Path(url[1:]).exists():
            flow += [Paragraph(name, st["Heading2"]), PImage(url[1:], 420, 260, kind="proportional")]
    SimpleDocTemplate(buf).build(flow)
    return Response(buf.getvalue(), media_type="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename=verisight_{rid}.pdf"})
