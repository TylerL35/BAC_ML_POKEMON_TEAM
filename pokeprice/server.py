"""Small web app + JSON API: upload a photo, get the analysis."""
from __future__ import annotations

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from .cardlab import CardlabFormatError
from .predict import format_report, predict_image
from .settings import SettingsError
from .value import format_value_report, value_card

app = FastAPI(title="pokeprice")

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Card Price Estimator</title>
<style>
:root{--bg:#f6f5f1;--fg:#1c1b19;--muted:#6b675f;--card:#fff;--line:#dcd8cf;--accent:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#161513;--fg:#ecebe6;--muted:#a09c93;--card:#201f1c;--line:#3a3833;--accent:#ff8a80}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
main{max-width:720px;margin:0 auto;padding:24px 16px}
h1{font-size:1.4rem;margin:0 0 4px}p.sub{color:var(--muted);margin:0 0 20px}
form{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;display:grid;gap:12px}
label{display:grid;gap:4px;font-size:.9rem;color:var(--muted)}
input,select,button{font:inherit;padding:8px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}
button{background:var(--accent);color:#fff;border:0;font-weight:600;cursor:pointer}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px}
pre{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;white-space:pre-wrap;overflow-wrap:anywhere}
</style></head><body><main>
<h1>Scarlet &amp; Violet card price estimator</h1>
<p class="sub">Upload a photo of one card (raw or in a graded slab) on a plain background.</p>
<form id="f">
<label>Photo<input type="file" name="image" accept="image/*" required></label>
<div class="row">
<label>Grade (optional)<select name="grade"><option value="">Read from photo / estimate</option><option value="0">Ungraded</option>
<option>10</option><option>9.5</option><option>9</option><option>8</option><option>7</option><option>6</option><option>5</option></select></label>
<label>Grader<select name="grader"><option>PSA</option><option>BGS</option><option>CGC</option><option>SGC</option><option>TAG</option></select></label>
</div>
<label>Card ID override (optional, e.g. sv3pt5-199)<input name="card_id"></label>
<button>Estimate price</button></form>
<pre id="out" hidden></pre>
<script>
const f=document.getElementById('f'),out=document.getElementById('out');
f.addEventListener('submit',async e=>{e.preventDefault();out.hidden=false;out.textContent='Analysing...';
 try{const r=await fetch('/predict',{method:'POST',body:new FormData(f)});const j=await r.json();
 out.textContent=r.ok?j.report:('Error: '+(j.detail||r.status));}catch(err){out.textContent='Error: '+err;}});
</script></main></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    grade: str = Form(""),
    grader: str = Form("PSA"),
    card_id: str = Form(""),
):
    data = await image.read()
    try:
        result = predict_image(data, grade=float(grade) if grade else None, grader=grader, card_id=card_id.strip() or None)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(400, str(e)) from e
    return {"report": format_report(result), "result": result}


@app.post("/value")
def value(payload: dict = Body(...)):
    """JSON body: {"cardlab": <Cardlab result object>, "paid": 40.0, "raw_price": 55.0} (paid/raw_price optional)."""
    if not isinstance(payload.get("cardlab"), dict):
        raise HTTPException(400, 'body must contain "cardlab": {...Cardlab result...}')
    try:
        result = value_card(payload["cardlab"], paid=payload.get("paid"), raw_price=payload.get("raw_price"))
    except (CardlabFormatError, SettingsError, ValueError, FileNotFoundError) as e:
        raise HTTPException(400, str(e)) from e
    return {"report": format_value_report(result), "result": result}
