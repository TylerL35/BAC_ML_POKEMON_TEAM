"""Static HTML page for hand-labeling images, pre-filled with zero-shot guesses."""

import html
import json
import os
from pathlib import Path

import numpy as np

from cardprep.classes import CLASSES, PASS_CLASSES

DESCRIPTIONS = {
    "single_raw": "One loose card (sleeve / toploader / in hand is fine)",
    "single_slab": "One card in a graded case (PSA, BGS, CGC…)",
    "front_back": "Front and back of the same one card",
    "multi_card": "2+ different cards: lot, binder page, pile",
    "not_card": "No whole card: banner, sealed pack/box, corner close-up",
}


def order_for_labeling(runs: list[str], probs: np.ndarray, seed: int = 0) -> np.ndarray:
    """Interleave runs; within each run put the most uncertain (highest entropy) first."""
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1)
    per_run: dict[str, list[int]] = {}
    for i in np.argsort(-entropy, kind="stable"):
        per_run.setdefault(runs[i], []).append(int(i))
    queues = [per_run[r] for r in sorted(per_run)]
    out: list[int] = []
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return np.array(out, dtype=int)


def write_label_page(items: list[dict], out: Path, existing: dict[str, str]) -> None:
    """items: dicts with itemId, run, title, image (path), guess, confidence."""
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "id": it["itemId"],
            "run": it["run"],
            "title": it["title"] or "",
            "img": os.path.relpath(it["image"], out.parent),
            "guess": it["guess"],
            "conf": round(float(it["confidence"]), 3),
        }
        for it in items
    ]
    options = "".join(
        f'<button data-cls="{c}" class="opt {"pass" if c in PASS_CLASSES else "rej"}">'
        f"<kbd>{i + 1}</kbd><b>{c}</b><span>{html.escape(DESCRIPTIONS[c])}</span></button>"
        for i, c in enumerate(CLASSES)
    )
    page = (
        _TEMPLATE.replace("__OPTIONS__", options)
        .replace("__ITEMS__", json.dumps(payload))
        .replace("__CLASSES__", json.dumps(CLASSES))
        .replace("__EXISTING__", json.dumps(existing))
    )
    out.write_text(page)


_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Card Labeler</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#e2e2dd;--pass:#1f8a4c;--rej:#c0392b;--accent:#2f5fd0}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--panel:#1e1e1e;--ink:#ececea;--muted:#9a9a94;--line:#333;--pass:#3fbf73;--rej:#e5675a;--accent:#7a9cff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--panel);flex-wrap:wrap}
header h1{font-size:15px;margin:0}.bar{flex:1;min-width:120px;height:6px;background:var(--line);border-radius:3px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--accent)}button{font:inherit;cursor:pointer}
.btn{padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink)}
.btn.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:16px;padding:16px;max-width:1200px;margin:0 auto}
@media (max-width:800px){main{grid-template-columns:1fr}}
.img{background:var(--panel);border:1px solid var(--line);border-radius:8px;display:flex;align-items:center;justify-content:center;min-height:300px}
.img img{max-width:100%;max-height:78vh;object-fit:contain}
.side{display:flex;flex-direction:column;gap:8px}.title{font-weight:600}.meta{color:var(--muted);font-size:12px}
.opt{display:grid;grid-template-columns:28px 1fr;gap:0 8px;text-align:left;padding:8px 10px;border:2px solid var(--line);border-radius:8px;background:var(--panel);color:var(--ink)}
.opt kbd{grid-row:span 2;align-self:center;font:12px ui-monospace,monospace;border:1px solid var(--line);border-radius:4px;text-align:center;padding:2px}
.opt span{color:var(--muted);font-size:12px}.opt.pass b{color:var(--pass)}.opt.rej b{color:var(--rej)}
.opt.guess{border-style:dashed;border-color:var(--muted)}.opt.chosen{border-style:solid;border-color:var(--accent);background:color-mix(in srgb,var(--accent) 10%,var(--panel))}
.nav{display:flex;gap:8px}.nav .btn{flex:1}.help{color:var(--muted);font-size:12px}
</style></head><body>
<header><h1>Card Labeler</h1><div class="bar"><i id="prog"></i></div><span id="count"></span>
<button class="btn" id="jump">Next unlabeled</button><button class="btn primary" id="export">Export labels.json</button></header>
<main><div class="img"><img id="img" alt=""></div>
<div class="side"><div class="title" id="title"></div><div class="meta" id="meta"></div>
__OPTIONS__
<div class="nav"><button class="btn" id="prev">← Prev</button><button class="btn" id="next">Next →</button></div>
<p class="help">Keys 1–5 pick a label and move on. Enter accepts the dashed guess. ← → to move. Progress is saved in this browser; click Export when done and move the file to data/labels/.</p>
</div></main>
<script>
const ITEMS=__ITEMS__, CLASSES=__CLASSES__, EXISTING=__EXISTING__, KEY="cardlabels:v1";
let labels={...EXISTING};
try{Object.assign(labels,JSON.parse(localStorage.getItem(KEY)||"{}"))}catch(e){}
let i=Math.max(0,ITEMS.findIndex(x=>!labels[x.id]));
const $=id=>document.getElementById(id);
function save(){try{localStorage.setItem(KEY,JSON.stringify(labels))}catch(e){}}
function render(){
  const it=ITEMS[i];$("img").src=it.img;$("title").textContent=it.title;
  $("meta").textContent=`${i+1}/${ITEMS.length} · ${it.run} · item ${it.id} · guess ${it.guess} (${Math.round(it.conf*100)}%)`;
  document.querySelectorAll(".opt").forEach(b=>{b.classList.toggle("guess",b.dataset.cls===it.guess);b.classList.toggle("chosen",b.dataset.cls===labels[it.id])});
  const n=ITEMS.filter(x=>labels[x.id]).length;$("count").textContent=`${n} labeled`;$("prog").style.width=(100*n/ITEMS.length)+"%";
}
function choose(c){labels[ITEMS[i].id]=c;save();if(i<ITEMS.length-1)i++;render()}
document.querySelectorAll(".opt").forEach(b=>b.onclick=()=>choose(b.dataset.cls));
$("prev").onclick=()=>{if(i>0)i--;render()};$("next").onclick=()=>{if(i<ITEMS.length-1)i++;render()};
$("jump").onclick=()=>{const j=ITEMS.findIndex(x=>!labels[x.id]);if(j>=0){i=j;render()}};
$("export").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(labels,null,1)],{type:"application/json"}));a.download="labels.json";a.click()};
document.addEventListener("keydown",e=>{
  if(e.key>="1"&&e.key<=String(CLASSES.length))choose(CLASSES[+e.key-1]);
  else if(e.key==="Enter")choose(ITEMS[i].guess);
  else if(e.key==="ArrowLeft")$("prev").click();else if(e.key==="ArrowRight")$("next").click();
});
render();
</script></body></html>
"""
