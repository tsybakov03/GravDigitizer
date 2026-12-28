"""Generate a self-contained offline browser tool for reviewing pixel anchors."""

from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path

_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GravDigitizer | Anchor review</title>
<style>
:root { color-scheme: dark; font-family: system-ui,sans-serif; background:#0b1821; color:#e4edf1 }
* { box-sizing:border-box } body { margin:0 } header { padding:18px 22px; background:#193440; border-bottom:1px solid #375769 }
h1 { margin:0 0 5px; font-size:22px } .note { color:#bcd1da; font-size:13px }
main { display:grid; grid-template-columns:minmax(440px,1fr) minmax(330px,420px);height:calc(100vh - 94px);gap:10px;padding:12px }
.panel {border:1px solid #395361;border-radius:8px;overflow:hidden;background:#152733;min-width:0;display:flex;flex-direction:column}
.controls {display:flex;flex-wrap:wrap;gap:7px;align-items:center;padding:10px;border-bottom:1px solid #395361}
button,input,select {font:inherit;color:inherit;background:#203d4d;border:1px solid #608090;border-radius:5px;padding:6px 8px}
button {cursor:pointer} button:hover {background:#335c6d} button.primary {background:#076c76;border-color:#30acb9}
button.danger {background:#623b42} #view {overflow:auto;flex:1;background:#0a1217}
#sheet {position:relative;display:block;margin:10px;line-height:0} #sheet img {width:100%;height:auto;display:block;cursor:crosshair;user-select:none}
#overlay {position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible}
#cursor {white-space:nowrap;font-family:monospace;font-size:12px} .editor {padding:10px;flex-shrink:0;line-height:1.55}.editor label {display:block;margin:4px 0}.editor input {width:120px}
#rows {overflow:auto;flex:1;padding:8px} .row {display:grid;grid-template-columns:20px 1fr auto;gap:5px;align-items:center;border-bottom:1px solid #345162;padding:8px 0}.row input[type=number]{width:75px;max-width:100%;margin:2px}.row .pos {font-family:monospace;font-size:12px;color:#bcd1da}.row .values {display:flex;flex-wrap:wrap;align-items:center;gap:4px}.row.selected{background:#294b58}.sign-unknown {color:#ff88db;font-weight:600}.raw-text {font-size:12px;color:#cbd9de}.row select{max-width:145px}.row input[type=checkbox]{accent-color:#00bc8b}.foot {padding:11px;border-top:1px solid #395361;line-height:1.5}
@media (max-width:800px){main{grid-template-columns:1fr;height:auto} #view{height:60vh} #rows{max-height:42vh}.panel{min-width:0}}
</style></head>
<body><header><h1>GravDigitizer · Offline anchor review</h1><div id="subtitle" class="note"></div></header>
<main><section class="panel"><div class="controls"><button id="minus">−</button><button id="plus">+</button><button id="fit">Fit</button><button id="native">1:1</button><span id="zoom" class="note"></span><span id="cursor"></span></div>
<div id="view"><div id="sheet"><img id="image" draggable="false" alt="Working map"><svg id="overlay" xmlns="http://www.w3.org/2000/svg"></svg></div></div></section>
<section class="panel"><div class="editor"><strong id="mode"></strong><div id="instructions" class="note"></div><div>Click image to select a pixel. Selected: <strong id="selection">—</strong></div><div id="fields"></div><button id="add" class="primary">Add reviewed anchor</button></div><div class="controls"><span id="count"></span><button id="download" class="primary">Download CSV</button></div><div id="rows"></div><div class="foot note">Green = approved; orange = unreviewed imported anchor; magenta = sign unknown, select it explicitly; blue cross = selected pixel. Only approved coordinates are exported, never the source image. Files stay local; no network or tracking.</div></section></main>
<script>
'use strict';
const DATA = __DATA__;
const $=id=>document.getElementById(id);
const mode=DATA.mode; const labelMode=mode==='labels';
const W=DATA.coordinate_width, H=DATA.coordinate_height;
function needsSign(a){return a.source==='ocr_unsigned'||a.source==='rapid_ocr_unsigned';}
let rows=DATA.anchors.map(a=>({...a,approved:false,signConfirmed:!needsSign(a),
    signChoice:'',magnitude:needsSign(a)?Math.abs(a.value):null})), selected=null, zoomFactor=1;
function signReady(a){return !labelMode || !needsSign(a) || (a.signConfirmed && (a.signChoice==='-1' || a.signChoice==='1'));}
function chooseSign(a,choice){a.signChoice=choice;a.signConfirmed=choice==='-1'||choice==='1';a.value=a.signConfirmed?Number(choice)*a.magnitude:a.magnitude;a.approved=false;}
$('subtitle').textContent=DATA.filename+' · '+mode+' · coordinate grid '+W+' × '+H+' pixels';
$('mode').textContent=labelMode?'Contour label anchors':'Ground control points (GCPs)';
$('instructions').textContent=labelMode?'Review OCR candidates against the map. Unsigned magnitudes require an explicit sign choice before approval. Values should be signed physical mGal.':'Click the original scan, then enter independently known world X/Y in '+(DATA.crs||'your verified CRS')+'. At least three well-distributed non-collinear control points are required.';
$('fields').innerHTML=labelMode?'<label>Signed value (mGal) <input id="value" type="number" step="any" required></label>':'<label>World X <input id="worldx" type="number" step="any" required></label><label>World Y <input id="worldy" type="number" step="any" required></label>';
$('image').src='data:image/png;base64,'+DATA.image;
$('overlay').setAttribute('viewBox',`0 0 ${W} ${H}`); $('overlay').setAttribute('preserveAspectRatio','none');
function fit(){ zoomFactor=Math.min(1,($('view').clientWidth-25)/DATA.image_width); resize(); }
function resize(){ $('sheet').style.width=Math.max(50, Math.round(DATA.image_width*zoomFactor))+'px'; $('zoom').textContent=Math.round(zoomFactor*100)+'%'; draw(); }
function coordinates(event){const r=$('image').getBoundingClientRect();return [Math.max(0,Math.min(W-1,(event.clientX-r.left)/r.width*W-.5)),Math.max(0,Math.min(H-1,(event.clientY-r.top)/r.height*H-.5))];}
const round=v=>Math.round(v*1000)/1000;
$('image').onmousemove=e=>{let [x,y]=coordinates(e);$('cursor').textContent=`x=${round(x)} y=${round(y)}`};
$('image').onclick=e=>{selected=coordinates(e).map(round);$('selection').textContent=selected.join(', ');draw();(labelMode?$('value'):$('worldx')).focus()};
$('fit').onclick=fit;$('native').onclick=()=>{zoomFactor=1;resize()};$('plus').onclick=()=>{zoomFactor=Math.min(6,zoomFactor*1.35);resize()};$('minus').onclick=()=>{zoomFactor=Math.max(.08,zoomFactor/1.35);resize()};
function finiteInput(id){const s=$(id).value;if(s.trim()===''||!Number.isFinite(Number(s))) throw new Error('Enter finite coordinates/value.');return Number(s)}
$('add').onclick=()=>{try{if(!selected)throw new Error('Click a map pixel first.');const [col,row]=selected;let a=labelMode?{x:col,y:row,value:finiteInput('value'),confidence:1,source:'manual',signConfirmed:true}:{col,row,x:finiteInput('worldx'),y:finiteInput('worldy')};rows.push({...a,approved:true});selected=null;$('selection').textContent='—';render()}catch(e){alert(e.message)}};
function position(a){return labelMode?[a.x,a.y]:[a.col,a.row]}
function circle(svg,a){const [x,y]=position(a);const r=Math.max(3,3*W/Math.max(1,$('image').clientWidth));const el=document.createElementNS(svg.namespaceURI,'circle');el.setAttribute('cx',x+.5);el.setAttribute('cy',y+.5);el.setAttribute('r',r);el.setAttribute('fill',a.approved?'#00bc8b':(!signReady(a)?'#de49bc':'#f59b27'));el.setAttribute('stroke','#101010');el.setAttribute('stroke-width',Math.max(1,r*.2));svg.append(el)}
function draw(){const svg=$('overlay');svg.replaceChildren();rows.forEach(a=>circle(svg,a));if(selected){const [x,y]=selected;const r=Math.max(4,5*W/Math.max(1,$('image').clientWidth));const cross=document.createElementNS(svg.namespaceURI,'path');cross.setAttribute('d',`M ${x-r} ${y+.5} h ${2*r} M ${x+.5} ${y-r} v ${2*r}`);cross.setAttribute('stroke','#08a8ff');cross.setAttribute('stroke-width',Math.max(1,r*.25));svg.append(cross)}}
function numberBox(key,a,container){const input=document.createElement('input');input.type='number'; input.step='any';input.value=a[key];input.title=key;input.setAttribute('aria-label',key);input.onchange=()=>{if(input.value.trim()===''||!Number.isFinite(Number(input.value))){input.value=a[key];return}if(key==='magnitude' && Number(input.value)<0){input.value=a[key];return}a[key]=Number(input.value);if(key==='magnitude')chooseSign(a,a.signChoice);a.approved=false;render()};container.append(document.createTextNode(key+' '),input)}
function render(){const container=$('rows');container.replaceChildren();rows.forEach((a,i)=>{
const div=document.createElement('div');div.className='row';
const checked=document.createElement('input');checked.type='checkbox';checked.title='Approve this anchor for CSV';checked.checked=a.approved;checked.disabled=!signReady(a);if(checked.disabled)checked.title='Select the sign before approval';
checked.onchange=()=>{a.approved=checked.checked&&signReady(a);render()};
const mid=document.createElement('div');const pos=document.createElement('div');pos.className='pos';pos.textContent=(i+1)+'. Pixel: '+position(a).map(round).join(', ');pos.title='Click to locate anchor';pos.style.cursor='pointer';pos.onclick=()=>{const [x,y]=position(a);const rect=$('image').getBoundingClientRect();$('view').scrollTo({left:Math.max(0,x/W*rect.width-$('view').clientWidth/2),top:Math.max(0,y/H*rect.height-$('view').clientHeight/2),behavior:'smooth'})};mid.append(pos);
if(labelMode && a.text){const raw=document.createElement('div');raw.className='raw-text';raw.textContent='OCR text: '+a.text+' ('+(a.source||'manual')+')';mid.append(raw);}
const values=document.createElement('div');values.className='values';
if(labelMode && needsSign(a)){
  const badge=document.createElement('span');badge.className='sign-unknown';badge.textContent=signReady(a)?'Confirmed sign: '+(a.signChoice==='-1'?'−':'+'):'SIGN UNKNOWN';values.append(badge);
  numberBox('magnitude',a,values);
  const sign=document.createElement('select');sign.setAttribute('aria-label','Confirm physical sign');for(const [key,text] of [['','Select sign…'],['-1','− Negative'],['1','+ Positive']]){const opt=document.createElement('option');opt.value=key;opt.textContent=text;sign.append(opt)}sign.value=a.signChoice;sign.onchange=()=>{chooseSign(a,sign.value);render()};values.append(sign);
  numberBox('confidence',a,values);
  if(signReady(a)){const actual=document.createElement('span');actual.textContent='mGal: '+a.value;values.append(actual)}
}else{(labelMode?['value','confidence']:['x','y']).forEach(k=>numberBox(k,a,values));}
mid.append(values);const del=document.createElement('button');del.className='danger';del.textContent='×';del.title='Remove this anchor';del.onclick=()=>{rows.splice(i,1);render()};div.append(checked,mid,del);container.append(div)});$('count').textContent=rows.filter(a=>a.approved&&signReady(a)).length+'/'+rows.length+' approved';draw()}
$('download').onclick=()=>{if(rows.some(a=>a.approved&&!signReady(a))){alert('Confirm the sign of unsigned OCR anchors first.');return}let approved=rows.filter(a=>a.approved&&signReady(a));if(!approved.length){alert('Approve or add at least one anchor.');return}if(!labelMode&&approved.length<3){alert('At least three GCPs required.');return}const cols=labelMode?['x','y','value','confidence']:['col','row','x','y'];for(const a of approved){if(cols.some(k=>!Number.isFinite(a[k])) || (labelMode&&(a.confidence<0||a.confidence>1))){alert('Invalid anchor value/confidence.');return}}const csv=cols.join(',')+'\r\n'+approved.map(a=>cols.map(k=>a[k]).join(',')).join('\r\n')+'\r\n';const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));let link=document.createElement('a');link.href=url;link.download=DATA.download_name;link.click();setTimeout(()=>URL.revokeObjectURL(url),2000)};
$('image').onload=fit;render();
</script></body></html>"""


def _load_review_anchors(path: Path):
    """Load signed/manual or provisional OCR anchors for review only.

    This is deliberately separate from the manual inference loader; a provisional
    unsigned candidate must remain tagged, and cannot be passed directly as manual.
    """
    from gravdigitizer.labels import LabelAnchor

    path = Path(path)
    if path.suffix.casefold() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(rows, dict):
            rows = rows.get("anchors")
        if not isinstance(rows, list):
            raise ValueError("JSON review anchors must be an array")
    elif path.suffix.casefold() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
    else:
        raise ValueError("Review anchor file must end in .csv or .json")
    result = []
    for i, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict):
                raise TypeError("anchor must be an object")
            source = str(row.get("source") or "manual").strip().lower()
            value = float(str(row["value"]).replace(",", "."))
            if source in {"ocr_unsigned", "rapid_ocr_unsigned"} and value < 0:
                raise ValueError("unsigned OCR magnitude cannot be negative")
            confidence = (
                1.0 if row.get("confidence") in (None, "") else float(row["confidence"])
            )
            result.append(
                LabelAnchor(
                    float(row["x"]),
                    float(row["y"]),
                    value,
                    confidence,
                    source,
                    str(row["text"]) if row.get("text") is not None else None,
                )
            )
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"Invalid review anchor at row {i}: {error}") from error
    return result


def create_review(
    input_path: Path,
    output_path: Path,
    *,
    mode: str = "labels",
    max_dimension: int | None = 5000,
    existing_anchors: Path | None = None,
    crs: str | None = None,
    gcps=None,
    world_file: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Create offline HTML. Labels use working raster; GCP mode uses native pixels."""
    from PIL import Image

    from gravdigitizer.georef import load_raster
    from gravdigitizer.pipeline import load_gcps

    input_path, output_path = Path(input_path), Path(output_path)
    if output_path.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Review output must end in .html")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Review file exists: {output_path}")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if max_dimension is not None and max_dimension <= 0:
        raise ValueError("Maximum dimension must be positive")
    anchors = []
    if mode == "labels":
        raster = load_raster(
            input_path,
            max_dimension=max_dimension,
            crs=crs,
            gcps=gcps,
            world_file=world_file,
        )
        image = Image.fromarray(raster.image)
        width, height = raster.width, raster.height
        if existing_anchors is not None:
            from gravdigitizer.ocr_review import verify_native_review_artifact

            verify_native_review_artifact(existing_anchors, input_path, raster)
            anchors = [
                {
                    "x": float(a.x),
                    "y": float(a.y),
                    "value": float(a.value),
                    "confidence": float(a.confidence),
                    "source": a.source,
                    "text": a.text,
                }
                for a in _load_review_anchors(existing_anchors)
            ]
    elif mode == "gcps":
        if gcps is not None or world_file is not None:
            raise ValueError(
                "GCP review uses the original scan, not an already applied transform"
            )
        # Use the same bitonal normalization as the raster loader, without any
        # projective warp or affine resampling of the native coordinate grid.
        from gravdigitizer.georef import read_original_pixels

        pixels, _, (width, height) = read_original_pixels(
            input_path, max_dimension=max_dimension
        )
        image = Image.fromarray(pixels)
        if existing_anchors is not None:
            anchors = [
                {"col": c, "row": r, "x": x, "y": y}
                for c, r, x, y in load_gcps(existing_anchors)
            ]
    else:
        raise ValueError("Review mode must be labels or gcps")
    # The HTML contains user data only for local viewing; escape metadata before
    # placing it inside script context and embed pixels, never fetch a URL.
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = {
        "mode": mode,
        "filename": input_path.name,
        "coordinate_width": width,
        "coordinate_height": height,
        "image_width": image.width,
        "image_height": image.height,
        "image": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "crs": crs,
        "anchors": anchors,
        "download_name": input_path.stem
        + ("_anchors.csv" if mode == "labels" else "_gcps.csv"),
    }
    safe = (
        json.dumps(data, ensure_ascii=True, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_PAGE.replace("__DATA__", safe), encoding="utf-8")
    return output_path
