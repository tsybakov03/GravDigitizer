"""Experimental automatic OCR draft values for owner-confirmed current series.

Frozen local optical/context policy; no reference input, reviewed assignments,
gap-only fills, topology inference, or geometry modifications. Explicit opt-in.

Run with python -m gravdigitizer.auto_values --help.
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pytesseract
from affine import Affine
from PIL import Image
from pyproj import CRS, network
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from gravdigitizer._auto_value_glyphs import detect_with_context
from gravdigitizer.apply_values import layer_fingerprint
from gravdigitizer.georef import load_raster
from gravdigitizer.hydro_overlay import _metric_crs, _operation
from gravdigitizer.labels import _paper_u8, _parse_ocr_number
from gravdigitizer.pipeline import load_gcps_with_hash
from gravdigitizer.restore_gaps import raster_sidecar_hashes

CONFIG={"implicit_decimal_places":1,"unsigned_sign":-1,"label_step":.5,"zero_is_real":True,"provenance":"explicit owner-confirmed calibration, this supplied series only"}
RAPID_MIN=.95;TESS_MIN=.80

def token(t):
    t=str(t).strip().replace("−","-").replace("–","-").replace(",",".").replace("·",".").replace(" ","")
    if not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?",t):return None
    d=t.lstrip("+-").replace(".","")
    if len(d)!=3:return None
    return {"text":t,"digits":d,"decimal":"." in t,"sign":-1 if t.startswith("-") else 1 if t.startswith("+") else None}

def magnitude(t):
    return abs(float(t["text"])) if t["decimal"] else int(t["digits"])/10**CONFIG["implicit_decimal_places"]

def agreement(primary,reads):
    if not primary:return None,"invalid_primary_token"
    high=[r for r in reads if r["token"] and r["confidence"]>=TESS_MIN]
    if any(r["alphabetic_conflict"] for r in reads):return None,"independent_ocr_alphabetic_conflict"
    if any(r.get("text","").strip() and r["confidence"]>=TESS_MIN and r.get("token") is None for r in reads):return None,"independent_ocr_unparseable_conflict"
    if not high:return None,"independent_ocr_abstain"
    if any(r["token"]["digits"]!=primary["digits"] or not math.isclose(magnitude(r["token"]),magnitude(primary),abs_tol=1e-7) for r in high):
        return None,"independent_ocr_magnitude_conflict"
    if len({r["direction"] for r in high})!=1:return None,"independent_orientation_ambiguous"
    signs={r["token"]["sign"] for r in high if r["token"]["sign"] is not None}
    if primary["sign"] is not None:signs.add(primary["sign"])
    # User's negative convention never overrides contradictory explicit plus.
    if 1 in signs:return None,"explicit_positive_conflict"
    return {"direction":high[0]["direction"],"readings":high,"signs":sorted(signs)},"independent_magnitude_agreement"

def physical_value(primary,agreed):
    if agreed is None:return None,"no_independent_agreement"
    if primary["sign"]==1 or 1 in agreed["signs"]:return None,"explicit_positive_conflict"
    v=magnitude(primary)
    if not math.isclose(v/CONFIG["label_step"],round(v/CONFIG["label_step"]),abs_tol=1e-7):
        return None,"off_owner_confirmed_interval"
    return (0.0 if v==0 else -v), "explicit_owner_calibration"

def context(raw,endpoints,margin=12,half=25):
    p,q=np.asarray(endpoints,dtype=float);L=np.linalg.norm(q-p)
    if L<20:return None
    axis=(q-p)/L;n=np.array([-axis[1],axis[0]])
    lo=np.floor(np.min([p,q],axis=0)-half-margin-8).astype(int).clip(0)
    hi=np.minimum(np.ceil(np.max([p,q],axis=0)+half+margin+9).astype(int),[raw.shape[1],raw.shape[0]])
    x0,y0=lo;x1,y1=hi;a=raw[y0:y1,x0:x1]
    if not a.size:return None
    p=p-lo;q=q-lo
    levels=set(np.unique(a).tolist())
    if levels<={0,1,16} and 1 in levels:paper=np.where(a==0,0,255).astype(np.uint8)
    else:_,paper=cv2.threshold(a.astype(np.uint8),0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    off=p-axis*margin
    M=np.array([[*axis,-float(off@axis)],[*n,half-float(off@n)]])
    view=cv2.warpAffine(paper,M,(round(L)+2*margin,2*half+1),flags=cv2.INTER_NEAREST,borderValue=255)
    _,labels,stats,_=cv2.connectedComponentsWithStats((view<128).astype(np.uint8),8)
    w=view.shape[1];left=[];right=[];cross=False
    for i,(x,y,bw,bh,ar) in enumerate(stats[1:],1):
        if ar<2:continue
        if x<=1 and x+bw<w/2:left.append(i)
        elif x+bw>=w-1 and x>w/2:right.append(i)
        elif x<=1 or x+bw>=w-1:cross=True
        if y<=1 and y+bh>=view.shape[0]-1 and x+bw>margin+4 and x<w-margin-4:cross=True
    clean=view.copy()
    if len(left)==1 and len(right)==1:
        for i in [*left,*right]:clean[labels==i]=255
    else:cross=True
    return {"paper":paper,"endpoints":[p.tolist(),q.tolist()],"raw_gap":view[:,margin+2:w-margin-2],"clean_gap":clean[:,margin-2:w-margin+2],"ok":not cross,"arms":[len(left),len(right)]}

def tess(ctx):
    """Unrestricted Tesseract; variants not independent votes."""
    records=[]
    for kind in ("raw_gap","clean_gap"):
        for direction in (0,180):
            a=ctx[kind] if direction==0 else np.rot90(ctx[kind],2).copy()
            if not a.size:continue
            a=cv2.resize(a,None,fx=3.,fy=3.,interpolation=cv2.INTER_CUBIC)
            a=cv2.copyMakeBorder(a,20,20,20,20,cv2.BORDER_CONSTANT,value=255)
            for psm in (7,8):
                d=pytesseract.image_to_data(a,lang="eng",config=f"--oem 1 --psm {psm}",output_type=pytesseract.Output.DICT,timeout=5)
                ws=[(str(t).strip(),float(c)/100) for t,c in zip(d["text"],d["conf"]) if str(t).strip() and float(c)>=0]
                text="".join(w for w,c in ws)
                records.append({"variant":kind,"direction":direction,"psm":psm,"text":text,"confidence":min((c for w,c in ws),default=0.),"token":token(text),"alphabetic_conflict":any(c>=TESS_MIN and re.search(r"[A-Za-zА-Яа-я]",w) for w,c in ws)})
    return records

AUTOMATIC_SOURCES={"rapid_ocr_review","rapid_ocr_unsigned"}
BENIGN_REASONS={"continuous_ink","extends_beyond_glyph_scale","curved_shape","large_loop"}
METHOD="auto_ocr_draft"


def physical_raw(raw):
    """Use the project's raw parser, never old estimated numeric attributes."""
    t=token(raw)
    if t is None:return None,"invalid_primary_token"
    if t["sign"]==1:return None,"explicit_positive_conflict"
    val=_parse_ocr_number(t["text"],value_scale=1.,implicit_decimal_places=1,
                          unsigned_sign=-1,value_range=None,value_step=.5)
    if val is None or not math.isfinite(val) or val>0:return None,"invalid_or_off_interval"
    return float(val) if val else 0.,"explicit_owner_calibration"


def bound_reading(row,bridge,region,old_config):
    """Exact raw anchor/reading association, plus calibrated agreement of all
    readings attached to this bridge. Explicit plus/contradiction is a veto."""
    rid=bridge["region_index"]; anchor=region["anchor"]
    ev=row.get("provisional_label_evidence") or {}
    readings=ev.get("readings") or []
    ids={b["region_index"] for b in row.get("text_bridges",[])}
    if not readings or any(rd.get("region_index") not in ids for rd in readings):
        return None,"unbound_raw_reading"
    reads=[rd for rd in readings if rd.get("region_index")==rid]
    if not reads or not any(rd.get("source")==anchor.get("source") and rd.get("text")==anchor.get("text") for rd in reads):
        return None,"unbound_raw_reading"
    if any(rd.get("source") not in AUTOMATIC_SOURCES for rd in reads):
        return None,"nonautomatic_reading_source"
    if old_config.get("unsigned_sign")==1:return None,"contradictory_prior_calibration"
    for rd in [ev,*reads]:
        raw=token(rd.get("text"))
        if raw is None:return None,"unbound_raw_reading"
        oldval=rd.get("value");oldmag=rd.get("magnitude")
        prior=_parse_ocr_number(raw["text"],value_scale=float(old_config.get("scale",1.)),implicit_decimal_places=int(old_config.get("implicit_decimal_places",0)),unsigned_sign=old_config.get("unsigned_sign"),value_range=None,value_step=None)
        old_expected=abs(float(raw["text"]))/(1 if raw["decimal"] else 10**int(old_config.get("implicit_decimal_places",0)))*float(old_config.get("scale",1.))
        if oldval is not None and (float(oldval)>0 or prior is None or not math.isclose(float(oldval),prior,abs_tol=1e-7)):
            return None,"contradictory_prior_numeric_evidence"
        if oldmag is not None and not math.isclose(float(oldmag),old_expected,abs_tol=1e-7):
            return None,"contradictory_prior_numeric_evidence"
    values=[]
    for raw in [anchor.get("text"),*[rd.get("text") for rd in reads]]:
        v,status=physical_raw(raw)
        if v is None:return None,status
        values.append(v)
    if any(not math.isclose(v,values[0],abs_tol=1e-7) for v in values):
        return None,"conflicting_calibrated_readings"
    return values[0],"bound_calibrated_reading"


def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return "sha256:"+h.hexdigest()


def sidecars(raw):
    return raster_sidecar_hashes(raw)


def csv_rows(path,keys):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if reader.fieldnames is None or not set(keys)<=set(reader.fieldnames) or len(set(reader.fieldnames))!=len(reader.fieldnames):
            raise ValueError(f"CSV has missing or repeated fields: {Path(path).name}")
        rows=list(reader)
    return rows


def snapshot(paths):
    result={k:(layer_fingerprint(v) if k in {"main","review","unmasked"} else sha256_file(v))
            for k,v in paths.items()}
    result["raster_sidecars"]=sidecars(paths["raw"])
    return result


def _positive_id(value):
    if isinstance(value,bool) or not re.fullmatch(r"[1-9]\d*",str(value)):
        raise ValueError("Invalid feature Id")
    return int(value)


def validate_sources(paths,expected_raw_sha256,expected_report_sha256=None):
    """Fail closed on stale report, edited approval CSV, wrong source vector,
    gap rows or unverifiable raw identity. Raw sha is a separately supplied
    exact file binding because legacy extraction reports omit that digest."""
    report_digest=sha256_file(paths["report"])
    if expected_report_sha256 is not None and report_digest!="sha256:"+expected_report_sha256.removeprefix("sha256:").lower():raise ValueError("Source report hash mismatch")
    data=json.loads(Path(paths["report"]).read_text(encoding="utf-8-sig"))
    if not isinstance(data.get("maps"),list) or len(data["maps"])!=1:raise ValueError("Expected one completed extraction report")
    m=data["maps"][0]
    # Historical explicit GCP report must identify saved control file; no
    # inline/guessed control geometry. Bind and independently recompute georef.
    if m.get("gcp_input_count"):
        recorded=m.get("gcp_input_source")
        if not recorded or recorded=="inline":raise ValueError("Saved GCP file required")
        gcp=Path(recorded)
        if not gcp.is_file():raise ValueError("Original report GCP file is unavailable")
        paths["gcps"]=gcp
    before=snapshot(paths)
    if report_digest!=before["report"]:raise ValueError("Source report changed during parse")
    if before["raw"]!=("sha256:"+expected_raw_sha256.removeprefix("sha256:").lower()):
        raise ValueError("Raw raster hash mismatch")
    if m.get("status")!="completed" or Path(m.get("input","")).name!=Path(paths["raw"]).name:
        raise ValueError("Wrong or incomplete source map report")
    if m.get("rectified") or m.get("resampled") or m.get("georef_approximate") is not False or not m.get("working_pixel_coordinates") or m.get("coordinate_space")!="world":
        raise ValueError("Exact native nonrectified world-coordinate extraction required")
    if m.get("labeled_count")!=0:raise ValueError("Source must be original all-null automatic extraction")
    if m.get("source_fingerprints")!={k:before[k] for k in ("main","review")}:
        raise ValueError("Stale main/review fingerprint")
    gap=m.get("gap_ocr_review") or {}
    if gap.get("status")!="completed" or gap.get("unmasked_fingerprint")!=before["unmasked"]:
        raise ValueError("Missing or stale completed unmasked/gap evidence")
    if network.is_network_enabled():raise ValueError("Offline PROJ only")
    if paths["raw"].suffix.casefold() not in {".tif",".tiff",".png",".jpg",".jpeg"}:raise ValueError("Expected local raster extension")
    with paths["raw"].open("rb") as f:
        if not f.read(8).startswith((b"II*\x00",b"MM\x00*",b"II+\x00",b"MM\x00+",b"\x89PNG\r\n\x1a\n",b"\xff\xd8")):raise ValueError("Expected actual TIFF/PNG/JPEG raster bytes")
    if Path(m.get("output","")).name!=paths["main"].name or Path(m.get("semantic_review_layer","")).name!=paths["review"].name or Path(m.get("unmasked_audit_layer","")).name!=paths["unmasked"].name or Path(m.get("text_mask","")).name!=paths["textmask"].name or Path(m.get("values_review_csv","")).name!=paths["values"].name or Path(gap.get("csv","")).name!=paths["gap"].name:
        raise ValueError("Report artifact names do not match exact input artifacts")
    for kind in ("main","review","unmasked"):
        with paths[kind].open("rb") as f:
            if f.read(16)!=b"SQLite format 3\x00":raise ValueError("Actual local GeoPackage required")
    if "gcps" in paths:
        gcps,digest=load_gcps_with_hash(paths["gcps"])
        if len(gcps)!=m["gcp_input_count"] or (m.get("gcp_input_sha256") and m["gcp_input_sha256"]!=digest):raise ValueError("Saved GCP count or digest mismatch")
        raster=load_raster(paths["raw"],gcps=gcps,crs=m["crs"])
        oldrmse=m.get("gcp_rmse_native_units")
        if oldrmse is None or raster.geo.gcp_rmse is None or not math.isclose(raster.geo.gcp_rmse,float(oldrmse),rel_tol=0,abs_tol=1e-6):raise ValueError("GCP fit RMSE mismatch")
    else:raster=load_raster(paths["raw"])
    geo=raster.geo
    # Saved historical least-squares affine may differ by micrometres across
    # solver builds. Bound the maximum four-corner physical displacement to
    # 0.1mm, not a cartographic tolerance. Use original affine for all bridges.
    _metric_crs(m["crs"])
    actual=geo.transform;expected=Affine(*m["transform"])
    corners=[(0,0),(m["width"],0),(0,m["height"]),(m["width"],m["height"])]
    corner_gap=max(math.dist(actual*c,expected*c) for c in corners) if actual is not None else float("inf")
    if not geo.georeferenced or geo.approximate or geo.homography is not None or raster.rectified or raster.resampled or not CRS.from_user_input(geo.crs).equals(CRS.from_user_input(m["crs"]),ignore_axis_order=True) or not math.isfinite(corner_gap) or corner_gap>1e-4:
        raise ValueError("Native georeference not independently reproduced")
    raw=np.asarray(Image.open(paths["raw"]).convert("L"))
    mask=np.asarray(Image.open(paths["textmask"]).convert("L"))
    if mask.shape!=raw.shape or not set(np.unique(mask))<={0,255} or int(np.count_nonzero(mask))!=m.get("text_mask_removed_pixels"):raise ValueError("Textmask pixels/dimensions mismatch report")
    region_union=np.zeros(mask.shape,bool)
    for region in m.get("text_regions",[]):
        x0,y0,x1,y1=map(int,region["bbox"])
        if not (0<=x0<x1<=raw.shape[1] and 0<=y0<y1<=raw.shape[0]) or int(np.count_nonzero(mask[y0:y1,x0:x1]))!=region["removed_pixels"]:
            raise ValueError("Text region mask/count mismatch")
        region_union[y0:y1,x0:x1]=True
    if np.any((mask!=0)&~region_union):raise ValueError("Textmask pixels outside exact region union")
    del region_union
    # Exact extraction-normalized raster with valid mask, not raw PIL
    # palette index (historical 711/82 use dark intensity 16).
    if raster.image.shape[:2]!=raw.shape or (raster.valid_mask is not None and np.any((mask!=0)&~raster.valid_mask)):
        raise ValueError("Textmask includes invalid or nonnative pixels")
    for region in m.get("text_regions",[]):
        x0,y0,x1,y1=map(int,region["bbox"]);pad=25
        xa,ya=max(0,x0-pad),max(0,y0-pad);xb,yb=min(raw.shape[1],x1+pad),min(raw.shape[0],y1+pad)
        paper=_paper_u8(raster.image[ya:yb,xa:xb])
        if np.any((mask[y0:y1,x0:x1]!=0)&(paper[y0-ya:y1-ya,x0-xa:x1-xa]!=0)):
            raise ValueError("Textmask includes non-ink pixels")
    del raster
    if raw.shape!=(m["height"],m["width"]):raise ValueError("Raster dimensions do not match exact working coordinates")
    if len(gpd.list_layers(paths["main"]))!=1 or len(gpd.list_layers(paths["review"]))!=1 or len(gpd.list_layers(paths["unmasked"]))!=1:
        raise ValueError("Ambiguous input layers")
    frames={k:gpd.read_file(paths[k]) for k in ("main","review","unmasked")}
    target=_metric_crs(m["output_crs"])
    if not target.is_projected or any(abs(a.unit_conversion_factor-1)>1e-8 for a in target.axis_info[:2]):raise ValueError("Projected metre output CRS required")
    allowed={"main":"unassigned","review":"semantic_review","unmasked":"unmasked_audit"}
    for kind,f in frames.items():
        if not f.crs or not target.equals(CRS.from_user_input(f.crs),ignore_axis_order=True) or not {"Id","Z_mGal","Method","LConf"}<=set(f.columns) or f.Id.isna().any() or not f.Id.is_unique:
            raise ValueError("Input CRS/schema/Ids mismatch")
        if f.Z_mGal.notna().any() or any(str(v or "").casefold()!=allowed[kind] for v in f.Method):raise ValueError("Manual, agent, reviewed, restored or already valued input is prohibited")
        if any(_positive_id(i)<1 for i in f.Id) or any(x is None or x.is_empty or not x.is_valid or x.geom_type!="LineString" or x.has_z or not np.isfinite(np.asarray(x.coords)).all() for x in f.geometry):raise ValueError("Expected finite 2D LineStrings and unique positive Ids")
    frame=frames["main"]
    if not {"Id","Z_mGal","Method","LConf"}<=set(frame.columns) or frame.Id.isna().any() or not frame.Id.is_unique:
        raise ValueError("Missing or ambiguous source provenance fields")
    if frame.Z_mGal.notna().any() or any(str(v or "").casefold()!="unassigned" for v in frame.Method):
        raise ValueError("Manual, agent, reviewed, restored or already valued input is prohibited")
    ids={_positive_id(i):g for i,g in zip(frame.Id,frame.geometry)}
    if any(g is None or g.is_empty or not g.is_valid for g in ids.values()):raise ValueError("Invalid source geometry")
    rows=m.get("semantic_classifications") or []
    main=[r for r in rows if r.get("layer")=="main"]
    if len(main)!=len(ids) or set(ids)!={_positive_id(r["Id"]) for r in main}:
        raise ValueError("Report/main Id mismatch")
    # Validate exactly one original values row per main and review Id and no
    # approvals (including an agent-reviewed derivative). No values imported.
    vr=csv_rows(paths["values"],["layer","Id","candidate_index","source_fingerprint","approved","approved_value","Z_mGal","Z_method"])
    valid_rows=[r for r in rows if r.get("layer") in {"main","review"}]
    report_keys={(r["layer"],_positive_id(r["Id"])):r for r in valid_rows}
    if len(report_keys)!=len(valid_rows) or len({r.get("candidate_index") for r in valid_rows})!=len(valid_rows) or {i for layer,i in report_keys if layer=="review"}!=set(frames["review"].Id):raise ValueError("Report feature/candidate Id mismatch")
    csv_by={}
    for v in vr:
        if v["approved"].strip().casefold() not in {"false","0","no",""} or v["approved_value"].strip():
            raise ValueError("Review approvals in source CSV are prohibited")
        if v["Z_mGal"].strip() or v["Z_method"].strip().casefold() not in ({"unassigned"} if v["layer"]=="main" else {"","unassigned"}):
            raise ValueError("Nonautomatic value evidence in source CSV")
        key=(v["layer"],_positive_id(v["Id"]))
        if key in csv_by or key not in report_keys or v["source_fingerprint"]!=before.get(key[0]) or int(v["candidate_index"])!=int(report_keys[key]["candidate_index"]):
            raise ValueError("Values CSV exact source/Id mismatch")
        csv_by[key]=v
    if set(csv_by)!=set(report_keys):raise ValueError("Values CSV missing source features")
    gr=csv_rows(paths["gap"],["proposal_index","source_raster","unmasked_fingerprint","status","unmasked_path_index_a","unmasked_path_index_b","endpoint_a_px","endpoint_b_px","readings_json"])
    proposals=gap.get("proposals",[])
    if len(gr)!=len(proposals):raise ValueError("Gap CSV count mismatch")
    for j,(r,p) in enumerate(zip(gr,proposals)):
        if int(r["proposal_index"])!=j or r["source_raster"]!=Path(paths["raw"]).name or r["unmasked_fingerprint"]!=before["unmasked"] or r["status"]!=p["status"] or [int(r["unmasked_path_index_a"]),int(r["unmasked_path_index_b"])]!=p["path_indices"] or [json.loads(r["endpoint_a_px"]),json.loads(r["endpoint_b_px"])]!=p["endpoints"] or json.loads(r["readings_json"])!=p.get("readings",[]):
            raise ValueError("Gap CSV exact bound candidate mismatch")
    # Exact native pixel paths; no approximation of projected connector.
    tx,_op=_operation(target,CRS.from_user_input(m["crs"]));inv=~Affine(*m["transform"])
    def pixels(line):
        a=np.asarray(line.coords);xx,yy=(tx.transform(a[:,0],a[:,1],errcheck=True) if tx is not None else (a[:,0],a[:,1]));u,v=inv*(xx,yy)
        return LineString(np.c_[u-.5,v-.5])
    native_main={int(i):pixels(geom) for i,geom in zip(frame.Id,frame.geometry)}
    review_lines=[pixels(geom) for geom in frames["review"].geometry]
    return data,m,raw,frame,ids,csv_by,before,native_main,review_lines


def bridge_records(m,raw,ids,csv_by,native_main,review_lines):
    """Frozen optical/context gates; all actual bridges on a feature agree.
    No propagation or topology fill. Whole-path semantic/simple geometry
    gates reject explicitly non-contour or mixed/ambiguous classifications."""
    claims=collections.Counter(int(b["region_index"]) for r in m["semantic_classifications"] for b in r.get("text_bridges",[]))
    conflicts=[p.get("conflict_center") or (p.get("anchor") and [p["anchor"]["x"],p["anchor"]["y"]])
        for p in m.get("gap_ocr_review",{}).get("proposals",[]) if str(p.get("status","")).startswith("conflicting")]
    conflicts=[c for c in conflicts if c is not None]
    local=[]
    tesseract_unavailable=False
    review_tree=STRtree(review_lines)
    main_ids=list(native_main);main_lines=[native_main[i] for i in main_ids];main_tree=STRtree(main_lines)
    for r in m["semantic_classifications"]:
        if r.get("layer")!="main" or not r.get("accepted") or not r.get("provisional_label_evidence"):continue
        ident=_positive_id(r["Id"]);ev=r["provisional_label_evidence"]
        for b in r.get("text_bridges",[]):
            rid=int(b["region_index"])
            if not 0<=rid<len(m["text_regions"]):raise ValueError("Bridge region index out of bounds")
            region=m["text_regions"][rid];anchor=region["anchor"]
            rec={"Id":ident,"candidate_index":int(r["candidate_index"]),"region_index":rid,
                 "primary_raw_text":anchor.get("text"),"primary_confidence":anchor.get("confidence"),"primary_source":anchor.get("source"),
                 "anchor_xy":[anchor["x"],anchor["y"]],"endpoints":[b["start"],b["end"]],"strong_value":None,"draft_value":None,
                 "independent_tesseract_status":"not_attempted"}
            def stop(status,rec=rec):rec["status"]=status;local.append(rec)
            primary=token(anchor.get("text"))
            if not primary or float(anchor.get("confidence",0))<RAPID_MIN or anchor.get("source") not in AUTOMATIC_SOURCES:
                stop("primary_ocr_low_confidence_or_invalid");continue
            if primary["sign"]==1:stop("explicit_positive_conflict");continue
            if claims[rid]!=1 or region.get("glyph_count")!=3 or not region.get("removed_pixels") or r["class_name"]!="gravity_candidate":
                stop("nonunique_or_invalid_actual_bridge");continue
            if ev.get("sign_state")=="conflict" or ev.get("gap_ocr_conflicts") or any(math.dist(rec["anchor_xy"],c)<=20 for c in conflicts):
                stop("existing_gap_ocr_conflict");continue
            h=r.get("hydrographic_evidence") or {}
            if h.get("review_recommended") or float(h.get("coverage",0))>.02:
                stop("hydrographic_context_ambiguous");continue
            geom=ids[ident];reasons=set(r.get("reason",[]))
            if geom.geom_type!="LineString" or not geom.is_simple or "continuous_ink" not in reasons or reasons-BENIGN_REASONS:
                stop("whole_path_semantic_or_geometry_ambiguous");continue
            endpoints=np.asarray(rec["endpoints"],float)
            if endpoints.shape!=(2,2) or not np.isfinite(endpoints).all() or np.any(endpoints<0) or np.any(endpoints[:,0]>=raw.shape[1]) or np.any(endpoints[:,1]>=raw.shape[0]):stop("invalid_bridge_endpoints");continue
            connector=LineString(endpoints)
            if any(native_main[ident].distance(Point(p))>1+1e-7 for p in endpoints) or connector.distance(Point(rec["anchor_xy"]))>15:
                stop("bridge_not_bound_to_associated_main_geometry");continue
            if len(review_tree.query(connector,predicate="intersects")) or any(main_ids[int(k)]!=ident for k in main_tree.query(connector,predicate="intersects")):
                stop("connector_intersects_other_main_or_review");continue
            v,status=bound_reading(r,b,region,m.get("label_convention",{}))
            if v is None:stop(status);continue
            # Verify CSV still carries the report-level raw OCR, not edited
            # hypotheses. Multi-bridge rows are checked via all bound readings.
            csvrow=csv_by[("main",ident)]
            if len(r.get("text_bridges",[]))==1 and (csvrow.get("raw_text")!=anchor.get("text") or csvrow.get("candidate_source")!=anchor.get("source") or csvrow.get("region_index")!=str(rid)):
                stop("raw_csv_report_disagreement");continue
            ctx=context(raw,rec["endpoints"])
            if ctx is None or not ctx["ok"]:stop("raw_gap_arms_or_crossing_ambiguous");continue
            if tesseract_unavailable:
                reads=[]
                rec["independent_tesseract_status"]="unavailable"
            else:
                try:
                    reads=tess(ctx)
                except pytesseract.TesseractNotFoundError:
                    tesseract_unavailable=True
                    reads=[]
                    rec["independent_tesseract_status"]="unavailable"
                else:
                    rec["independent_tesseract_status"]="available"
            rec["independent_tesseract"]=reads
            agreed,status=agreement(primary,reads)
            if agreed is None:
                if status=="independent_ocr_abstain":
                    shapes=[detect_with_context(ctx["paper"],ctx["endpoints"],angle=a,margin=12,half=25) for a in (0,180)]
                    rec["alternative_glyph_geometry"]=shapes
                    good=any(g.get("raw_context") and g.get("digits") and g.get("reason") not in {"additional nearby glyph","digit intersects source-arm extent","dash too near source arm/endpoint"} for g in shapes)
                    if good:rec["draft_value"]=v
                    if rec["independent_tesseract_status"]=="unavailable":
                        stop("independent_ocr_unavailable_rapid_only_draft" if good else "independent_ocr_unavailable_no_rapid_only_draft")
                        continue
                stop(status);continue
            rec["independent_agreement"]=agreed
            sign=detect_with_context(ctx["paper"],ctx["endpoints"],angle=agreed["direction"],margin=12,half=25)
            rec["minus_evidence"]=sign
            if not sign.get("raw_context") or not sign.get("digits") or sign.get("reason") in {"additional nearby glyph","digit intersects source-arm extent","dash too near source arm/endpoint"}:
                stop("raw_glyph_context_ambiguous");continue
            vv,basis=physical_value(primary,agreed)
            if vv is None or not math.isclose(vv,v,abs_tol=1e-7):stop("physical_parser_disagreement");continue
            rec["strong_value"]=v;rec["draft_value"]=v;rec["value_basis"]=basis;stop("automatic_signed_value_hypothesis")
    return local


def aggregate(records):
    by=collections.defaultdict(list)
    for r in records:by[r["Id"]].append(r)
    out={}
    for ident,rr in by.items():
        def same(key,rr=rr):
            vals=[a[key] for a in rr]
            return vals[0] if all(v is not None and math.isclose(v,vals[0],abs_tol=1e-7) for v in vals) else None
        value=same("draft_value");strong=same("strong_value")
        out[ident]={"Id":ident,"value":value,"strong_value":strong,"tier":"independent_optical" if strong is not None else "rapid_draft_095" if value is not None else "abstain",
                    "confidence":min(float(r["primary_confidence"] or 0.) for r in rr),"bridge_count":len(rr),"statuses":[r["status"] for r in rr]}
    return out


def _wkb_by_id(frame):
    return dict(zip(frame.Id,frame.geometry.to_wkb()))


def apply_auto_values(*,main,report,raw,review,unmasked,values,gap,textmask,output,output_report,expected_raw_sha256,expected_report_sha256=None,confirm_current_series_calibration=False):
    """Explicit experimental automatic draft output. New file only."""
    if not confirm_current_series_calibration:raise ValueError("Explicit current-series calibration confirmation required")
    paths={"main": Path(main),"report": Path(report),"raw": Path(raw),"review": Path(review),"unmasked": Path(unmasked),"values": Path(values),"gap": Path(gap),"textmask": Path(textmask)}
    dest=Path(output);outrep=Path(output_report)
    if dest.suffix.casefold()!=".gpkg" or outrep.suffix.casefold()!=".json" or dest.resolve()==outrep.resolve():
        raise ValueError("Fresh GeoPackage and separate JSON report required")
    if any(p.resolve() in {dest.resolve(),outrep.resolve()} for p in paths.values()) or dest.exists() or outrep.exists() or any(Path(str(dest)+s).exists() for s in ("-wal","-shm","-journal")):
        raise FileExistsError("Output must be fresh, never overwrite input or existing files")
    cv2.setNumThreads(1)
    original,m,raw_pixels,frame,ids,csv_by,binding,native_main,review_lines=validate_sources(paths,expected_raw_sha256,expected_report_sha256)
    records=bridge_records(m,raw_pixels,ids,csv_by,native_main,review_lines);features=aggregate(records)
    assigned={i:f for i,f in features.items() if f["value"] is not None}
    # No topology propagation: pilot's two-sided route accepted zero in
    # development. Strong optical tier is reported separately from drafts.
    if snapshot(paths)!=binding:raise ValueError("Source changed during inference; output withheld")
    out=frame.copy();out["Z_mGal"]=out["Z_mGal"].astype(float);out["LConf"]=out["LConf"].astype(float)
    for i,f in assigned.items():
        ix=out.index[out.Id==i][0];out.at[ix,"Z_mGal"]=f["value"];out.at[ix,"Method"]=METHOD;out.at[ix,"LConf"]=f["confidence"]
    dest.parent.mkdir(parents=True,exist_ok=True);outrep.parent.mkdir(parents=True,exist_ok=True)
    # Stage and verify exact geometry, identifiers, nonvalue attributes and
    # assigned values before publication. No source modification permitted.
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged=Path(tmp)/"candidate.gpkg";out.to_file(staged,driver="GPKG",layer="contours",index=False)
        got=gpd.read_file(staged)
        if got.crs!=frame.crs or list(got.Id)!=list(frame.Id) or _wkb_by_id(got)!=_wkb_by_id(frame):
            raise ValueError("Output geometry/Id/CRS changed; withheld")
        if dict(zip(got.loc[got.Z_mGal.notna(),"Id"],got.loc[got.Z_mGal.notna(),"Z_mGal"]))!={i:f["value"] for i,f in assigned.items()}:
            raise ValueError("Output numeric assignments differ from source-bound inference")
        if not got.Method.equals(out.Method) or not np.array_equal(got.LConf.to_numpy(),out.LConf.to_numpy(),equal_nan=True):
            raise ValueError("Output method/confidence provenance changed")
        for col in frame.columns:
            if col not in ("Z_mGal","Method","LConf",frame.geometry.name) and not frame[col].equals(got[col]):
                raise ValueError("Output nonvalue attribute changed")
        if snapshot(paths)!=binding:raise ValueError("Source changed during output staging")
        fp=layer_fingerprint(staged);new=copy.deepcopy(original);nr=new["maps"][0]
        nr["output"]=str(dest);nr["output_requested"]=str(dest)
        nr["source_fingerprints"]["main"]=fp
        nr["source_values_review_csv"]=nr.get("values_review_csv")
        nr["values_review_csv"]=None
        nr["label_convention"]={**nr.get("label_convention",{}),"units":"mGal","ocr_engine":"rapid","implicit_decimal_places":1,"unsigned_sign":-1,"step":.5,"scale":1.0,"range":None,"zero_is_real":True,"provenance":CONFIG["provenance"]}
        nr["labeled_count"]=len(assigned);nr["unlabeled_count"]=len(frame)-len(assigned);nr["label_methods"]=dict(collections.Counter(got.Method))
        nr["label_reasons"]={"auto_ocr_draft":len(assigned),"unassigned":len(frame)-len(assigned)}
        for rr in nr["semantic_classifications"]:
            if rr["layer"]=="main" and rr["Id"] in assigned:
                f=assigned[rr["Id"]];rr["final_label_assignment"]={"value":f["value"],"confidence":f["confidence"],"source":METHOD,"reason":f["tier"]}
        nr["automatic_value_draft"]={"experimental":True,"scientific_certification":False,
            "method":METHOD,"calibration":CONFIG.copy(),"source_bindings":binding,
            "source_paths":{k:str(v) for k,v in paths.items()},"output_fingerprint":fp,
            "raw_identity_basis":"separately supplied exact sha256, filename and native dimensions verified",
            "policy":{"rapid_min":RAPID_MIN,"independent_tesseract_min":TESS_MIN,"draft_on_independent_ocr_abstention_or_unavailability_only":True,"unavailability_is_not_independent_confirmation":True,"no_reference":True,"no_topology_or_gap_fill":True},
            "tier_counts":dict(collections.Counter(f["tier"] for f in assigned.values())),
            "independent_tesseract_status_counts":dict(collections.Counter(r.get("independent_tesseract_status","not_attempted") for r in records)),
            "feature_records":list(features.values()),"bridge_records":records,
            "note":"Confidence is existing RapidOCR score, not calibrated value accuracy. Draft may contain incorrect assignments. Tesseract unavailability is recorded and never represented as independent confirmation. Original geometry, review and unmasked layers unchanged; source report/CSV remain original evidence."}
        # Fingerprint binds GeoPackage bytes and file length, not basename.
        with tempfile.TemporaryDirectory(dir=outrep.parent) as rep_tmp:
            tmprep=Path(rep_tmp)/"report.json"
            tmprep.write_text(json.dumps(new,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
            # Each file is fully staged, and hard-link publication refuses
            # overwrite including concurrent invocation. Roll back new vector
            # if report publication fails.
            os.link(staged,dest)
            try:
                if layer_fingerprint(dest)!=fp:raise ValueError("Output fingerprint mismatch")
                os.link(tmprep,outrep)
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
    return nr


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("main","report","raw","review","unmasked","values","gap","textmask","output","output-report"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--expected-raw-sha256",required=True)
    p.add_argument("--expected-report-sha256",help="Optional independently recorded original report digest")
    p.add_argument("--confirm-current-series-calibration",action="store_true",help="Explicit opt-in: owner-confirmed current 25 sheets only; negative nonzero, decimal1, step .5 mGal, true zero")
    a=p.parse_args()
    res=apply_auto_values(**vars(a));print(f"Experimental auto OCR draft: {res['labeled_count']} of {res['labeled_count']+res['unlabeled_count']} features; {a.output}")

if __name__=="__main__":main()
