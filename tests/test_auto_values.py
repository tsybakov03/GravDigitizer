"""Experimental auto draft values regression tests (no external/reference input)."""
import csv
import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from shapely.geometry import LineString

from gravdigitizer import auto_values as av
from gravdigitizer.apply_values import layer_fingerprint


def reading(text,confidence=.9,direction=0,alpha=False):
    return {"token":av.token(text),"confidence":confidence,"direction":direction,"alphabetic_conflict":alpha}


def test_physical_calibration_and_zero_not_missing():
    assert av.physical_raw("000")[0]==0.
    assert av.physical_raw("345")[0]==-34.5
    assert av.physical_raw("-345")[0]==-34.5
    assert av.physical_raw("-34.5")[0]==-34.5
    assert av.physical_raw("+345")[0] is None
    assert av.physical_raw("+000")[0] is None
    assert av.physical_raw("346")[0] is None
    assert av.physical_raw("005")[0]==-.5
    assert av.physical_raw("995")[0]==-99.5  # no guessed range
    assert av.token("0") is None  # fixed three-glyph gate, not false zero


def test_independent_reader_vetoes_conflict():
    p=av.token("385")
    assert av.agreement(p,[reading("385",.79)])[1]=="independent_ocr_abstain"
    assert av.agreement(p,[reading("390")])[1]=="independent_ocr_magnitude_conflict"
    assert av.agreement(p,[reading("385",direction=0),reading("385",direction=180)])[1]=="independent_orientation_ambiguous"
    assert av.agreement(p,[reading("385",alpha=True)])[1]=="independent_ocr_alphabetic_conflict"
    assert av.agreement(p,[reading("+385")])[1]=="explicit_positive_conflict"
    assert av.agreement(p,[reading("3.85")])[1]=="independent_ocr_magnitude_conflict"


def test_raw_gap_crossing():
    raw=np.full((100,180),255,np.uint8);raw[50,10:50]=0;raw[50,130:170]=0
    assert av.context(raw,[(49,50),(130,50)])["ok"]
    raw[20:81,90]=0
    assert not av.context(raw,[(49,50),(130,50)])["ok"]


def fixture(tmp_path,text="345"):
    paths={k:tmp_path/v for k,v in {"main": "main.gpkg","review": "review.gpkg","unmasked": "unmasked.gpkg","report": "main.report.json","raw": "raw.tif","textmask": "mask.png","values": "values.csv","gap": "gap.csv","output": "draft.gpkg","output_report": "draft.json"}.items()}
    line=LineString([(0,50),(49,50),(130,50),(179,50)])
    alt=LineString([(0,65),(179,65)])
    frame=gpd.GeoDataFrame({"Id":[1,2],"Z_mGal":[float("nan"),float("nan")],"Method":["unassigned","unassigned"],"LConf":[0.,0.],"Other":["keep","keep2"],"geometry":[line,alt]},crs="EPSG:28420")
    frame.to_file(paths["main"],driver="GPKG")
    review=frame.iloc[1:].copy();review["Method"]="semantic_review";review.to_file(paths["review"],driver="GPKG")
    unmasked=frame.copy();unmasked["Method"]="unmasked_audit";unmasked.to_file(paths["unmasked"],driver="GPKG")
    raw=np.full((100,180),255,np.uint8);raw[50,10:50]=0;raw[50,130:170]=0
    raw[46:49,70:75]=0
    mask=np.zeros(raw.shape,np.uint8);mask[46:49,70:75]=255
    Image.fromarray(mask).save(paths["textmask"])
    transform=from_origin(-.5,100.5,1,1)
    with rasterio.open(paths["raw"],"w",driver="GTiff",height=100,width=180,count=1,dtype="uint8",crs="EPSG:28420",transform=transform) as ds:ds.write(raw,1)
    fp={k:layer_fingerprint(paths[k]) for k in ("main","review","unmasked")}
    anchor={"text":text,"confidence":.99,"source":"rapid_ocr_review","x":90,"y":50}
    bridge={"region_index":0,"start":[49,50],"end":[130,50]}
    ev={"text":text,"sign_state":"unknown","readings":[{"region_index":0,"text":text,"source":"rapid_ocr_review"}]}
    row={"layer":"main","Id":1,"candidate_index":0,"accepted":True,"provisional_label_evidence":ev,"text_bridges":[bridge],"class_name":"gravity_candidate","reason":["continuous_ink","curved_shape"],"hydrographic_evidence":{}}
    m={"status":"completed","input":"raw.tif","width":180,"height":100,"rectified":False,"resampled":False,"georef_approximate":False,"working_pixel_coordinates":True,"coordinate_space":"world","crs":"EPSG:28420","output_crs":"EPSG:28420","transform":list(transform)[:6],"output":"main.gpkg","semantic_review_layer":"review.gpkg","unmasked_audit_layer":"unmasked.gpkg","text_mask":"mask.png","text_mask_removed_pixels":15,"values_review_csv":"values.csv","labeled_count":0,"source_fingerprints":{"main":fp["main"],"review":fp["review"]},"gap_ocr_review":{"status":"completed","unmasked_fingerprint":fp["unmasked"],"proposals":[],"csv":"gap.csv"},"text_regions":[{"anchor":anchor,"bbox":[65,42,110,58],"glyph_count":3,"removed_pixels":15}],"semantic_classifications":[row,{"layer":"main","Id":2,"candidate_index":1},{"layer":"review","Id":2,"candidate_index":2}],"label_convention":{}}
    paths["report"].write_text(json.dumps({"maps":[m]}))
    keys=["layer","Id","candidate_index","source_fingerprint","approved","approved_value","Z_mGal","Z_method","raw_text","candidate_source","region_index"]
    with paths["values"].open("w",newline="") as s:
        w=csv.DictWriter(s,fieldnames=keys);w.writeheader()
        w.writerow({"layer": "main","Id": 1,"candidate_index": 0,"source_fingerprint": fp["main"],"approved": "False","Z_method": "unassigned","raw_text": text,"candidate_source": "rapid_ocr_review","region_index": 0})
        w.writerow({"layer": "main","Id": 2,"candidate_index": 1,"source_fingerprint": fp["main"],"approved": "False","Z_method": "unassigned"})
        w.writerow({"layer": "review","Id": 2,"candidate_index": 2,"source_fingerprint": fp["review"],"approved": "False"})
    paths["gap"].write_text("proposal_index,source_raster,unmasked_fingerprint,status,unmasked_path_index_a,unmasked_path_index_b,endpoint_a_px,endpoint_b_px,readings_json\n")
    return paths,m


def kwargs(paths):
    return dict(paths,expected_raw_sha256=av.sha256_file(paths["raw"]),confirm_current_series_calibration=True)


def mock_optical(monkeypatch,text=None):
    if text is None:monkeypatch.setattr(av,"tess",lambda ctx:[])
    else:monkeypatch.setattr(av,"tess",lambda ctx:[reading(text)])
    monkeypatch.setattr(av,"detect_with_context",lambda *a,**kw:{"raw_context":True,"digits":[1,2,3],"reason":"evidence"})


def edit_report(paths,m):
    paths["report"].write_text(json.dumps({"maps":[m]}))


def test_draft_zero_exact_geometry_and_method(tmp_path,monkeypatch):
    paths,_m=fixture(tmp_path,"000");mock_optical(monkeypatch)
    a=av.apply_auto_values(**kwargs(paths))
    assert a["labeled_count"]==1 and a["automatic_value_draft"]["tier_counts"]=={"rapid_draft_095":1}
    src=gpd.read_file(paths["main"]);out=gpd.read_file(paths["output"])
    assert av._wkb_by_id(src)==av._wkb_by_id(out) and list(src.Id)==list(out.Id)
    assert src.Z_mGal.isna().all() and out.Z_mGal.iloc[0]==0. and np.isnan(out.Z_mGal.iloc[1])
    assert out.Method.tolist()==["auto_ocr_draft","unassigned"] and a["label_convention"]["range"] is None
    assert a["source_fingerprints"]["main"]==layer_fingerprint(paths["output"])
    with pytest.raises(FileExistsError):av.apply_auto_values(**kwargs(paths))


@pytest.mark.parametrize("reason",["hydro","profile","mixed","conflict","plus","crossing"])
def test_abstain_untrusted_geometry_or_text(tmp_path,monkeypatch,reason):
    paths,m=fixture(tmp_path,"+345" if reason=="plus" else "345");mock_optical(monkeypatch)
    row=m["semantic_classifications"][0]
    if reason=="hydro":row["hydrographic_evidence"]={"coverage":.03}
    if reason=="profile":row["class_name"]="profile"
    if reason=="mixed":row["reason"].append("profile_like")
    if reason=="conflict":row["provisional_label_evidence"]["readings"].append({"region_index":0,"text":"350","source":"rapid_ocr_review"})
    if reason=="crossing":
        raw=np.asarray(Image.open(paths["raw"])).copy();raw[20:81,90]=0
        with rasterio.open(paths["raw"],"r+") as ds:ds.write(raw,1)
    edit_report(paths,m)
    assert av.apply_auto_values(**kwargs(paths))["labeled_count"]==0


def test_strong_tier_and_no_draft_on_disagreement(tmp_path,monkeypatch):
    paths,_m=fixture(tmp_path);mock_optical(monkeypatch,"350")
    res=av.apply_auto_values(**kwargs(paths));assert res["labeled_count"]==0
    paths["output"].unlink();paths["output_report"].unlink()
    mock_optical(monkeypatch,"345")
    res=av.apply_auto_values(**kwargs(paths));assert res["automatic_value_draft"]["tier_counts"]=={"independent_optical":1}


def test_missing_tesseract_is_explicit_and_uses_rapid_only_tier(tmp_path,monkeypatch):
    paths,_m=fixture(tmp_path);mock_optical(monkeypatch)

    def missing_tesseract(_ctx):
        raise av.pytesseract.TesseractNotFoundError

    monkeypatch.setattr(av,"tess",missing_tesseract)
    res=av.apply_auto_values(**kwargs(paths))
    draft=res["automatic_value_draft"]
    assert draft["tier_counts"]=={"rapid_draft_095":1}
    assert draft["independent_tesseract_status_counts"]=={"unavailable":1}
    assert draft["bridge_records"][0]["independent_tesseract_status"]=="unavailable"
    assert draft["bridge_records"][0]["status"]=="independent_ocr_unavailable_rapid_only_draft"
    assert draft["policy"]["unavailability_is_not_independent_confirmation"] is True


def test_unexpected_tesseract_errors_still_abort(tmp_path,monkeypatch):
    paths,_m=fixture(tmp_path);mock_optical(monkeypatch)

    def broken_tesseract(_ctx):
        raise RuntimeError("OCR process failed")

    monkeypatch.setattr(av,"tess",broken_tesseract)
    with pytest.raises(RuntimeError,match="OCR process failed"):
        av.apply_auto_values(**kwargs(paths))
    assert not paths["output"].exists()


def test_source_and_raw_fingerprint_and_approval_veto(tmp_path,monkeypatch):
    paths,m=fixture(tmp_path);mock_optical(monkeypatch)
    bad=kwargs(paths);bad["expected_raw_sha256"]="0"*64
    with pytest.raises(ValueError,match="Raw raster hash"):av.apply_auto_values(**bad)
    m["source_fingerprints"]["main"]="stale";edit_report(paths,m)
    with pytest.raises(ValueError,match="Stale main"):av.apply_auto_values(**kwargs(paths))
    m["source_fingerprints"]["main"]=layer_fingerprint(paths["main"]);edit_report(paths,m)
    paths["values"].write_text(paths["values"].read_text().replace("False","True",1))
    with pytest.raises(ValueError,match="approvals"):av.apply_auto_values(**kwargs(paths))


def test_reject_manual_value_even_if_fingerprint_matches(tmp_path,monkeypatch):
    paths,m=fixture(tmp_path);mock_optical(monkeypatch)
    f=gpd.read_file(paths["main"]);f.loc[0,"Method"]="manual_review";f.loc[0,"Z_mGal"]=-33.
    f.to_file(paths["main"],driver="GPKG")
    m["source_fingerprints"]["main"]=layer_fingerprint(paths["main"]);edit_report(paths,m)
    with pytest.raises(ValueError,match="Manual"):av.apply_auto_values(**kwargs(paths))


def test_high_confidence_unparseable_read_is_conflict():
    p=av.token("385")
    assert av.agreement(p,[{"text":"3855","token":None,"confidence":.97,"direction":0,"alphabetic_conflict":False}])[1]=="independent_ocr_unparseable_conflict"


def test_mask_digest_and_association(tmp_path,monkeypatch):
    paths,m=fixture(tmp_path);mock_optical(monkeypatch)
    mask=np.asarray(Image.open(paths["textmask"])).copy();mask[45,60]=255;Image.fromarray(mask).save(paths["textmask"])
    with pytest.raises(ValueError,match="Textmask pixels"):av.apply_auto_values(**kwargs(paths))
    mask[45,60]=0;Image.fromarray(mask).save(paths["textmask"])
    m["semantic_classifications"][0]["text_bridges"][0]["start"]=[49,54];edit_report(paths,m)
    assert av.apply_auto_values(**kwargs(paths))["labeled_count"]==0


def test_prior_explicit_positive_or_contradictory_value(tmp_path,monkeypatch):
    paths,m=fixture(tmp_path);mock_optical(monkeypatch)
    m["label_convention"]={"unsigned_sign":1,"implicit_decimal_places":1}
    edit_report(paths,m)
    assert av.apply_auto_values(**kwargs(paths))["labeled_count"]==0
    paths["output"].unlink();paths["output_report"].unlink()
    m["label_convention"]={"unsigned_sign":-1,"implicit_decimal_places":1}
    ev=m["semantic_classifications"][0]["provisional_label_evidence"];ev["value"]=35.5
    edit_report(paths,m)
    assert av.apply_auto_values(**kwargs(paths))["labeled_count"]==0


def test_expected_report_hash_and_georef(tmp_path,monkeypatch):
    paths,m=fixture(tmp_path);mock_optical(monkeypatch)
    with pytest.raises(ValueError,match="report hash mismatch"):av.apply_auto_values(**kwargs(paths),expected_report_sha256="0"*64)
    m["transform"][2]+=1;edit_report(paths,m)
    with pytest.raises(ValueError,match="Native georeference"):av.apply_auto_values(**kwargs(paths))
