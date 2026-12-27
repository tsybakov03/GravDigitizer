"""Profile review is interval-only and source-bound; no reference input."""
import json

import cv2
import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString

from gravdigitizer._profile_detector import detect, overlap
from gravdigitizer.apply_values import layer_fingerprint
from gravdigitizer.profile_review import profile_review, union_intervals
from gravdigitizer.restore_gaps import file_hash


def sample(stations=True,random=False):
    a=np.zeros((700,700),np.uint8)
    cv2.line(a,(220,20),(222,680),1,1)
    if stations:
        ys=[45,111,177,243,309,375,441,507,573,639] if not random else [45,68,171,250,255,339,421,475,608,659]
        for y in ys:cv2.circle(a,(round(220+2*(y-20)/660),y),4,1,-1)
    cv2.line(a,(250,5),(250,695),1,3)
    for y in [95,210,356,518]:
        cv2.ellipse(a,(210,y),(185,45),12,5,170,1,2)
    return a.astype(bool)


def test_periodic_survey_vs_parallel():
    profiles,_=detect(sample())
    assert profiles
    p=min(profiles,key=lambda p:abs(p.start[0]-220))
    assert abs(p.spacing-66)<2 and len(p.points)>=5
    main=LineString([(220,95),(220.4,400),(221.6,520),(290,590)])
    assert overlap(main,profiles)
    assert not overlap(LineString([(250,10),(250,690)]),profiles)
    assert not overlap(LineString([(100,300),(450,300)]),profiles)


def test_no_stations_and_irregular_dots():
    assert not detect(sample(False))[0]
    assert not detect(sample(True,True))[0]


def test_crossing_grid_not_station_dots():
    a=np.zeros((700,700),np.uint8)
    cv2.line(a,(220,20),(220,680),1,1)
    for y in range(45,660,66):cv2.line(a,(10,y),(690,y),1,2)
    assert not detect(a.astype(bool))[0]


def test_union_duplicate_runs_no_double_count_or_gap_fill():
    def run(a,b,i):return {"start_arclength_px":a,"end_arclength_px":b,"profile":i}
    intervals,total,fraction=union_intervals([run(10,30,1),run(10,30,2),run(20,40,3),run(50,60,1)],100)
    assert total==40 and fraction==.4
    assert intervals==[
      {"start_arclength_px":10.,"end_arclength_px":40.,"profiles":[1,2,3],"length_px":30.},
      {"start_arclength_px":50.,"end_arclength_px":60.,"profiles":[1],"length_px":10.},
    ]
    with pytest.raises(ValueError):union_intervals([run(0,101,0)],100)
    with pytest.raises(ValueError):union_intervals([run(100.00000001,100.00000002,0)],100)


def fixture(tmp_path):
    raw=tmp_path/"source.tif";main=tmp_path/"main.gpkg";report=tmp_path/"main.report.json";output=tmp_path/"profile.json"
    # Exact pixel-center mapping: x=col, y=700-row.
    affine=from_origin(-.5,700.5,1,1)
    image=np.where(sample(),0,255).astype(np.uint8)
    with rasterio.open(raw,"w",driver="GTiff",height=700,width=700,count=1,dtype="uint8",crs="EPSG:28420",transform=affine) as ds:ds.write(image,1)
    def world(points):return LineString([affine*(x+.5,y+.5) for x,y in points])
    frame=gpd.GeoDataFrame({"Id":[1,2,3],"Z_mGal":[float("nan")]*3,"Method":["unassigned"]*3,"other":[10,20,30],"geometry":[world([(220,95),(220.4,400),(221.6,520),(290,590)]),world([(250,10),(250,690)]),world([(100,300),(450,300)])]},crs="EPSG:28420")
    frame.to_file(main,driver="GPKG")
    m={"status":"completed","input":raw.name,"output":main.name,"width":700,"height":700,"crs":"EPSG:28420","output_crs":"EPSG:28420","transform":list(affine)[:6],"rectified":False,"resampled":False,"georef_approximate":False,"working_pixel_coordinates":True,"coordinate_space":"world","source_fingerprints":{"main":layer_fingerprint(main)},"semantic_classifications":[{"layer":"main","Id":i} for i in [1,2,3]],"labeled_count":0}
    report.write_text(json.dumps({"maps":[m]}))
    return {"main":main,"report":report,"raw":raw,"output":output,"expected_raw_sha256":file_hash(raw),"expected_report_sha256":file_hash(report)},m


def update_report(kwargs,m):
    kwargs["report"].write_text(json.dumps({"maps":[m]}))
    kwargs["expected_report_sha256"]=file_hash(kwargs["report"])


def test_source_bound_audit_read_only(tmp_path):
    kwargs,_=fixture(tmp_path)
    before={n:file_hash(kwargs[n]) for n in ("main","report","raw")}
    result=profile_review(**kwargs)
    assert result["review_only"] and result["input_feature_count"]==3
    assert [f["Id"] for f in result["flagged_features"]]==[1]
    row=result["flagged_features"][0]
    assert 0<row["unique_coverage_fraction"]<1 and row["existing_value_mgal"] is None
    assert all(file_hash(kwargs[n])==h for n,h in before.items())
    assert gpd.read_file(kwargs["main"]).Z_mGal.isna().all()
    assert json.loads(kwargs["output"].read_text())["status"]=="completed"
    with pytest.raises(FileExistsError):profile_review(**kwargs)


def test_stale_report_raw_and_vector(tmp_path):
    kwargs,m=fixture(tmp_path)
    invalid={**kwargs,"expected_report_sha256":"0"*64}
    with pytest.raises(ValueError,match="report SHA"):profile_review(**invalid)
    invalid={**kwargs,"expected_raw_sha256":"0"*64}
    with pytest.raises(ValueError,match="Raw or report SHA"):profile_review(**invalid)
    m["source_fingerprints"]["main"]="stale";update_report(kwargs,m)
    with pytest.raises(ValueError,match="Stale main"):profile_review(**kwargs)
    assert not kwargs["output"].exists()


@pytest.mark.parametrize("bad",["crs","affine","rectified","approximate"])
def test_native_crs_and_affine_required(tmp_path,bad):
    kwargs,m=fixture(tmp_path)
    if bad=="crs":m["crs"]="EPSG:4326"
    elif bad=="affine":m["transform"][2]+=1
    elif bad=="rectified":m["rectified"]=True
    else:m["georef_approximate"]=True
    update_report(kwargs,m)
    with pytest.raises(ValueError):profile_review(**kwargs)
    assert not kwargs["output"].exists()


def test_no_manual_copied_value(tmp_path):
    kwargs,m=fixture(tmp_path)
    f=gpd.read_file(kwargs["main"]);f.loc[0,"Method"]="manual_review";f.loc[0,"Z_mGal"]=-40.;f.to_file(kwargs["main"],driver="GPKG")
    m["source_fingerprints"]["main"]=layer_fingerprint(kwargs["main"]);m["labeled_count"]=1;update_report(kwargs,m)
    with pytest.raises(ValueError,match="original all-null automatic"):profile_review(**kwargs)


def test_exact_auto_draft_binding_and_existing_value_preserved(tmp_path):
    kwargs,m=fixture(tmp_path)
    f=gpd.read_file(kwargs["main"])
    f.loc[0,"Method"]="auto_ocr_draft";f.loc[0,"Z_mGal"]=-40.
    f.to_file(kwargs["main"],driver="GPKG")
    fp=layer_fingerprint(kwargs["main"])
    m["source_fingerprints"]["main"]=fp;m["labeled_count"]=1
    m["automatic_value_draft"]={"experimental":True,"scientific_certification":False,"method":"auto_ocr_draft","output_fingerprint":fp,
        "source_bindings":{**{k:"sha256:"+"a"*64 for k in ("main","report","review","unmasked","values","gap","textmask")},"raw":"sha256:"+file_hash(kwargs["raw"]),"raster_sidecars":{}},
        "feature_records":[{"Id":1,"value":-40.,"tier":"rapid_draft_095"}]}
    update_report(kwargs,m)
    result=profile_review(**kwargs)
    assert result["flagged_features"][0]["existing_value_mgal"]==-40.
    assert gpd.read_file(kwargs["main"]).Z_mGal.iloc[0]==-40.
    kwargs["output"].unlink()
    m["automatic_value_draft"]["source_bindings"]["raw"]="sha256:"+"0"*64
    update_report(kwargs,m)
    with pytest.raises(ValueError,match="historical|binding"):profile_review(**kwargs)


def test_output_cannot_be_raster_sidecar_or_dangling_symlink(tmp_path):
    kwargs,_=fixture(tmp_path)
    for name in ("source.json","source.tif.profile.json"):
        with pytest.raises(ValueError,match="sidecar"):profile_review(**{**kwargs,"output":tmp_path/name})
    kwargs["output"].symlink_to(tmp_path/"missing")
    with pytest.raises(FileExistsError):profile_review(**kwargs)


def test_external_report_never_dereferences_untrusted_path(tmp_path):
    kwargs,m=fixture(tmp_path)
    m["georef_source"]="explicit_gcps";m["gcp_input_count"]=4;m["gcp_input_source"]="/not/an/authorized/file.csv"
    update_report(kwargs,m)
    with pytest.raises(ValueError,match="Explicit saved GCP"):profile_review(**kwargs)
