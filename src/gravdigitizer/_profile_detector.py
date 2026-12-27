"""Experimental survey-profile detector for native scanned maps.

Long near-linear ink plus compact repeated station blobs at a regular cadence.
No reference, manual labels or value assignment. Geometry masks are review-only
supported intervals between station points; no extrapolation.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

# Predeclared general native-pixel gates; tune only on approved development
# sheets, never from sheet22 evaluation or independent holdouts.
POLICY={
 "opening_radii":[2,3,4],
 "blob_area":[8,200],"blob_min_side":3,"blob_max_aspect":1.7,"blob_min_fill":.55,
 "hough_min_length_fraction":.04,"hough_min_length_px":140,
 "hough_vote_threshold":100,"hough_max_gap_px":16,"hough_max_candidates":1000,
 "dot_line_distance_px":3.0,"min_dot_count":5,"period_px":[20,180],
 "period_relative_tolerance":.06,"period_absolute_tolerance_px":2.,
 "max_missed_multiple":3,"min_direct_intervals":3,"min_cadence_fraction":.80,
 "min_ink_fraction":.80,"line_corridor_px":2,"max_median_line_width_px":3.5,
 "min_dot_to_line_width_ratio":1.6,"min_supported_span_periods":4,
 "max_angle_diff_deg":10,"path_distance_px":3,"path_sample_px":2,
 "min_overlap_run_px":80,"min_overlap_run_periods":2,
}

@dataclass(frozen=True)
class Profile:
    start:tuple[float,float]
    end:tuple[float,float]
    axis:tuple[float,float]
    spacing:float
    points:tuple[tuple[float,float],...]
    dot_diameters:tuple[float,...]
    cadence_fraction:float
    ink_fraction:float
    line_width:float
    score:float


def compact_blobs(ink):
    """Opening removes narrow connecting line while retaining station dots.
    Multiple opening scales are merged by center, retaining larger component
    only; counting a blob at multiple scales must not inflate evidence."""
    src=np.ascontiguousarray(ink,dtype=np.uint8)
    blobs=[]
    for radius in POLICY["opening_radii"]:
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
        opened=cv2.morphologyEx(src,cv2.MORPH_OPEN,kernel)
        _,_,stats,cents=cv2.connectedComponentsWithStats(opened,8)
        for (x,y,w,h,area),center in zip(stats[1:],cents[1:]):
            if not POLICY["blob_area"][0]<=area<=POLICY["blob_area"][1] or min(w,h)<POLICY["blob_min_side"]:continue
            if max(w,h)/min(w,h)>POLICY["blob_max_aspect"] or area/(w*h)<POLICY["blob_min_fill"]:continue
            blobs.append((float(center[0]),float(center[1]),float(2*math.sqrt(area/math.pi)),int(area)))
    blobs.sort(key=lambda b:b[3],reverse=True)
    # Bucket prevents quadratic cost from thousands of components.
    kept=[];grid=defaultdict(list)
    for b in blobs:
        k=(int(b[0]//4),int(b[1]//4));neighbors=[kept[i] for x in range(k[0]-1,k[0]+2) for y in range(k[1]-1,k[1]+2) for i in grid[x,y]]
        if any(math.dist(b[:2],a[:2])<=3 for a in neighbors):continue
        grid[k].append(len(kept));kept.append(b)
    return np.asarray(kept,float).reshape((-1,4))


def transverse_arm(ink,center,axis,diameter):
    """Veto an apparent compact blob when any sustained non-profile arm
    continues beyond the dot. Crosses and grid intersections can survive
    morphology opening, but have extra radial arms; true isolated station
    dots have only the two longitudinal line arms."""
    origin=np.asarray(center);axis=np.asarray(axis);normal=np.array([-axis[1],axis[0]])
    distances=np.arange(max(4.,diameter/2+2),max(4.,diameter/2+2)+8.)
    for sign in (-1,1):
        for deg in (-60,-30,0,30,60):
            a=math.radians(deg);direction=sign*(normal*math.cos(a)+axis*math.sin(a))
            lateral=np.array([-direction[1],direction[0]])
            q=np.rint(origin+distances[:,None,None]*direction+np.arange(-1,2)[None,:,None]*lateral).astype(int)
            valid=(q[:,:,0]>=0)&(q[:,:,0]<ink.shape[1])&(q[:,:,1]>=0)&(q[:,:,1]<ink.shape[0])
            hits=np.zeros(valid.shape,bool);hits[valid]=ink[q[:,:,1][valid],q[:,:,0][valid]]
            if np.mean(hits.any(1))>=.75:return True
    return False


def _periodic_runs(t):
    """Find a contiguous station subsequence whose gaps match one period or
    missed-station multiples. Require independent direct gaps; no harmonics
    from just spread-out endpoints."""
    if len(t)<POLICY["min_dot_count"]:return []
    gaps=np.diff(t);lo,hi=POLICY["period_px"]
    # Candidate periods generated only from observed adjacent station gaps.
    candidates=np.unique(np.round([g/k for g in gaps for k in range(1,POLICY["max_missed_multiple"]+1) if lo<=g/k<=hi],1))
    found=[]
    for period in candidates:
        tol=max(POLICY["period_absolute_tolerance_px"],POLICY["period_relative_tolerance"]*period)
        ratios=np.rint(gaps/period).astype(int)
        good=(ratios>=1)&(ratios<=POLICY["max_missed_multiple"])&(abs(gaps-ratios*period)<=tol)
        idx=np.flatnonzero(np.diff(np.r_[False,good,False].astype(np.int8)))
        for start,end in zip(idx[::2],idx[1::2]):
            if end-start+1<POLICY["min_dot_count"] or int(np.sum(ratios[start:end]==1))<POLICY["min_direct_intervals"]:continue
            q=t[start:end+1];multiples=np.r_[0,np.cumsum(ratios[start:end])]
            # Least squares refinement, independent of geometry fit.
            fit=np.polyfit(multiples,q,1);period2=float(fit[0]);res=np.abs(q-np.polyval(fit,multiples))
            if not lo<=period2<=hi or np.mean(res<=tol)<POLICY["min_cadence_fraction"]:continue
            if q[-1]-q[0]<POLICY["min_supported_span_periods"]*period2:continue
            found.append((start,end+1,period2,float(np.mean(res<=tol)),int(np.sum(ratios[start:end]==1))))
    found.sort(key=lambda x:(-(x[1]-x[0]),-x[4],-x[3],x[0],x[2]))
    return found[:1]


def _line_support(ink,origin,axis,t0,t1,station_t,diameters):
    normal=np.array([-axis[1],axis[0]])
    t=np.arange(t0,t1+1,1.);p=origin+t[:,None]*axis
    offsets=np.arange(-7,8)
    q=np.round(p[:,None,:]+offsets[None,:,None]*normal).astype(int)
    valid=(q[:,:,0]>=0)&(q[:,:,0]<ink.shape[1])&(q[:,:,1]>=0)&(q[:,:,1]<ink.shape[0])
    a=np.zeros(valid.shape,bool);a[valid]=ink[q[:,:,1][valid],q[:,:,0][valid]]
    core=(abs(offsets)<=POLICY["line_corridor_px"])
    occupied=a[:,core].any(1);coverage=float(occupied.mean())
    # Width away from dot centers only, select contiguous transverse run
    # intersecting the center corridor, not nearby unrelated contour ink.
    station_clear=np.ones(len(t),bool)
    for center,diam in zip(station_t,diameters):station_clear &= abs(t-center)>max(6.,diam)
    widths=[]
    for row in a[station_clear&occupied]:
        change=np.flatnonzero(np.diff(np.r_[False,row,False].astype(np.int8)))
        valid_runs=[b-a for a,b in zip(change[::2],change[1::2]) if b>5 and a<10]
        if valid_runs:widths.append(min(valid_runs))
    if not widths:return coverage,float("inf")
    return coverage,float(np.median(widths))


def detect(ink):
    cv2.setNumThreads(1)
    ink=np.asarray(ink,bool)
    blobs=compact_blobs(ink)
    if len(blobs)<POLICY["min_dot_count"]:return [],{"blobs":len(blobs),"hough":0}
    minlen=max(POLICY["hough_min_length_px"],int(min(ink.shape)*POLICY["hough_min_length_fraction"]))
    h=cv2.HoughLinesP(np.ascontiguousarray(ink,dtype=np.uint8)*255,1,np.pi/720,
                      threshold=POLICY["hough_vote_threshold"],minLineLength=minlen,maxLineGap=POLICY["hough_max_gap_px"])
    if h is None:return [],{"blobs":len(blobs),"hough":0}
    lines=h.reshape(-1,4).astype(float);lens=np.linalg.norm(lines[:,2:]-lines[:,:2],axis=1)
    order=np.argsort(-lens,kind="stable")[:POLICY["hough_max_candidates"]]
    result=[];seen=set();counts=defaultdict(int)
    for ix in order:
        a,b=lines[ix,:2],lines[ix,2:];axis=(b-a)/lens[ix]
        if axis[1]<0 or (axis[1]==0 and axis[0]<0):axis=-axis
        normal=np.array([-axis[1],axis[0]])
        # Search all station blobs near extended global candidate line.
        d=(blobs[:,:2]-a)@normal
        mask=np.abs(d)<=POLICY["dot_line_distance_px"]
        ids=np.flatnonzero(mask)
        ids=np.asarray([i for i in ids if not transverse_arm(ink,blobs[i,:2],axis,blobs[i,2])],dtype=int)
        if len(ids)<POLICY["min_dot_count"]:continue
        t=(blobs[ids,:2]-a)@axis;rank=np.argsort(t);ids=ids[rank];t=t[rank]
        for j,k,spacing,frac,direct in _periodic_runs(t):
            station_ids=ids[j:k];signature=tuple(sorted(station_ids.tolist()))
            if signature in seen:continue
            seen.add(signature);counts["cadence"]+=1
            q=blobs[station_ids,:2];origin=q.mean(0)
            _,_,vh=np.linalg.svd(q-origin,full_matrices=False);faxis=vh[0]
            if faxis@axis<0:faxis=-faxis
            fnorm=np.array([-faxis[1],faxis[0]])
            if max(abs((q-origin)@fnorm))>POLICY["dot_line_distance_px"]:continue
            tt=(q-origin)@faxis
            order2=np.argsort(tt);tt=tt[order2];q=q[order2];diam=blobs[station_ids,2][order2]
            # Require visible station diameter clearly exceeds the connecting
            # narrow profile stroke, rather than a thick smooth contour.
            cov,width=_line_support(ink,origin,faxis,float(tt[0]),float(tt[-1]),tt,diam)
            if cov<POLICY["min_ink_fraction"] or width>POLICY["max_median_line_width_px"] or np.median(diam)<POLICY["min_dot_to_line_width_ratio"]*max(width,1):continue
            start=origin+tt[0]*faxis;end=origin+tt[-1]*faxis
            score=float(frac*cov*min(1.,np.median(diam)/(2*max(width,1))))
            result.append(Profile(tuple(start),tuple(end),tuple(faxis),spacing,tuple(map(tuple,q)),tuple(diam),frac,cov,width,score))
    # Overlapping subsets of one station set are not independent profiles.
    result.sort(key=lambda p:(-len(p.points),-p.score,p.start))
    kept=[]
    for p in result:
        if any(abs(np.dot(p.axis,q.axis))>.999 and min(math.dist(p.start,q.start),math.dist(p.start,q.end),math.dist(p.end,q.start),math.dist(p.end,q.end))<max(p.spacing,q.spacing) and np.mean([min(math.dist(x,y) for y in q.points)<=3 for x in p.points])>=.6 for q in kept):continue
        kept.append(p)
    return kept,{"blobs":len(blobs),"hough":len(lines),"tested_hough":len(order),**counts,"profiles":len(kept)}


def overlap(line,profiles):
    """Sustained segment-level directed overlap. Never delete or assign."""
    L=float(line.length)
    if L<=0:return []
    n=max(1,math.ceil(L/POLICY["path_sample_px"]));step=L/n
    tt=(np.arange(n)+.5)*step
    coords=np.array([line.interpolate(float(t)).coords[0] for t in tt])
    before=np.array([line.interpolate(float(max(0,t-step*2))).coords[0] for t in tt]);after=np.array([line.interpolate(float(min(L,t+step*2))).coords[0] for t in tt])
    vec=after-before;norm=np.linalg.norm(vec,axis=1);axes=np.divide(vec,norm[:,None],out=np.zeros_like(vec),where=norm[:,None]>1e-8)
    intervals=[]
    for i,p in enumerate(profiles):
        a=np.array(p.start);axis=np.array(p.axis);normal=np.array([-axis[1],axis[0]])
        d=coords-a;t=d@axis;length=math.dist(p.start,p.end)
        good=(t>=0)&(t<=length)&(abs(d@normal)<=POLICY["path_distance_px"])&(abs(axes@axis)>=math.cos(math.radians(POLICY["max_angle_diff_deg"])))
        ids=np.flatnonzero(np.diff(np.r_[False,good,False].astype(np.int8)))
        for j,k in zip(ids[::2],ids[1::2]):
            run=(k-j)*step
            if run>=max(POLICY["min_overlap_run_px"],POLICY["min_overlap_run_periods"]*p.spacing):
                intervals.append({"profile":i,"start_arclength_px":float(j*step),"end_arclength_px":float(k*step),"length_px":float(run),"feature_length_px":L,"coverage_fraction":float(run/L),"review_only":True})
    return intervals
