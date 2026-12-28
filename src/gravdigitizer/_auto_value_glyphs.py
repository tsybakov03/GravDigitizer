"""Conservative explicit-minus evidence, not physical sign/label inference.

Input is a tightly localized contour-glyph crop, black ink on white, in
independently determined reading orientation. Cropping-generated padding is
specified to reject truncated contour arms. No transcriptions or reference data
enter the detector. A detached dash is inherently ambiguous if it visually
resembles a clipped arm, so this is evidence only, not an automatic Z write.
"""
from itertools import combinations

import cv2
import numpy as np


def detect(gray, *, angle=None, padded_margin=8):
    a=np.asarray(gray)
    if a.ndim==3: a=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    if a.ndim!=2 or a.size==0: return {'status':'abstain','reason':'not a grayscale image'}
    if angle not in (0,180): return {'status':'abstain','reason':'reading direction unknown'}
    if angle==180:a=np.rot90(a,2).copy()
    a=np.asarray(a,dtype='uint8')
    _,ink=cv2.threshold(a,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    _n,_lab,stat,_=cv2.connectedComponentsWithStats(ink,8)
    cc=[tuple(map(int,q)) for q in stat[1:] if q[4]>=2]
    fragment_pairs={}
    neighbors={i:set() for i in range(len(cc))}
    for i,q in enumerate(cc):
        for j in range(i+1,len(cc)):
            z=cc[j]
            upper,lower=(q,z) if q[1]<=z[1] else (z,q)
            gap=lower[1]-(upper[1]+upper[3])
            overlap=min(upper[0]+upper[2],lower[0]+lower[2])-max(upper[0],lower[0])
            if gap<0 or gap>2 or overlap<.60*min(upper[2],lower[2]):continue
            x=min(q[0],z[0]);y=min(q[1],z[1])
            right=max(q[0]+q[2],z[0]+z[2]);bottom=max(q[1]+q[3],z[1]+z[3])
            w=right-x;h=bottom-y;area=q[4]+z[4]
            if h<7 or not .25<=w/h<=1.30 or area<.15*w*h:continue
            fragment_pairs[(i,j)]=(x,y,w,h,area)
            neighbors[i].add(j);neighbors[j].add(i)
    merged=[];used=set()
    for (i,j),bbox in fragment_pairs.items():
        if len(neighbors[i])==1 and len(neighbors[j])==1:
            merged.append({"bbox":bbox,"source_components":[cc[i],cc[j]]})
            used.update((i,j))
    # Require exactly one compact plausible group of 3 tall glyphs.
    tall=[q for i,q in enumerate(cc) if i not in used and q[3]>=7 and .25<=q[2]/q[3]<=1.30 and q[4]>=.15*q[2]*q[3]]
    tall.extend(q["bbox"] for q in merged)
    groups=[]
    for group in combinations(tall,3):
        q=sorted(group)
        h=float(np.median([g[3] for g in q])); w=float(np.median([g[2] for g in q]))
        if min(g[3] for g in q)<.72*h or max(g[3] for g in q)>1.30*h:continue
        cy=[g[1]+g[3]/2 for g in q]
        if max(cy)-min(cy)>.28*h:continue
        gaps=[q[i+1][0]-(q[i][0]+q[i][2]) for i in [0,1]]
        if any(v< -1 or v>.70*h for v in gaps):continue
        if not (1.3*h<=q[-1][0]+q[-1][2]-q[0][0]<=3.4*h):continue
        groups.append((q,h,w))
    if len(groups)!=1:return {'status':'abstain','reason':'nonunique/merged/fragmented digit components','groups':len(groups),'components':cc,'merged_components':merged}
    digits,h,w=groups[0]; first=digits[0]
    # If other tall component close to the group, no reliable isolated token.
    if any(q not in digits and q[3]>=.72*h and q[0]<digits[-1][0]+digits[-1][2]+.5*h and q[0]+q[2]>first[0]-.9*h for q in tall):
        return {'status':'abstain','reason':'additional nearby glyph','digits':digits,'components':cc,'merged_components':merged}
    valid=[]; questionable=[]; rejected=[]
    for x,y,bw,bh,ar in cc:
        q=(x,y,bw,bh,ar)
        if q in digits:continue
        gap=first[0]-(x+bw)
        rel_y=(y+bh/2-first[1])/first[3]
        if gap< -1 or gap>.85*h or not (.18<=rel_y<=.80):continue
        reason=None
        if x<=padded_margin+1:reason='near localization edge'
        elif not (1<=gap<=.55*h):reason='too close/far from leading digit'
        elif not (.18*h<=bw<=.58*h and .07*h<=bh<=.28*h and bw/bh>=1.6):reason='not detached narrow horizontal glyph'
        elif not (.25<=ar/(bw*bh)<=1.):reason='sparse dash'
        elif not (.32<=rel_y<=.70):reason='not at digit midline'
        if reason:rejected.append({'bbox':q,'reason':reason}); questionable.append(q)
        else:valid.append(q)
    result={'digits':digits,'components':cc,'merged_components':merged,'angle':angle,'candidate_dashes':valid,'rejected_leading_components':rejected}
    if len(valid)==1 and not questionable:
        return {'status':'minus_shape_evidence','reason':'unique detached narrow leading midline stroke','dash':valid[0],**result}
    return {'status':'abstain','reason':'no unique unambiguous leading dash','dash':None,**result}

def detect_with_context(raw_gray, endpoints, *, angle=None, margin=12, half=25):
    """Use a raw crop with original contour endpoint positions (local pixels).

    Explicitly retain both arms in a wider warp, then mask only components
    touching a horizontal crop boundary, since detached truncated arms are
    otherwise indistinguishable from a minus at the edge of a cropped gap.
    A unique leading minus must be spatially separated from that source arm.
    """
    if angle not in (0,180):return {'status':'abstain','reason':'reading direction unknown'}
    a=np.asarray(raw_gray,dtype='uint8')
    p,q=np.asarray(endpoints,dtype=float)
    if a.ndim!=2 or len(p)!=2 or not np.isfinite([p,q]).all():return {'status':'abstain','reason':'invalid raw context'}
    L=np.linalg.norm(q-p)
    if L<20:return {'status':'abstain','reason':'gap too short'}
    axis=(q-p)/L; normal=np.array([-axis[1],axis[0]]); off=p-axis*margin
    M=np.array([[*axis,-float(off@axis)],[*normal,half-float(off@normal)]])
    _,paper=cv2.threshold(a,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    view=cv2.warpAffine(paper,M,(round(L)+2*margin,2*half+1),flags=cv2.INTER_NEAREST,borderValue=255)
    if angle==180:view=np.rot90(view,2).copy()
    _n,lab,stat,_=cv2.connectedComponentsWithStats((view<128).astype('uint8'),8)
    width=view.shape[1]; left=[];right=[]; erase=[]
    for i,(x,y,w,h,ar) in enumerate(stat[1:],1):
        if ar<2:continue
        if x<=1 and x+w<width/2: left.append((int(i),int(x+w)));erase.append(i)
        elif x+w>=width-1 and x>width/2:right.append((int(i),int(x)));erase.append(i)
        elif x<=1 or x+w>=width-1:return {'status':'abstain','reason':'boundary component reaches into token'}
    if len(left)!=1 or len(right)!=1:return {'status':'abstain','reason':'no unique two boundary-connected arms'}
    mask=view.copy()
    for i in erase:mask[lab==i]=255
    res=detect(mask,angle=0,padded_margin=1)
    if res['status']=='minus_shape_evidence':
        x,_y,w,_h,_=res['dash']; hmed=float(np.median([d[3] for d in res['digits']]))
        if x<margin-1 or x+w>width-margin+1 or x-left[0][1]<max(2,.16*hmed):
            res.update(status='abstain',reason='dash too near source arm/endpoint')
    # The same projection-separation veto applies when no explicit minus
    # was detected: unsigned codes may still be accepted by draft OCR.
    if any(d[0]<left[0][1] or d[0]+d[2]>right[0][1] for d in res.get('digits',())):
        res.update(status='abstain',reason='digit intersects source-arm extent')
    return {**res,'raw_context':True,'view_shape':list(view.shape),'arm_bounds':[left[0][1],right[0][1]],'angle':angle}
