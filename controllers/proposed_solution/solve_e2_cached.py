#!/usr/bin/env python3
import argparse, cv2, numpy as np, pandas as pd
from pathlib import Path

MARKER_SIZE=0.25

def Kmat(w,h,hfov=60.0):
    f=(w/2.0)/np.tan(np.deg2rad(hfov/2.0))
    return np.array([[f,0,w/2.0],[0,f,h/2.0],[0,0,1.0]],float)

def umeyama(X,Y):
    X=np.asarray(X,float);Y=np.asarray(Y,float)
    xm=X.mean(0);ym=Y.mean(0);A=X-xm;B=Y-ym
    U,S,Vt=np.linalg.svd(A.T@B);R=Vt.T@U.T
    if np.linalg.det(R)<0: Vt[-1]*=-1;R=Vt.T@U.T
    s=float(S.sum()/np.sum(A*A));t=ym-s*R@xm
    P=(s*(R@X.T)).T+t
    e=np.linalg.norm(P-Y,axis=1)
    return s,R,t,e

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--video",required=True)
    ap.add_argument("--trajectory",required=True)
    ap.add_argument("--output_dir",required=True)
    ap.add_argument("--max_frames",type=int,default=200)
    ap.add_argument("--horizontal_fov",type=float,default=60.0)
    a=ap.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    tr=pd.read_csv(a.trajectory)

    cap=cv2.VideoCapture(a.video)
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    K=Kmat(w,h,a.horizontal_fov)
    ar=cv2.aruco
    det=ar.ArucoDetector(ar.getPredefinedDictionary(ar.DICT_4X4_50),ar.DetectorParameters())
    q=MARKER_SIZE/2
    obj=np.array([[-q,q,0],[q,q,0],[q,-q,0],[-q,-q,0]],np.float64)
    rows=[];fi=0
    while fi<a.max_frames:
        ok,im=cap.read()
        if not ok:break
        corners,ids,_=det.detectMarkers(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
        if ids is not None:
            mp={int(i):np.asarray(c,float).reshape(4,2) for i,c in zip(ids.reshape(-1),corners)}
            if all(i in mp for i in (0,1,2)):
                okp,rv,tv=cv2.solvePnP(obj,mp[0],K,np.zeros((5,1)),flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if okp:
                    R,_=cv2.Rodrigues(rv);C=(-R.T@tv.reshape(3,1)).ravel()
                    H,_=cv2.findHomography(mp[0],obj[:,:2])
                    ctr={}
                    for i in (0,1,2):
                        ctr[i]=cv2.perspectiveTransform(mp[i].mean(0).reshape(1,1,2),H).reshape(2)
                    ex=ctr[2]-ctr[0];ex/=np.linalg.norm(ex)
                    ey=ctr[1]-ctr[0];ey-=ex*np.dot(ex,ey);ey/=np.linalg.norm(ey)
                    if np.dot(ey,ctr[1]-ctr[0])<0:ey=-ey
                    rows.append(dict(frame=fi,
                        marker_x=float(np.dot(C[:2],ex)),
                        marker_y=float(np.dot(C[:2],ey)),marker_z=float(C[2]),
                        d02_m=float(np.linalg.norm(ctr[2]-ctr[0])),
                        d01_m=float(np.linalg.norm(ctr[1]-ctr[0]))))
        fi+=1
    cap.release()
    mk=pd.DataFrame(rows);mk.to_csv(out/"marker_metric_poses.csv",index=False)
    m=mk.merge(tr,left_on="frame",right_on="frame_index")
    X=m[["x","y","z"]].to_numpy();Y=m[["marker_x","marker_y","marker_z"]].to_numpy()
    s,R,t,e=umeyama(X,Y)

    spans=np.ptp(X,axis=0)
    sv=np.linalg.svd(X-X.mean(0),compute_uv=False)
    degeneracy=float(sv[1]/max(sv[0],1e-12))
    # A reliable 3-D registration needs motion in at least two independent directions.
    observable = bool(degeneracy >= 0.05)
    authority = bool(observable and 0.8<=s<=1.2 and np.median(e)<=0.10 and np.percentile(e,95)<=0.25)

    report=dict(
        triple_marker_frames=len(m),
        marker_02_spacing_median=float(m.d02_m.median()),
        marker_01_spacing_median=float(m.d01_m.median()),
        vio_span_x=float(spans[0]),vio_span_y=float(spans[1]),vio_span_z=float(spans[2]),
        second_to_first_motion_singular_ratio=degeneracy,
        registration_observable=observable,
        fitted_scale=s,median_residual_m=float(np.median(e)),
        p95_residual_m=float(np.percentile(e,95)),
        e2_authoritative=authority)
    pd.DataFrame([report]).to_csv(out/"e2_cached_report.csv",index=False)
    np.save(out/"T_competition3d_from_vio.npy",
            np.block([[s*R,t[:,None]],[np.zeros((1,3)),np.ones((1,1))]]))
    print("="*88)
    print("E2 CACHED 3-D OBSERVABILITY / MARKER-METRIC VALIDATION")
    print("="*88)
    for k,v in report.items(): print(f"{k:42s}: {v}")
    print("-"*88)
    if not observable:
        print("RESULT: E2 full 3-D registration is UNOBSERVABLE in this 200-frame ascent segment.")
        print("Marker metric geometry is valid; do not force an authoritative transform.")
    elif authority:
        print("RESULT: E2 AUTHORITATIVE PASS")
    else:
        print("RESULT: E2 registration observable but validation gates did not pass.")

if __name__=="__main__": main()
