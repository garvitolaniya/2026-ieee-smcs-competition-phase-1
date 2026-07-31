#!/usr/bin/env python3
import argparse, itertools, cv2, numpy as np, pandas as pd
from pathlib import Path

MARKER_SIZE = 0.25

def Kmat(w,h,hfov):
    f=(w/2.0)/np.tan(np.deg2rad(hfov/2.0))
    return np.array([[f,0,w/2.0],[0,f,h/2.0],[0,0,1.0]],float)

def fit_sim2(X,Y):
    X=np.asarray(X,float); Y=np.asarray(Y,float)
    xm=X.mean(0); ym=Y.mean(0); A=X-xm; B=Y-ym
    den=float(np.sum(A*A))
    if len(X)<3 or den<1e-12: raise ValueError("degenerate")
    U,S,Vt=np.linalg.svd(A.T@B)
    R=Vt.T@U.T
    if np.linalg.det(R)<0:
        Vt[-1]*=-1; R=Vt.T@U.T
    s=float(S.sum()/den); t=ym-s*(R@xm)
    pred=(s*(R@X.T)).T+t
    e=np.linalg.norm(pred-Y,axis=1)
    return s,R,t,e

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--video",required=True)
    ap.add_argument("--trajectory",required=True)
    ap.add_argument("--output_dir",required=True)
    ap.add_argument("--max_frames",type=int,default=4801)
    ap.add_argument("--horizontal_fov",type=float,default=60.0)
    ap.add_argument("--stride",type=int,default=1)
    a=ap.parse_args()

    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    tr=pd.read_csv(a.trajectory)
    byframe={int(r.frame_index):r for r in tr.itertuples(index=False)}

    cap=cv2.VideoCapture(a.video)
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    K=Kmat(w,h,a.horizontal_fov)
    ar=cv2.aruco
    det=ar.ArucoDetector(ar.getPredefinedDictionary(ar.DICT_4X4_50),ar.DetectorParameters())
    q=MARKER_SIZE/2
    obj=np.array([[-q,q,0],[q,q,0],[q,-q,0],[-q,-q,0]],np.float64)

    obs=[]; fi=0
    while fi<a.max_frames:
        ok,im=cap.read()
        if not ok: break
        if fi%a.stride:
            fi+=1; continue
        corners,ids,_=det.detectMarkers(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
        if ids is not None and fi in byframe:
            mp={int(i):np.asarray(c,float).reshape(4,2) for i,c in zip(ids.reshape(-1),corners)}
            if all(i in mp for i in (0,1,2)):
                okp,rv,tv=cv2.solvePnP(obj,mp[0],K,np.zeros((5,1)),
                                       flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if okp:
                    R,_=cv2.Rodrigues(rv)
                    C=(-R.T@tv.reshape(3,1)).ravel()
                    trr=byframe[fi]
                    obs.append([fi,float(trr.x),float(trr.y),float(trr.z),
                                float(C[0]),float(C[1]),float(C[2])])
        fi+=1
    cap.release()

    d=pd.DataFrame(obs,columns=["frame","vx","vy","vz","cx","cy","cz"])
    d.to_csv(out/"matched_marker_vio.csv",index=False)
    if len(d)<8:
        raise RuntimeError(f"Only {len(d)} matched triple-marker frames")

    V=d[["vx","vy","vz"]].to_numpy()
    C=d[["cx","cy","cz"]].to_numpy()

    # Exhaustively test which two VIO axes represent the competition plane,
    # which two marker-PnP axes represent that plane, and all sign/order conventions.
    rows=[]
    axes=(0,1,2)
    for va in itertools.permutations(axes,2):
        X0=V[:,va]
        for ca in itertools.permutations(axes,2):
            Y0=C[:,ca]
            for sx,sy in itertools.product((-1.0,1.0),repeat=2):
                Y=Y0*np.array([sx,sy])
                try:
                    s,R,t,e=fit_sim2(X0,Y)
                except Exception:
                    continue
                yaw=np.degrees(np.arctan2(R[1,0],R[0,0]))
                rows.append(dict(
                    vio_axis0="xyz"[va[0]],vio_axis1="xyz"[va[1]],
                    marker_axis0="xyz"[ca[0]],marker_axis1="xyz"[ca[1]],
                    sign0=int(sx),sign1=int(sy),scale=s,yaw_deg=yaw,
                    median_residual_m=float(np.median(e)),
                    p95_residual_m=float(np.percentile(e,95)),
                    max_residual_m=float(np.max(e)),
                    score=float(np.median(e)+0.25*np.percentile(e,95))
                ))

    r=pd.DataFrame(rows).sort_values(["score","median_residual_m","p95_residual_m"]).reset_index(drop=True)
    r.to_csv(out/"all_frame_convention_candidates.csv",index=False)

    print("="*100)
    print("E2 CACHED FRAME-CONVENTION SEARCH")
    print("="*100)
    print("Matched triple-marker/VIO frames :",len(d))
    print("\nTOP 20 CANDIDATES")
    print("-"*100)
    print(r.head(20).to_string(index=False))

    best=r.iloc[0]
    # Do NOT auto-authorize merely because it is the best candidate.
    scale_ok=0.80 <= best.scale <= 1.20
    residual_ok=best.median_residual_m <= 0.10 and best.p95_residual_m <= 0.25
    authoritative=bool(scale_ok and residual_ok)

    pd.DataFrame([{
        **best.to_dict(),
        "scale_gate_pass":scale_ok,
        "residual_gate_pass":residual_ok,
        "e2_authoritative":authoritative
    }]).to_csv(out/"best_candidate_report.csv",index=False)

    print("\n"+"-"*100)
    print("BEST")
    print(f"VIO plane               : {best.vio_axis0},{best.vio_axis1}")
    print(f"Marker/PnP plane        : {best.marker_axis0},{best.marker_axis1}")
    print(f"Marker signs            : {int(best.sign0):+d},{int(best.sign1):+d}")
    print(f"Scale                   : {best.scale:.9f}")
    print(f"Yaw                     : {best.yaw_deg:.6f} deg")
    print(f"Median residual         : {best.median_residual_m:.6f} m")
    print(f"P95 residual            : {best.p95_residual_m:.6f} m")
    print(f"Scale gate              : {scale_ok}")
    print(f"Residual gate           : {residual_ok}")
    print(f"E2 authoritative        : {authoritative}")
    print("="*100)

if __name__=="__main__":
    main()
