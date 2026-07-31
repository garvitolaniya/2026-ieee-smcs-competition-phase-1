# main file the flyover script that runs the entire pipeline from video and IMU to world model and occupancy map 

#to run this file enter the 
"""python flyover_analysis_script.py \
  --video "dataset/SMEC2026/small_world/small_world_flyover.mp4" \
  --imu "dataset/SMEC2026/small_world/small_world_flyover.csv" \
  --output_dir "output" \
  --max_frames 0"""


from __future__ import annotations
import argparse,csv,sys,time,math,importlib.util
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch

ROOT=Path(__file__).resolve().parent
for q in (ROOT,ROOT/"src",ROOT/"src"/"accelerated_features"):
    if str(q) not in sys.path: sys.path.insert(0,str(q))
from prepare_mission_data import MissionData
from src.msckf.IMU import IMUMeasurement
from src.msckf.MSCKF import MSCKF,MSCKFParameters
from src.utils.geometry import Isometry3D

np.random.seed(42)
FOV=60.0
EVIDENCE_R=30.0
RES=0.25
N4_MIN=4
CONF_K=3.0
FREE_R=0.25
OCC_DZ=0.50
COMP_RES=0.05
COMP_SIZE=600
WALL_THICKNESS_M=0.20
ARUCO_MARKER_SIZE_M=0.25
ROBOT1_START_COMP=np.array([-0.375,0.375],float)
ROBOT2_START_COMP=np.array([-0.375,0.0],float)
UNKNOWN,FREE,OCCUPIED=0,1,2
DEFAULT_VIDEO=ROOT/"dataset/SMEC2026/small_world/small_world_flyover.mp4"
DEFAULT_IMU=ROOT/"dataset/SMEC2026/small_world/small_world_flyover.csv"
DEFAULT_OUT=ROOT/"sim_logs"
T_W_C=Isometry3D(np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]]),np.zeros(3))

GPU_DEVICE=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark=True

def configure_xfeat_cuda(msckf):
    """Move torch modules owned by the MSCKF/XFeat stack to CUDA."""
    if GPU_DEVICE.type!="cuda":
        print("GPU acceleration          : unavailable; CPU fallback")
        return False
    moved=[]; seen=set()
    def walk(obj,path,depth=0):
        if obj is None or depth>4 or id(obj) in seen:return
        seen.add(id(obj))
        if isinstance(obj,torch.nn.Module):
            obj.to(GPU_DEVICE);obj.eval();moved.append(path);return
        if isinstance(obj,(str,bytes,int,float,bool,np.ndarray,pd.DataFrame,Path)):return
        if isinstance(obj,dict):
            for k,v in obj.items():walk(v,f"{path}[{k!r}]",depth+1)
        elif isinstance(obj,(list,tuple)):
            for i,v in enumerate(obj):walk(v,f"{path}[{i}]",depth+1)
        elif hasattr(obj,"__dict__"):
            for k,v in vars(obj).items():
                if not k.startswith("__"):walk(v,f"{path}.{k}",depth+1)
    walk(msckf,"msckf")
    print("GPU device                :",torch.cuda.get_device_name(0))
    print("Torch / CUDA              :",torch.__version__,"/",torch.version.cuda)
    print("Torch modules moved       :",len(moved))
    if moved:print("CUDA modules              :",", ".join(moved[:8])+(" ..." if len(moved)>8 else ""))
    else:print("WARNING: no torch.nn.Module discovered inside MSCKF; inspect extractor ownership.")
    return bool(moved)


def args():
    p=argparse.ArgumentParser(description="MP4+IMU -> VIO -> world model -> competition 600x600 wall map")
    p.add_argument("--video",default=str(DEFAULT_VIDEO))
    p.add_argument("--imu",default=str(DEFAULT_IMU))
    p.add_argument("--output_dir",default=str(DEFAULT_OUT))
    p.add_argument("--max_frames",type=int,default=0,help="0 = full mission")
    p.add_argument("--horizontal_fov",type=float,default=FOV)
    p.add_argument("--log_images",action="store_true")
    p.add_argument("--vio_only",action="store_true")
    p.add_argument("--aruco_stride",type=int,default=1,help="E2: inspect every Nth frame for origin markers")
    p.add_argument("--strict_e2",action="store_true",help="Fail instead of using provisional VIO-start frame when ArUco reference cannot be recovered")
    p.add_argument("--skip_victims",action="store_true",help="Stop after wall-map generation/validation")
    p.add_argument("--yolo_model",default=str(ROOT/"yolo11s.pt"),help="YOLO11s PyTorch weight")
    p.add_argument("--victim_conf",type=float,default=0.15,help="YOLO person confidence floor")
    p.add_argument("--victim_sample_step",type=int,default=3,help="Triangulation: sample every Nth track observation")
    p.add_argument("--victim_max_views",type=int,default=60,help="Triangulation: maximum views per track")
    p.add_argument("--victim_min_views",type=int,default=3,help="V5 minimum triangulation views")
    p.add_argument("--victim_min_inliers",type=int,default=2,help="V5 minimum robust triangulation inliers")
    p.add_argument("--victim_min_positive_depth",type=float,default=0.60,help="V5 minimum positive-depth ratio")
    p.add_argument("--victim_max_reprojection_px",type=float,default=50.0,help="V5 maximum median reprojection error in pixels")
    p.add_argument("--victim_min_parallax_deg",type=float,default=0.05,help="V5 minimum maximum ray parallax in degrees")
    p.add_argument("--victim_merge_distance_m",type=float,default=0.75,help="V6 maximum competition-plane distance for merging duplicate tracks")
    return p.parse_args()

def Kmat(w,h,fov):
    fx=w/(2*np.tan(np.deg2rad(fov)/2))
    return np.array([[fx,0,w/2],[0,fx,h/2],[0,0,1]],float)

def rerun(enabled):
    if not enabled:return None
    try:
        import rerun as rr
        rr.init("SMCS2026_MSCKF_MISSION",spawn=True);return rr
    except Exception as e:
        print("Rerun disabled:",e);return None

def make_msckf(w,h,K,rr=None):
    p=MSCKFParameters(T_W_C=T_W_C,K=K,width=int(w),height=int(h),only_imu=False,
        accelerometer_noise_density=.01,accelerometer_random_walk=.0001,
        gyroscope_noise_density=.001,gyroscope_random_walk=.00001,
        W_gravity=np.array([0.,0.,-9.81]),number_of_extracted_features=256,
        min_cosine_similarity=.82,use_parallax=True,min_parallax=20,
        epipolar_rejection_threshold=5,homography_rejection_threshold=5,
        min_number_of_frames_to_be_lost=1,min_number_of_frames_to_be_tracked=5,
        max_number_of_camera_states=30)
    return MSCKF(parameters=p,rr=rr),p

def run_vio(a,out):
    print("\n"+"="*88+"\nPHASE B : MSCKF / XFEAT MISSION VIO\n"+"="*88)
    with MissionData(a.video,a.imu) as m:
        if a.max_frames<0:raise ValueError("--max_frames must be >=0")
        limit=m.frame_count if a.max_frames==0 else min(a.max_frames,m.frame_count)
        K=Kmat(m.width,m.height,a.horizontal_fov); rr=rerun(a.log_images)
        ek,p=make_msckf(m.width,m.height,K,rr)
        gpu_active=configure_xfeat_cuda(ek)
        if gpu_active:torch.cuda.empty_cache()
        print("Video:",a.video);print("IMU:",a.imu)
        print(f"Resolution: {m.width}x{m.height} | FPS: {m.fps:.6f} | frames: {limit}")
        print(f"fx={K[0,0]:.6f}, fy={K[1,1]:.6f}, cx={K[0,2]:.3f}, cy={K[1,2]:.3f}")
        rows=[];imu_n=0;times=[]
        bar=tqdm(total=limit,desc="VIO frames",unit="frame")
        try:
            for f in m.frames():
                if f.index>=limit:break
                t=time.perf_counter()
                for r in m.imu_interval_for_frame(f.index).itertuples(index=False):
                    ek.imu_callback(IMUMeasurement(float(r.timestamp),
                        np.array([r.wx,r.wy,r.wz],float),np.array([r.ax,r.ay,r.az],float)))
                    imu_n+=1
                if gpu_active:
                    with torch.inference_mode():
                        ek.feature_callback(f.image)
                else:
                    ek.feature_callback(f.image)
                T=ek.state.imu.T_W_Ii
                x=np.asarray(T.t,float);R=np.asarray(T.R,float)
                rows.append(dict(frame_index=f.index,timestamp=f.timestamp,x=x[0],y=x[1],z=x[2],
                    r00=R[0,0],r01=R[0,1],r02=R[0,2],r10=R[1,0],r11=R[1,1],r12=R[1,2],
                    r20=R[2,0],r21=R[2,1],r22=R[2,2],imu_initialized=ek.state.imu.is_initialized,
                    camera_states=len(ek.state.cameras),active_features=len(ek.features),
                    estimated_world_points=len(ek.estimated_world_points)))
                if gpu_active:torch.cuda.synchronize()
                times.append(time.perf_counter()-t)
                bar.set_postfix(imu_init=int(ek.state.imu.is_initialized),
                    features=len(ek.features),points=len(ek.estimated_world_points));bar.update()
        finally:bar.close()
        traj=pd.DataFrame(rows)
        pts=np.asarray(ek.estimated_world_points,float).reshape(-1,3) if len(ek.estimated_world_points) else np.empty((0,3))
        out.mkdir(parents=True,exist_ok=True)
        traj.to_csv(out/"vio_trajectory.csv",index=False)
        pd.DataFrame(pts,columns=["x","y","z"]).to_csv(out/"vio_world_points.csv",index=False)
        if traj.empty or not len(pts):raise RuntimeError("Insufficient VIO output")
        mt=np.mean(times)
        print(f"Frames={len(traj)} IMU={imu_n} points={len(pts)} mean={mt:.4f}s ({1/mt:.3f} FPS)")
        if gpu_active:print(f"CUDA peak VRAM            : {torch.cuda.max_memory_allocated()/1024**2:.1f} MiB")
        return traj,pts

def near3(pts,traj,chunk=500):
    d=np.empty(len(pts))
    for s in range(0,len(pts),chunk):
        P=pts[s:s+chunk];d2=np.sum((P[:,None,:]-traj[None,:,:])**2,axis=2)
        d[s:s+len(P)]=np.sqrt(d2.min(axis=1))
    return d

def gray(path,a):
    a=np.asarray(a);im=np.zeros(a.shape,np.uint8)
    if a.dtype==bool:im=a.astype(np.uint8)*255
    else:
        f=np.isfinite(a)
        if f.any() and np.max(a[f])>0:im[f]=np.clip(a[f]/np.max(a[f])*255,0,255).astype(np.uint8)
    cv2.imwrite(str(path),np.flipud(im))

def evidence_grid(traj,pts,out):
    print("\n"+"="*88+"\nPHASE C4 : 30m GATE + 0.25m XY EVIDENCE\n"+"="*88)
    xyz=traj[["x","y","z"]].to_numpy(float);pts=pts[np.isfinite(pts).all(1)]
    accepted=pts[near3(pts,xyz)<=EVIDENCE_R]
    if not len(accepted):raise RuntimeError("No accepted landmarks")
    X,Y,Z=accepted.T;xmin,xmax=X.min(),X.max();ymin,ymax=Y.min(),Y.max()
    W=int(np.floor((xmax-xmin)/RES))+1;H=int(np.floor((ymax-ymin)/RES))+1
    ix=np.clip(np.floor((X-xmin)/RES).astype(int),0,W-1)
    iy=np.clip(np.floor((Y-ymin)/RES).astype(int),0,H-1)
    ev=np.zeros((H,W),np.float32);np.add.at(ev,(iy,ix),1)
    zs=np.zeros((H,W));zc=np.zeros((H,W),np.int32);np.add.at(zs,(iy,ix),Z);np.add.at(zc,(iy,ix),1)
    zm=np.full((H,W),np.nan,np.float32);v=zc>0;zm[v]=(zs[v]/zc[v]).astype(np.float32)
    d=out/"c4_diagnostics";d.mkdir(parents=True,exist_ok=True)
    np.save(d/"raw.npy",ev);np.save(d/"z_mean.npy",zm);gray(d/"raw.png",ev)
    meta=dict(resolution_m_per_cell=RES,xmin=float(xmin),xmax=float(xmax),ymin=float(ymin),ymax=float(ymax),
              grid_width=W,grid_height=H,accepted_landmarks=len(accepted),raw_evidence_cells=int(np.count_nonzero(ev)))
    pd.DataFrame([meta]).to_csv(d/"metric_grid_metadata.csv",index=False)
    print(f"accepted={len(accepted)}/{len(pts)} ({100*len(accepted)/len(pts):.3f}%) grid={W}x{H}")
    return ev,zm,meta

def world_model(ev,zm,meta,out):
    print("\n"+"="*88+"\nPHASE C5 : N4 + k=3 STRUCTURAL WORLD MODEL\n"+"="*88)
    obs=ev>0;k=np.ones((3,3),np.uint8);k[1,1]=0
    nc=cv2.filter2D(obs.astype(np.uint8),cv2.CV_16U,k,borderType=cv2.BORDER_CONSTANT)
    n4=(~obs)&(nc>=N4_MIN);struct=obs|n4
    support=np.zeros(obs.shape,np.uint8);support[n4]=nc[n4]
    conf=np.zeros(ev.shape,np.float32);conf[obs]=(1-np.exp(-ev[obs]/CONF_K)).astype(np.float32)
    prov=np.zeros(obs.shape,np.uint8);prov[obs]=1;prov[n4]=2
    if np.any(obs&n4) or np.any(support[n4]<4) or np.any(support[n4]>8):raise RuntimeError("N4 integrity failure")
    wd=out/"world_model";wd.mkdir(parents=True,exist_ok=True)
    for n,a in {"metric_evidence":ev,"observed_mask":obs,"observed_confidence":conf,"n4_inferred_mask":n4,
                "n4_support":support,"structural_mask":struct,"provenance":prov,"z_mean":zm}.items():np.save(wd/f"{n}.npy",a)
    pd.DataFrame([meta]).to_csv(wd/"metric_grid_metadata.csv",index=False)
    gray(wd/"structural_mask.png",struct);gray(wd/"observed_confidence.png",conf)
    print(f"observed={obs.sum()} N4={n4.sum()} structural={struct.sum()}")
    return dict(wd=wd,obs=obs,n4=n4,struct=struct,conf=conf,zm=zm,meta=meta)

def free_space(traj,m):
    print("\n"+"="*88+"\nPHASE C6 FINAL : OPTION C / 0.25m FREE CORRIDOR\n"+"="*88)
    H,W=m["struct"].shape;meta=m["meta"];x0=meta["xmin"];y0=meta["ymin"];r=meta["resolution_m_per_cell"]
    x=traj.x.to_numpy(float);y=traj.y.to_numpy(float)
    gx=np.floor((x-x0)/r).astype(int);gy=np.floor((y-y0)/r).astype(int)
    ok=(gx>=0)&(gx<W)&(gy>=0)&(gy<H);tg=np.zeros((H,W),bool);tg[gy[ok],gx[ok]]=1
    rc=int(np.ceil(FREE_R/r));ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rc+1,2*rc+1))
    corridor=cv2.dilate(tg.astype(np.uint8),ker).astype(bool);free=corridor&~m["struct"]
    np.save(m["wd"]/"trajectory_grid.npy",tg);np.save(m["wd"]/"free_mask.npy",free)
    fp=np.zeros((H,W),np.uint8);fp[free]=1;np.save(m["wd"]/"free_provenance.npy",fp)
    print(f"poses inside={ok.sum()}/{len(x)} free={free.sum()} overlap={(free&m['struct']).sum()}")
    m["free"]=free;return m

def occupancy(traj,m,out):
    print("\n"+"="*88+"\nPHASE D3 FINAL : DIRECT-ONLY |dZ| <= 0.50m OCCUPANCY\n"+"="*88)
    obs,n4,free,zm=m["obs"],m["n4"],m["free"],m["zm"];H,W=obs.shape
    meta=m["meta"];x0=meta["xmin"];y0=meta["ymin"];r=meta["resolution_m_per_cell"]
    direct=obs&np.isfinite(zm);ys,xs=np.where(direct);sz=zm[ys,xs].astype(float)
    sxy=np.column_stack((x0+(xs+.5)*r,y0+(ys+.5)*r))
    tx=traj.x.to_numpy(float);ty=traj.y.to_numpy(float);tz=traj.z.to_numpy(float)
    f=np.isfinite(tx)&np.isfinite(ty)&np.isfinite(tz);txy=np.column_stack((tx[f],ty[f]));tz=tz[f]
    nz=np.empty(len(sxy));nd=np.empty(len(sxy))
    for s in range(0,len(sxy),500):
        P=sxy[s:s+500];d2=np.sum((P[:,None,:]-txy[None,:,:])**2,axis=2);ii=np.argmin(d2,axis=1)
        nz[s:s+len(P)]=tz[ii];nd[s:s+len(P)]=np.sqrt(d2[np.arange(len(P)),ii])
    adz=np.abs(sz-nz);keep=adz<=OCC_DZ;occ=np.zeros((H,W),bool);occ[ys[keep],xs[keep]]=1;occ&=~free
    if np.any(occ&n4) or np.any(occ&free):raise RuntimeError("D3 semantic overlap")
    oc=np.zeros((H,W),np.float32);oc[occ]=m["conf"][occ];op=np.zeros((H,W),np.uint8);op[occ]=1
    nav=np.zeros((H,W),np.uint8);nav[free]=FREE;nav[occ]=OCCUPIED
    for n,a in {"occupied_mask":occ,"occupancy_confidence":oc,"occupancy_provenance":op,"navigation_state":nav}.items():
        np.save(m["wd"]/f"{n}.npy",a)
    d=out/"d2_occupancy_candidates";d.mkdir(parents=True,exist_ok=True)
    np.save(d/"direct_structural_mask.npy",direct);np.save(d/"nearest_trajectory_distance.npy",nd)
    np.save(d/"nearest_trajectory_z.npy",nz);np.save(d/"abs_delta_z.npy",adz)
    np.save(d/"candidate_dz_0p50_mask.npy",occ);np.save(d/"candidate_dz_0p50_confidence.npy",oc)
    im=np.full((H,W),127,np.uint8);im[nav==FREE]=255;im[nav==OCCUPIED]=0
    cv2.imwrite(str(m["wd"]/"navigation_state.png"),np.flipud(im));gray(m["wd"]/"occupied_mask.png",occ)
    print(f"FREE={free.sum()} OCCUPIED={occ.sum()} UNKNOWN={(nav==UNKNOWN).sum()} N4->OCC=0")
    m["occ"]=occ;m["nav"]=nav;return m

def e1(m,out):
    print("\n"+"="*88+"\nPHASE E1 : METRIC WORLD -> 600x600 GEOMETRY DIAGNOSTIC\n"+"="*88)
    H,W=m["nav"].shape;r=m["meta"]["resolution_m_per_cell"];wm=W*r;hm=H*r
    scale=min(600/W,600/H);eff=r/scale;known=m["free"]|m["occ"]
    print(f"Grid={W}x{H}  metric={wm:.3f}x{hm:.3f}m  aspect={wm/hm:.4f}")
    print(f"Uniform 600 fit => {W*scale:.2f}x{H*scale:.2f}px, effective={eff:.6f}m/px")
    print("Competition reference: 600x600 @ 0.05m/px = 30x30m")
    print(f"World/30m ratios: width={wm/30:.3f}x height={hm/30:.3f}x")
    pd.DataFrame([dict(grid_width=W,grid_height=H,resolution_m_per_cell=r,metric_width_m=wm,
        metric_height_m=hm,uniform_fit_m_per_pixel=eff,known_navigation_cells=int(known.sum()),
        free_cells=int(m["free"].sum()),occupied_cells=int(m["occ"].sum()))]).to_csv(out/"e1_geometry_report.csv",index=False)
    print("No final 600x600 PNG generated yet.")
    return dict(grid_width=W,grid_height=H,resolution_m_per_cell=r,
                metric_width_m=wm,metric_height_m=hm,uniform_fit_m_per_pixel=eff)


def _aruco_detector():
    if not hasattr(cv2,"aruco"):
        return None,None
    ar=cv2.aruco
    dictionary=ar.getPredefinedDictionary(ar.DICT_4X4_50)
    try:
        detector=ar.ArucoDetector(dictionary,ar.DetectorParameters())
        return ar,detector
    except AttributeError:
        return ar,dictionary

def _detect_aruco(grayim, ar, detector):
    if hasattr(detector,"detectMarkers"):
        return detector.detectMarkers(grayim)[:2]
    corners,ids,_=ar.detectMarkers(grayim,detector)
    return corners,ids

def _scan_marker_reference_frames(a, ar, detector):
    """
    Scan the mission video for competition reference markers 0, 1 and 2.

    Diagnostic only:
      - does NOT modify VIO
      - does NOT create the authoritative transform
      - records all sampled frames containing relevant markers
      - measures 2-D reference geometry for consistency checks
    """
    cap = cv2.VideoCapture(str(a.video))

    records = []
    frame_i = 0

    while True:
        ok, im = cap.read()
        if not ok:
            break

        if a.max_frames and frame_i >= a.max_frames:
            break

        if frame_i % max(1, a.aruco_stride):
            frame_i += 1
            continue

        grayim = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        corners, ids = _detect_aruco(grayim, ar, detector)

        if ids is not None:
            ids = ids.reshape(-1)

            centers = {}
            marker_corners = {}

            for c, marker_id in zip(corners, ids):
                marker_id = int(marker_id)

                if marker_id not in (0, 1, 2):
                    continue

                pts = np.asarray(c, dtype=float).reshape(4, 2)

                centers[marker_id] = pts.mean(axis=0)
                marker_corners[marker_id] = pts

            if centers:
                rec = {
                    "frame": frame_i,
                    "ids": sorted(centers.keys()),
                    "centers": centers,
                    "corners": marker_corners,
                }

                if all(k in centers for k in (0, 1, 2)):
                    p0 = centers[0]
                    p1 = centers[1]
                    p2 = centers[2]

                    v02 = p2 - p0
                    v01 = p1 - p0

                    d02 = float(np.linalg.norm(v02))
                    d01 = float(np.linalg.norm(v01))

                    denom = max(d02 * d01, 1e-12)

                    cos_angle = float(
                        np.clip(np.dot(v02, v01) / denom, -1.0, 1.0)
                    )

                    angle_deg = float(np.degrees(np.arccos(cos_angle)))

                    cross_z = float(
                        v02[0] * v01[1] -
                        v02[1] * v01[0]
                    )

                    rec.update({
                        "d02_px": d02,
                        "d01_px": d01,
                        "axis_angle_image_deg": angle_deg,
                        "image_cross_z": cross_z,
                    })

                records.append(rec)

        frame_i += 1

    cap.release()

    return records

def _marker0_camera_xy(rec,K):
    """Metric camera XY relative to Marker 0, using its official 0.25 m square."""
    if 0 not in rec["corners"]: return None
    img=np.asarray(rec["corners"][0],np.float64).reshape(4,2)
    h=ARUCO_MARKER_SIZE_M/2.0
    obj=np.array([[-h,h,0.0],[h,h,0.0],[h,-h,0.0],[-h,-h,0.0]],np.float64)
    ok,rvec,tvec=cv2.solvePnP(obj,img,K,np.zeros((5,1)),flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:return None
    R,_=cv2.Rodrigues(rvec)
    return (-R.T@tvec.reshape(3,1)).ravel()[:2]

def _fit_similarity_2d(src,dst):
    src=np.asarray(src,float);dst=np.asarray(dst,float)
    sm=src.mean(0);dm=dst.mean(0);X=src-sm;Y=dst-dm
    den=float(np.sum(X*X))
    if len(src)<3 or den<=1e-12:raise ValueError("degenerate alignment")
    U,S,Vt=np.linalg.svd(X.T@Y);R=Vt.T@U.T
    if np.linalg.det(R)<0:Vt[-1]*=-1;R=Vt.T@U.T
    scale=float(np.sum(S)/den);t=dm-scale*(R@sm)
    pred=(scale*(R@src.T)).T+t;res=np.linalg.norm(pred-dst,axis=1)
    T=np.eye(3);T[:2,:2]=scale*R;T[:2,2]=t
    return T,scale,R,res

def e2(a,traj,m,e1geo,out):
    print("\n"+"="*88+"\nPHASE E2 : MARKER-AUTHORITATIVE FRAME ALIGNMENT\n"+"="*88)
    ar,detector=_aruco_detector()
    recs=_scan_marker_reference_frames(a,ar,detector) if ar is not None else []
    counts={i:sum(i in r["ids"] for r in recs) for i in (0,1,2)}
    triples=[r for r in recs if all(i in r["ids"] for i in (0,1,2))]
    print("Marker 0 sampled frames :",counts[0]);print("Marker 1 sampled frames :",counts[1])
    print("Marker 2 sampled frames :",counts[2]);print("Triple-marker frames    :",len(triples))

    d=out/"e2_frame";d.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([dict(frame=r["frame"],marker_0=int(0 in r["ids"]),marker_1=int(1 in r["ids"]),
        marker_2=int(2 in r["ids"]),triple=int(all(i in r["ids"] for i in (0,1,2))),
        d02_px=r.get("d02_px",np.nan),d01_px=r.get("d01_px",np.nan),
        axis_angle_image_deg=r.get("axis_angle_image_deg",np.nan),image_cross_z=r.get("image_cross_z",np.nan))
        for r in recs]).to_csv(d/"marker_reference_diagnostic.csv",index=False)

    cap=cv2.VideoCapture(str(a.video));w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));cap.release()
    K=Kmat(w,h,a.horizontal_fov)
    byframe={int(r.frame_index):r for r in traj.itertuples(index=False)}
    vio=[];marker_xy=[];used=[]
    for rec in triples:
        fi=int(rec["frame"])
        if fi not in byframe:continue
        cxy=_marker0_camera_xy(rec,K)
        if cxy is None or not np.all(np.isfinite(cxy)):continue
        # Marker 0->2 defines official +X; Marker 0->1 defines official +Y.
        # The triple-marker handedness is used as a consistency/sign guard.
        p0=rec["centers"][0];vx=rec["centers"][2]-p0;vy=rec["centers"][1]-p0
        if (vx[0]*vy[1]-vx[1]*vy[0])<0:cxy[1]*=-1
        tr=byframe[fi];vio.append([float(tr.x),float(tr.y)]);marker_xy.append(cxy);used.append(fi)

    tx=float(traj.x.iloc[0]);ty=float(traj.y.iloc[0])
    T=np.array([[1.,0.,-tx],[0.,1.,-ty],[0.,0.,1.]])
    authoritative=False;mode="PROVISIONAL_VIO_START";scale=1.;yaw=0.;med=np.nan;p95=np.nan
    if len(vio)>=8:
        try:
            Tfit,scale,R,res=_fit_similarity_2d(vio,marker_xy)
            yaw=float(np.degrees(np.arctan2(R[1,0],R[0,0])))
            med=float(np.median(res));p95=float(np.percentile(res,95))
            # Conservative validation gates; do not silently claim authority.
            if 0.80<=scale<=1.20 and med<=0.10 and p95<=0.25:
                T=Tfit;authoritative=True;mode="MARKER0_MULTI_FRAME_SIM2"
        except Exception as ex:print("E2 alignment fit warning :",ex)

    pd.DataFrame([dict(mode=mode,authoritative=authoritative,marker0_size_m=ARUCO_MARKER_SIZE_M,
        marker0_frames=counts[0],triple_marker_frames=len(triples),correspondences=len(used),
        scale=scale,yaw_deg=yaw,median_residual_m=med,p95_residual_m=p95,
        robot1_start_x=ROBOT1_START_COMP[0],robot1_start_y=ROBOT1_START_COMP[1],
        robot2_start_x=ROBOT2_START_COMP[0],robot2_start_y=ROBOT2_START_COMP[1],
        competition_resolution_m_per_pixel=COMP_RES,competition_canvas_m=COMP_SIZE*COMP_RES)]
        ).to_csv(d/"e2_frame_report.csv",index=False)
    np.save(d/"T_competition_from_vio_xy.npy",T)
    print("Correspondences         :",len(used));print("Estimated scale         :",scale)
    print("Estimated yaw           :",yaw,"deg");print("Median residual         :",med,"m")
    print("95% residual            :",p95,"m");print("Frame mode              :",mode)
    print("Authoritative frame     :",authoritative)
    if a.strict_e2 and not authoritative:raise RuntimeError("E2 strict mode: marker/VIO alignment failed authority gates.")
    m["e2_T"]=T;m["e2_authoritative"]=authoritative;m["e2_mode"]=mode
    return m

def e3(m,out):
    print("\n"+"="*88+"\nPHASE E3 : WALL-SEMANTICS / EXTRACTION\n"+"="*88)
    # Working E3 policy:
    #   1) Build strong wall seeds from non-singleton OCC components.
    #   2) Retain single-cell OCC only when it lies within 1.0 m of a strong seed.
    #   3) Discard unsupported singletons as noise.
    # Multi-cell components are otherwise handled by the existing conservative wall rule.
    occ=m["occ"].astype(np.uint8)
    n,lab,stats,_=cv2.connectedComponentsWithStats(occ,8)
    r=float(m["meta"]["resolution_m_per_cell"])

    strong=np.zeros_like(occ,np.uint8)
    single=np.zeros_like(occ,bool)

    for i in range(1,n):
        x,y,w,h,area=stats[i]
        mask=(lab==i)
        if area==1:
            single|=mask
            continue

        elongated=max(w,h)/max(1,min(w,h))
        pts=np.column_stack(np.where(mask))
        linearity=0.0
        if len(pts)>=2:
            cov=np.cov(pts.T)
            eig=np.sort(np.linalg.eigvalsh(cov))[::-1]
            if len(eig)>1:
                linearity=float(eig[0]/max(eig[1],1e-12))

        # Same inclusive seed definition used by the diagnostic that established
        # the 1.0 m singleton-support policy.
        if area>=8 or elongated>=2.0 or linearity>=5.0:
            strong[mask]=1

    support_radius_m=1.0
    support_radius_cells=max(1,int(np.ceil(support_radius_m/r)))
    k=2*support_radius_cells+1
    ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    supported_single=single & (cv2.dilate(strong,ker)>0)
    discarded_single=single & ~supported_single

    # Preserve the previous conservative rule for components of size >= 2,
    # then add the supported singleton evidence.
    wall=np.zeros_like(occ,bool)
    kept_components=0
    for i in range(1,n):
        x,y,w,h,area=stats[i]
        if area<2:
            continue
        elongated=max(w,h)/max(1,min(w,h))
        if area>=3 and (elongated>=2.0 or area>=8):
            wall[lab==i]=1
            kept_components+=1
    wall|=supported_single

    d=out/"e3_walls";d.mkdir(parents=True,exist_ok=True)
    np.save(d/"strong_wall_seed_mask.npy",strong.astype(bool))
    np.save(d/"single_cell_mask.npy",single)
    np.save(d/"supported_single_cell_mask.npy",supported_single)
    np.save(d/"discarded_single_cell_mask.npy",discarded_single)
    np.save(d/"wall_evidence_mask.npy",wall)
    gray(d/"strong_wall_seed_mask.png",strong.astype(bool))
    gray(d/"supported_single_cell_mask.png",supported_single)
    gray(d/"discarded_single_cell_mask.png",discarded_single)
    gray(d/"wall_evidence_mask.png",wall)

    occ_n=int(occ.sum());single_n=int(single.sum())
    supported_n=int(supported_single.sum());discarded_n=int(discarded_single.sum())
    pd.DataFrame([dict(
        occupied_cells=occ_n,
        strong_wall_seed_cells=int(strong.sum()),
        single_cell_evidence=single_n,
        support_radius_m=support_radius_m,
        support_radius_cells=support_radius_cells,
        retained_supported_single_cells=supported_n,
        discarded_unsupported_single_cells=discarded_n,
        retained_single_pct_of_occ=100.0*supported_n/max(occ_n,1),
        discarded_single_pct_of_occ=100.0*discarded_n/max(occ_n,1),
        final_wall_evidence_cells=int(wall.sum()),
        retained_multicell_components=kept_components,
    )]).to_csv(d/"e3_wall_semantics_report.csv",index=False)

    print(f"D3 occupied evidence       : {occ_n}")
    print(f"Strong wall seed cells     : {int(strong.sum())}")
    print(f"Single-cell evidence       : {single_n}")
    print(f"Singleton support radius   : {support_radius_m:.2f} m ({support_radius_cells} cells)")
    print(f"Supported singles retained : {supported_n} ({100* supported_n/max(occ_n,1):.3f}% of OCC)")
    print(f"Unsupported singles ignored: {discarded_n} ({100* discarded_n/max(occ_n,1):.3f}% of OCC)")
    print(f"Wall evidence cells        : {int(wall.sum())}")
    print(f"Multi-cell comps retained  : {kept_components}")
    print("Semantic status            : SINGLETON-SUPPORT FILTER APPLIED")
    m["wall_evidence"]=wall
    return m

def e4(m,out):
    print("\n"+"="*88+"\nPHASE E4 : CANONICAL 0.20m WALL GEOMETRY\n"+"="*88)
    wall=m["wall_evidence"]
    # Work in metric-grid space: skeletonize candidate wall evidence when available,
    # then let E5 rasterize the centerline at exactly 0.20 m nominal thickness.
    if hasattr(cv2,"ximgproc") and hasattr(cv2.ximgproc,"thinning"):
        center=cv2.ximgproc.thinning(wall.astype(np.uint8)*255)>0
        method="ximgproc_thinning"
    else:
        # Portable morphological skeleton.
        img=wall.astype(np.uint8);center=np.zeros_like(img)
        element=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
        while np.any(img):
            er=cv2.erode(img,element);op=cv2.dilate(er,element)
            center|=(img & (~op.astype(bool))).astype(np.uint8)
            img=er
        center=center.astype(bool);method="morphological_skeleton"
    d=out/"e4_wall_geometry";d.mkdir(parents=True,exist_ok=True)
    np.save(d/"wall_centerline.npy",center);gray(d/"wall_centerline.png",center)
    pd.DataFrame([dict(wall_thickness_m=WALL_THICKNESS_M,centerline_cells=int(center.sum()),
        source_resolution_m_per_cell=m["meta"]["resolution_m_per_cell"],method=method)]
        ).to_csv(d/"e4_wall_geometry_report.csv",index=False)
    print("Centerline method      :",method)
    print("Centerline cells       :",int(center.sum()))
    print("Locked wall thickness  : 0.20 m")
    m["wall_centerline"]=center
    return m

def e5(m,out):
    print("\n"+"="*88+"\nPHASE E5 : EXACT 600x600 @ 0.05m/px RASTER\n"+"="*88)
    H,W=m["wall_centerline"].shape
    meta=m["meta"];r=float(meta["resolution_m_per_cell"])
    ys,xs=np.where(m["wall_centerline"])
    # metric centers in VIO map, then E2 provisional/authoritative SE(2)
    xy=np.column_stack((meta["xmin"]+(xs+.5)*r,meta["ymin"]+(ys+.5)*r))
    if len(xy):
        q=np.column_stack((xy,np.ones(len(xy)))) @ m["e2_T"].T
        q=q[:,:2]
    else:q=np.empty((0,2))
    # Center reconstructed wall layout on competition canvas as required for raster.
    # This is explicitly provisional until E2 becomes marker-authoritative.
    if len(q):
        mn=q.min(0)
        mx=q.max(0)
        ctr=(mn+mx)/2
        q=q-ctr
    else:
        ctr=np.zeros(2,dtype=float)

    # Preserve the exact E5 metric-to-canvas transform for downstream
    # victim localization. Victim VIO XY must pass through the same E2
    # transform and this same centering offset before pixel conversion.
    m["e5_center"]=ctr.copy()
    m["competition_resolution"]=float(COMP_RES)
    m["competition_size"]=int(COMP_SIZE)

    canvas=np.full((COMP_SIZE,COMP_SIZE),255,np.uint8)
    px=np.rint(q[:,0]/COMP_RES + (COMP_SIZE-1)/2).astype(int) if len(q) else np.array([],int)
    py=np.rint((COMP_SIZE-1)/2 - q[:,1]/COMP_RES).astype(int) if len(q) else np.array([],int)
    inside=(px>=0)&(px<COMP_SIZE)&(py>=0)&(py<COMP_SIZE)
    seeds=np.zeros_like(canvas);seeds[py[inside],px[inside]]=255
    # 0.20m / 0.05m = 4 px nominal thickness. A 4x4 ellipse gives exact nominal raster width.
    ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(4,4))
    black=cv2.dilate(seeds,ker)>0
    canvas[black]=0
    png=out/"map_estimate.png";cv2.imwrite(str(png),canvas)
    d=out/"e5_final";d.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(d/"map_estimate.png"),canvas)
    pd.DataFrame([dict(width_px=COMP_SIZE,height_px=COMP_SIZE,resolution_m_per_pixel=COMP_RES,
        physical_width_m=COMP_SIZE*COMP_RES,physical_height_m=COMP_SIZE*COMP_RES,
        nominal_wall_thickness_m=WALL_THICKNESS_M,nominal_wall_thickness_px=4,
        centerline_points=int(len(q)),points_inside_canvas=int(inside.sum()),
        points_clipped=int((~inside).sum()),e2_authoritative=bool(m["e2_authoritative"]))]
        ).to_csv(d/"e5_raster_report.csv",index=False)
    print("Output                  :",png)
    print("Raster                  : 600 x 600")
    print("Resolution              : 0.05 m/pixel")
    print("Wall thickness          : 0.20 m nominal = 4 px")
    print("Centerline clipped      :",int((~inside).sum()))
    m["final_png"]=png
    return m

def validate_final(m,out):
    print("\n"+"="*88+"\nFINAL PNG VALIDATOR\n"+"="*88)
    im=cv2.imread(str(m["final_png"]),cv2.IMREAD_UNCHANGED)
    checks={}
    checks["readable"]=im is not None
    checks["shape_600x600"]=bool(im is not None and im.shape[:2]==(600,600))
    if im is not None:
        if im.ndim==3:
            same=np.all(im[:,:,0]==im[:,:,1]) and np.all(im[:,:,1]==im[:,:,2])
            vals=np.unique(im.reshape(-1,im.shape[2]),axis=0)
            binary=all(np.array_equal(v,[0,0,0]) or np.array_equal(v,[255,255,255]) for v in vals)
        else:
            same=True;binary=set(np.unique(im).tolist()).issubset({0,255})
        checks["binary_black_white"]=bool(binary and same)
        checks["has_wall_pixels"]=bool(np.any(im==0))
    else:
        checks["binary_black_white"]=False;checks["has_wall_pixels"]=False
    checks["e2_authoritative"]=bool(m["e2_authoritative"])
    technical=checks["readable"] and checks["shape_600x600"] and checks["binary_black_white"] and checks["has_wall_pixels"]
    checks["technical_smoke_pass"]=bool(technical)
    pd.DataFrame([checks]).to_csv(out/"final_png_validation.csv",index=False)
    for k,v in checks.items():print(f"{k:28s}: {v}")
    print("-"*88)
    if technical:
        print("TECHNICAL 200-FRAME SMOKE CONTRACT : PASS")
    else:
        raise RuntimeError("Final PNG technical validation failed")
    if not m["e2_authoritative"]:
        print("COMPETITION-FRAME AUTHORITY         : PROVISIONAL (expected until metric marker pose is integrated)")
    return checks


# =============================================================================
# VICTIM PIPELINE: YOLO11s -> temporal tracks -> multi-view geometry -> E5 pixels
# =============================================================================

def _load_local_module(name,path):
    path=Path(path)
    if not path.exists():raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location(name,str(path))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def run_victim_yolo(a,out):
    print("\n"+"="*88+"\nPHASE V1 : YOLO11s CUDA PERSON DETECTION\n"+"="*88)
    try:
        from ultralytics import YOLO
    except Exception as ex:
        raise RuntimeError("Ultralytics import failed. Install/repair ultralytics in this venv.") from ex

    model_path=Path(a.yolo_model)
    if not model_path.exists():raise FileNotFoundError(f"YOLO weight not found: {model_path}")
    d=out/"victims"/"v1_yolo11s";d.mkdir(parents=True,exist_ok=True)
    csv_path=d/"detections.csv"

    cap=cv2.VideoCapture(str(a.video))
    if not cap.isOpened():raise RuntimeError(f"Cannot open video: {a.video}")
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit=total if a.max_frames==0 else min(total,a.max_frames)

    model=YOLO(str(model_path))
    rows=[];det_frames=0;persons=0;times=[]
    if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
    bar=tqdm(total=limit,desc="YOLO11s victims",unit="frame")
    fi=0
    try:
        while fi<limit:
            ok,frame=cap.read()
            if not ok:break
            t=time.perf_counter()
            result=model.predict(source=frame,device=0 if torch.cuda.is_available() else "cpu",
                conf=float(a.victim_conf),classes=[0],verbose=False)[0]
            if torch.cuda.is_available():torch.cuda.synchronize()
            times.append(time.perf_counter()-t)
            n=0
            if result.boxes is not None:
                for box in result.boxes:
                    conf=float(box.conf[0].item())
                    x1,y1,x2,y2=map(float,box.xyxy[0].detach().cpu().numpy())
                    u=(x1+x2)/2.;v=(y1+y2)/2.
                    rows.append(dict(frame_index=fi,timestamp_s=fi/fps,class_id=0,class_name="person",
                        confidence=conf,x1=x1,y1=y1,x2=x2,y2=y2,u=u,v=v))
                    n+=1;persons+=1
            if n:det_frames+=1
            bar.set_postfix(persons=persons);bar.update();fi+=1
    finally:
        cap.release();bar.close()

    cols=["frame_index","timestamp_s","class_id","class_name","confidence","x1","y1","x2","y2","u","v"]
    pd.DataFrame(rows,columns=cols).to_csv(csv_path,index=False)
    mt=float(np.mean(times)) if times else float("nan")
    print("Frames processed          :",fi)
    print("Detected frames           :",det_frames)
    print("Person detections         :",persons)
    print("Mean inference            :",f"{mt*1000:.2f} ms/frame" if np.isfinite(mt) else "n/a")
    print("Detections CSV            :",csv_path)
    return csv_path

def run_victim_tracking(detections_path,out):
    print("\n"+"="*88+"\nPHASE V2 : TEMPORAL VICTIM TRACKING\n"+"="*88)
    bt=_load_local_module("_victim_tracker",ROOT/"build_victim_tracks.py")
    d=pd.read_csv(detections_path)
    d=d[d["confidence"]>=float(bt.MIN_CONF)].copy()
    d=d.sort_values(["frame_index","confidence"],ascending=[True,False]).reset_index(drop=True)
    od=out/"victims"/"v2_tracking";od.mkdir(parents=True,exist_ok=True)
    tracks_path=od/"victim_tracks_raw.csv";summary_path=od/"victim_track_summary.csv"

    if d.empty:
        pd.DataFrame().to_csv(tracks_path,index=False);pd.DataFrame().to_csv(summary_path,index=False)
        print("No YOLO detections; no tracks created.")
        return tracks_path,summary_path

    tracks={};next_id=1;rows=[]
    for frame,fd in d.groupby("frame_index",sort=True):
        detections=fd.to_dict("records")
        candidates=[tid for tid,tr in tracks.items() if 1<=frame-tr["last_frame"]<=bt.MAX_GAP]
        possible=[]
        for di,det in enumerate(detections):
            for tid in candidates:
                score=bt.association_score(tracks[tid]["last_detection"],det)
                if score is not None:possible.append((score,di,tid))
        possible.sort(key=lambda x:x[0],reverse=True)
        used_d=set();used_t=set();matches={}
        for score,di,tid in possible:
            if di in used_d or tid in used_t:continue
            matches[di]=(tid,score);used_d.add(di);used_t.add(tid)
        for di,det in enumerate(detections):
            if di in matches:tid,score=matches[di]
            else:
                tid=next_id;next_id+=1;score=np.nan
                tracks[tid]={"last_frame":frame,"last_detection":det}
            tracks[tid]["last_frame"]=frame;tracks[tid]["last_detection"]=det
            row=dict(det);row["track_id"]=tid;row["association_score"]=score;rows.append(row)

    td=pd.DataFrame(rows)
    sums=[]
    for tid,q in td.groupby("track_id"):
        q=q.sort_values("frame_index");first=int(q.frame_index.min());last=int(q.frame_index.max())
        sums.append(dict(track_id=int(tid),observations=len(q),unique_frames=int(q.frame_index.nunique()),
            first_frame=first,last_frame=last,frame_span=last-first+1,
            mean_confidence=float(q.confidence.mean()),max_confidence=float(q.confidence.max()),
            mean_u=float(q.u.mean()),mean_v=float(q.v.mean())))
    sd=pd.DataFrame(sums).sort_values(["observations","mean_confidence"],ascending=[False,False])
    td.to_csv(tracks_path,index=False);sd.to_csv(summary_path,index=False)
    print("Track observations        :",len(td))
    print("Tracks created            :",len(sd))
    print("Tracks CSV                :",tracks_path)
    return tracks_path,summary_path

def run_victim_geometry(a,tracks_path,traj,out):
    print("\n"+"="*88+"\nPHASE V3 : MULTI-VIEW VICTIM TRIANGULATION\n"+"="*88)
    vp=_load_local_module("_victim_geometry",ROOT/"victim_pipeline.py")
    od=out/"victims"/"v3_geometry";od.mkdir(parents=True,exist_ok=True)
    geometry_path=od/"victim_track_geometry.csv"
    obs_path=od/"triangulated_observations.csv"
    try:
        tracks=pd.read_csv(tracks_path)
    except pd.errors.EmptyDataError:
        tracks=pd.DataFrame()
    if tracks.empty:
        pd.DataFrame().to_csv(geometry_path,index=False);pd.DataFrame().to_csv(obs_path,index=False)
        print("No tracks available for triangulation.")
        return geometry_path

    cap=cv2.VideoCapture(str(a.video))
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));cap.release()
    K=vp.camera_matrix(w,h,a.horizontal_fov)
    traj=traj.drop_duplicates("frame_index")
    byframe={int(r.frame_index):r for r in traj.itertuples(index=False)}
    summaries=[];observations=[]

    for track_id,g in tracks.groupby("track_id",sort=True):
        selected=vp.choose_track_views(g,int(a.victim_sample_step),int(a.victim_max_views))
        origins=[];directions=[];confs=[];valid=[]
        for det in selected.itertuples(index=False):
            pose=byframe.get(int(det.frame_index))
            if pose is None:continue
            C,ray=vp.world_ray(float(det.u),float(det.v),K,pose)
            if C is None or ray is None:continue
            origins.append(C);directions.append(ray);confs.append(float(det.confidence));valid.append((det,pose))
        base=dict(track_id=int(track_id),raw_observations=len(g),views_used=len(origins),
            mean_confidence=float(g.confidence.mean()),max_confidence=float(g.confidence.max()))
        if len(origins)<2:
            summaries.append({**base,"status":"INSUFFICIENT_VIEWS","robust_inliers":0,
                "victim_x":np.nan,"victim_y":np.nan,"victim_z":np.nan})
            continue
        origins=np.asarray(origins,float);directions=np.asarray(directions,float);confs=np.asarray(confs,float)
        X,inliers=vp.robust_triangulation(origins,directions,confs)
        if X is None or not np.all(np.isfinite(X)):
            summaries.append({**base,"status":"TRIANGULATION_FAILED","robust_inliers":0,
                "victim_x":np.nan,"victim_y":np.nan,"victim_z":np.nan})
            continue

        # Use the same diagnostic metrics implemented by victim_pipeline.py where available.
        baseline=0.0
        if len(origins)>1:
            baseline=max(float(np.linalg.norm(origins[i]-origins[j]))
                for i in range(len(origins)) for j in range(i+1,len(origins)))
        angles=[]
        for i in range(len(directions)):
            for j in range(i+1,len(directions)):
                angles.append(math.degrees(math.acos(float(np.clip(np.dot(directions[i],directions[j]),-1,1)))))
        medpar=float(np.median(angles)) if angles else 0.;maxpar=float(np.max(angles)) if angles else 0.
        depths=np.array([float(np.dot(X-C,ray)) for C,ray in zip(origins,directions)])
        rayerr=np.array([float(vp.ray_residual(X,C,ray)) for C,ray in zip(origins,directions)])
        reproj=[]
        for (det,pose) in valid:
            try:reproj.append(float(vp.reprojection_error(X,float(det.u),float(det.v),K,pose)))
            except Exception:reproj.append(float("inf"))
        reproj=np.asarray(reproj,float)
        finite_reproj=reproj[np.isfinite(reproj)]
        medreproj=float(np.median(finite_reproj)) if len(finite_reproj) else float("inf")
        summaries.append({**base,"status":"TRIANGULATED","robust_inliers":int(np.sum(inliers)),
            "victim_x":float(X[0]),"victim_y":float(X[1]),"victim_z":float(X[2]),
            "max_camera_baseline":baseline,"median_parallax_deg":medpar,"max_parallax_deg":maxpar,
            "positive_depth_ratio":float(np.mean(depths>0)),"median_ray_residual":float(np.median(rayerr)),
            "median_reprojection_px":medreproj})
        for i,((det,pose),C,ray) in enumerate(zip(valid,origins,directions)):
            observations.append(dict(track_id=int(track_id),frame_index=int(det.frame_index),
                confidence=float(det.confidence),u=float(det.u),v=float(det.v),
                camera_x=C[0],camera_y=C[1],camera_z=C[2],ray_x=ray[0],ray_y=ray[1],ray_z=ray[2],
                victim_x=X[0],victim_y=X[1],victim_z=X[2],positive_depth=depths[i],
                ray_residual=rayerr[i],reprojection_error_px=reproj[i],robust_inlier=bool(inliers[i])))

    gd=pd.DataFrame(summaries);pd.DataFrame(observations).to_csv(obs_path,index=False);gd.to_csv(geometry_path,index=False)
    ntri=int((gd.status=="TRIANGULATED").sum()) if len(gd) and "status" in gd else 0
    print("Tracks evaluated          :",len(gd))
    print("Triangulated candidates   :",ntri)
    print("Geometry CSV              :",geometry_path)
    print("NOTE: triangulated tracks are candidates, NOT final physical victims yet.")
    return geometry_path

def project_victim_candidates_to_e5(m,geometry_path,out):
    print("\n"+"="*88+"\nPHASE V4 : E2/E5-CONSISTENT VICTIM CANDIDATE PROJECTION\n"+"="*88)
    od=out/"victims"/"v4_projection";od.mkdir(parents=True,exist_ok=True)
    csv_path=od/"victim_candidates_600x600.csv"
    vis_path=od/"map_estimate_with_victim_candidates.png"
    try:
        g=pd.read_csv(geometry_path)
    except pd.errors.EmptyDataError:
        g=pd.DataFrame()
    if g.empty or "status" not in g:
        pd.DataFrame().to_csv(csv_path,index=False)
        print("No geometry candidates to project.");return csv_path

    g=g[g.status=="TRIANGULATED"].copy()
    if g.empty:
        g.to_csv(csv_path,index=False);print("No triangulated candidates to project.");return csv_path

    xy=g[["victim_x","victim_y"]].to_numpy(float)
    q=np.column_stack((xy,np.ones(len(xy)))) @ np.asarray(m["e2_T"],float).T
    q=q[:,:2]-np.asarray(m["e5_center"],float)
    px=np.rint(q[:,0]/float(m["competition_resolution"])+(int(m["competition_size"])-1)/2).astype(int)
    py=np.rint((int(m["competition_size"])-1)/2-q[:,1]/float(m["competition_resolution"])).astype(int)
    inside=(px>=0)&(px<int(m["competition_size"]))&(py>=0)&(py<int(m["competition_size"]))
    g["competition_x_m"]=q[:,0];g["competition_y_m"]=q[:,1]
    g["pixel_x"]=px;g["pixel_y"]=py;g["inside_600x600"]=inside
    g.to_csv(csv_path,index=False)

    base=cv2.imread(str(m["final_png"]),cv2.IMREAD_GRAYSCALE)
    vis=cv2.cvtColor(base,cv2.COLOR_GRAY2BGR)
    for r in g[inside].itertuples(index=False):
        cv2.circle(vis,(int(r.pixel_x),int(r.pixel_y)),6,(0,0,255),2)
        cv2.putText(vis,f"T{int(r.track_id)}",(int(r.pixel_x)+7,int(r.pixel_y)-7),
            cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,255),1,cv2.LINE_AA)
    cv2.imwrite(str(vis_path),vis)
    print("Projected candidates      :",len(g))
    print("Inside canvas             :",int(inside.sum()))
    print("Candidate CSV             :",csv_path)
    print("Debug visualization       :",vis_path)
    print("Original binary map kept  :",m["final_png"])
    return csv_path


def validate_victim_geometry(a,projected_path,out):
    print("\n"+"="*88+"\nPHASE V5 : GEOMETRIC VICTIM VALIDATION\n"+"="*88)
    od=out/"victims"/"v5_validation";od.mkdir(parents=True,exist_ok=True)
    accepted_path=od/"accepted_victim_tracks.csv"
    rejected_path=od/"rejected_victim_tracks.csv"
    report_path=od/"v5_validation_report.csv"

    try:
        g=pd.read_csv(projected_path)
    except pd.errors.EmptyDataError:
        g=pd.DataFrame()
    if g.empty:
        pd.DataFrame().to_csv(accepted_path,index=False)
        pd.DataFrame().to_csv(rejected_path,index=False)
        pd.DataFrame([dict(candidates=0,accepted=0,rejected=0)]).to_csv(report_path,index=False)
        print("No projected victim candidates.")
        return accepted_path

    def finite_col(name,default):
        if name not in g:return np.full(len(g),default,float)
        return pd.to_numeric(g[name],errors="coerce").to_numpy(float)

    views=finite_col("views_used",0)
    inliers=finite_col("robust_inliers",0)
    pos=finite_col("positive_depth_ratio",0)
    reproj=finite_col("median_reprojection_px",np.inf)
    parallax=finite_col("max_parallax_deg",0)
    inside=g["inside_600x600"].astype(bool).to_numpy() if "inside_600x600" in g else np.zeros(len(g),bool)

    pass_views=views>=int(a.victim_min_views)
    pass_inliers=inliers>=int(a.victim_min_inliers)
    pass_depth=np.isfinite(pos)&(pos>=float(a.victim_min_positive_depth))
    pass_reproj=np.isfinite(reproj)&(reproj<=float(a.victim_max_reprojection_px))
    pass_parallax=np.isfinite(parallax)&(parallax>=float(a.victim_min_parallax_deg))
    accepted=inside&pass_views&pass_inliers&pass_depth&pass_reproj&pass_parallax

    # Continuous quality score is retained for duplicate fusion and diagnostics.
    conf=np.clip(finite_col("mean_confidence",0),0,1)
    inlier_ratio=np.clip(inliers/np.maximum(views,1),0,1)
    reproj_score=np.exp(-np.clip(reproj,0,1e6)/max(float(a.victim_max_reprojection_px),1e-6))
    depth_score=np.clip(pos,0,1)
    parallax_score=np.clip(parallax/max(float(a.victim_min_parallax_deg)*4.,1e-6),0,1)
    quality=0.25*conf+0.25*inlier_ratio+0.25*reproj_score+0.15*depth_score+0.10*parallax_score

    g["pass_views"]=pass_views;g["pass_inliers"]=pass_inliers
    g["pass_positive_depth"]=pass_depth;g["pass_reprojection"]=pass_reproj
    g["pass_parallax"]=pass_parallax;g["accepted_physical_track"]=accepted
    g["geometry_quality_score"]=quality

    reasons=[]
    for i in range(len(g)):
        r=[]
        if not inside[i]:r.append("outside_canvas")
        if not pass_views[i]:r.append("few_views")
        if not pass_inliers[i]:r.append("few_inliers")
        if not pass_depth[i]:r.append("depth")
        if not pass_reproj[i]:r.append("reprojection")
        if not pass_parallax[i]:r.append("parallax")
        reasons.append("PASS" if not r else "|".join(r))
    g["validation_reason"]=reasons

    acc=g[accepted].copy().sort_values("geometry_quality_score",ascending=False)
    rej=g[~accepted].copy().sort_values("geometry_quality_score",ascending=False)
    acc.to_csv(accepted_path,index=False);rej.to_csv(rejected_path,index=False)
    pd.DataFrame([dict(candidates=len(g),accepted=len(acc),rejected=len(rej),
        min_views=int(a.victim_min_views),min_inliers=int(a.victim_min_inliers),
        min_positive_depth=float(a.victim_min_positive_depth),
        max_median_reprojection_px=float(a.victim_max_reprojection_px),
        min_max_parallax_deg=float(a.victim_min_parallax_deg))]).to_csv(report_path,index=False)

    print("Candidates                :",len(g))
    print("Accepted physical tracks  :",len(acc))
    print("Rejected tracks           :",len(rej))
    print("Accepted tracks CSV       :",accepted_path)
    return accepted_path

def merge_duplicate_victims(a,accepted_path,out):
    print("\n"+"="*88+"\nPHASE V6 : DUPLICATE TRACK -> UNIQUE VICTIM FUSION\n"+"="*88)
    od=out/"victims"/"v6_merge";od.mkdir(parents=True,exist_ok=True)
    merged_path=od/"unique_victims.csv"
    membership_path=od/"victim_track_membership.csv"

    try:
        g=pd.read_csv(accepted_path)
    except pd.errors.EmptyDataError:
        g=pd.DataFrame()
    if g.empty:
        pd.DataFrame(columns=["victim_id","competition_x_m","competition_y_m","pixel_x","pixel_y"]).to_csv(merged_path,index=False)
        pd.DataFrame(columns=["victim_id","track_id"]).to_csv(membership_path,index=False)
        print("No accepted tracks to merge.")
        return merged_path

    g=g.sort_values("geometry_quality_score",ascending=False).reset_index(drop=True)
    pts=g[["competition_x_m","competition_y_m"]].to_numpy(float)
    n=len(g);parent=list(range(n))
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a0,b0):
        ra,rb=find(a0),find(b0)
        if ra!=rb:parent[rb]=ra

    radius=float(a.victim_merge_distance_m)
    for i in range(n):
        for j in range(i+1,n):
            if np.linalg.norm(pts[i]-pts[j])<=radius:union(i,j)

    groups={}
    for i in range(n):groups.setdefault(find(i),[]).append(i)

    merged=[];members=[]
    for vid,inds in enumerate(groups.values(),1):
        q=g.iloc[inds].copy()
        w=np.maximum(pd.to_numeric(q["geometry_quality_score"],errors="coerce").fillna(0).to_numpy(float),1e-6)
        xy=q[["competition_x_m","competition_y_m"]].to_numpy(float)
        xyf=np.average(xy,axis=0,weights=w)
        xyz=q[["victim_x","victim_y","victim_z"]].to_numpy(float)
        xyzf=np.average(xyz,axis=0,weights=w)
        px=int(np.rint(xyf[0]/COMP_RES+(COMP_SIZE-1)/2))
        py=int(np.rint((COMP_SIZE-1)/2-xyf[1]/COMP_RES))
        merged.append(dict(victim_id=vid,competition_x_m=float(xyf[0]),competition_y_m=float(xyf[1]),
            pixel_x=px,pixel_y=py,vio_x=float(xyzf[0]),vio_y=float(xyzf[1]),vio_z=float(xyzf[2]),
            source_tracks=len(q),total_track_observations=int(pd.to_numeric(q["raw_observations"],errors="coerce").fillna(0).sum()),
            mean_detection_confidence=float(pd.to_numeric(q["mean_confidence"],errors="coerce").mean()),
            geometry_quality_score=float(np.average(q["geometry_quality_score"],weights=w)),
            source_track_ids=";".join(map(str,q["track_id"].astype(int).tolist()))))
        for r in q.itertuples(index=False):
            members.append(dict(victim_id=vid,track_id=int(r.track_id),
                track_quality=float(r.geometry_quality_score),
                competition_x_m=float(r.competition_x_m),competition_y_m=float(r.competition_y_m)))

    md=pd.DataFrame(merged).sort_values("victim_id")
    md.to_csv(merged_path,index=False);pd.DataFrame(members).to_csv(membership_path,index=False)
    print("Accepted tracks           :",len(g))
    print("Unique victims            :",len(md))
    print("Merge radius              :",f"{radius:.2f} m")
    print("Unique victims CSV        :",merged_path)
    return merged_path

def export_final_victims_and_map(unique_path,m,out):
    print("\n"+"="*88+"\nPHASE V7 : FINAL VICTIM EXPORT\n"+"="*88)
    try:
        v=pd.read_csv(unique_path)
    except pd.errors.EmptyDataError:
        v=pd.DataFrame(columns=[
            "victim_id","competition_x_m","competition_y_m",
            "pixel_x","pixel_y","geometry_quality_score"
        ])
    final_csv=out/"victim_estimates.csv"
    # Keep the competition wall map strict binary B/W. Victims are exported in CSV;
    # a separate annotated image is generated for human verification.
    if v.empty:
        cols=["victim_id","x_m","y_m","pixel_x","pixel_y","confidence"]
        pd.DataFrame(columns=cols).to_csv(final_csv,index=False)
    else:
        final=pd.DataFrame({
            "victim_id":v["victim_id"].astype(int),
            "x_m":v["competition_x_m"].astype(float),
            "y_m":v["competition_y_m"].astype(float),
            "pixel_x":v["pixel_x"].astype(int),
            "pixel_y":v["pixel_y"].astype(int),
            "confidence":v["geometry_quality_score"].astype(float),
        })
        final.to_csv(final_csv,index=False)

    final_map=out/"map.png"
    base=cv2.imread(str(m["final_png"]),cv2.IMREAD_GRAYSCALE)
    if base is None:raise RuntimeError(f"Cannot read final map: {m['final_png']}")
    # Exact competition-format map: 600x600, binary black/white, no colored victim overlay.
    cv2.imwrite(str(final_map),base)

    debug=out/"victims"/"final_victim_overlay.png"
    vis=cv2.cvtColor(base,cv2.COLOR_GRAY2BGR)
    for r in v.itertuples(index=False):
        cv2.circle(vis,(int(r.pixel_x),int(r.pixel_y)),7,(0,0,255),2)
        cv2.putText(vis,f"V{int(r.victim_id)}",(int(r.pixel_x)+8,int(r.pixel_y)-8),
            cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1,cv2.LINE_AA)
    cv2.imwrite(str(debug),vis)

    # Final contract validation.
    check=cv2.imread(str(final_map),cv2.IMREAD_UNCHANGED)
    ok_shape=check is not None and check.shape[:2]==(COMP_SIZE,COMP_SIZE)
    ok_binary=check is not None and set(np.unique(check).tolist()).issubset({0,255})
    if not (ok_shape and ok_binary):raise RuntimeError("Final map.png failed 600x600 binary contract")

    print("FINAL victim CSV          :",final_csv)
    print("FINAL competition map     :",final_map)
    print("Victim debug overlay      :",debug)
    print("Unique victims exported   :",len(v))
    print("map.png contract          : PASS")
    return final_csv,final_map

def run_victim_pipeline(a,traj,m,out):
    detections=run_victim_yolo(a,out)
    tracks,_=run_victim_tracking(detections,out)
    geometry=run_victim_geometry(a,tracks,traj,out)
    projected=project_victim_candidates_to_e5(m,geometry,out)
    accepted=validate_victim_geometry(a,projected,out)
    unique=merge_duplicate_victims(a,accepted,out)
    final_csv,final_map=export_final_victims_and_map(unique,m,out)
    return dict(detections=detections,tracks=tracks,geometry=geometry,projected=projected,
        accepted=accepted,unique=unique,final_csv=final_csv,final_map=final_map)


def main():
    a=args();out=Path(a.output_dir)
    traj,pts=run_vio(a,out)
    if a.vio_only:return
    ev,zm,meta=evidence_grid(traj,pts,out)
    m=world_model(ev,zm,meta,out)
    m=free_space(traj,m)
    m=occupancy(traj,m,out)
    geo=e1(m,out)
    m=e2(a,traj,m,geo,out)
    m=e3(m,out)
    m=e4(m,out)
    m=e5(m,out)
    validate_final(m,out)
    if not a.skip_victims:
        run_victim_pipeline(a,traj,m,out)
    print("\n"+"="*88+"\nPIPELINE COMPLETE: B -> C4/C5/C6 -> D3 -> E1/E2/E3/E4/E5 -> VALIDATOR -> V1/V2/V3/V4/V5/V6/V7\n"+"="*88)

if __name__=="__main__":main()
