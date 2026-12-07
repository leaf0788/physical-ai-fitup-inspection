"""Original three-axis gantry cell: image-based fit-up inspection and physics sorting."""
import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MESA_SHADER_CACHE_DISABLE", "true")
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = (-.29, 0.0)
BINS = {"PASS": (.28, .27), "REVIEW": (.28, 0.), "REWORK": (.28, -.27)}
WIDTH, DEPTH, HALF_H = .065, .047, .009
TABLE_TOP = .035
PICK_Y = .029
FPS = 20
W, H = 960, 540
DEMO = [(.001, -.007, .003), (.032, .005, -.005), (-.004, .006, .003),
        (-.031, -.002, -.005), (.019, -.004, .003), (.003, .003, -.004)]


def scene(offset, dx=0.,dy=0., hole=.014, tint=.77, light=.75):
    left, right = offset-hole, offset+hole
    bars = [((-WIDTH+left)/2,0,(left+WIDTH)/2,DEPTH),
            ((right+WIDTH)/2,0,(WIDTH-right)/2,DEPTH),
            (offset,(-DEPTH-hole)/2,hole,(DEPTH-hole)/2),
            (offset,(DEPTH+hole)/2,hole,(DEPTH-hole)/2)]
    part = ''.join(f'<geom type="box" pos="{x} {y} 0" size="{a} {b} {HALF_H}" '
                   f'density="3600" rgba="{tint*.9} {tint*.97} {tint} 1"/>' for x,y,a,b in bars)
    bins = ''
    for (x,y),color in zip(BINS.values(),['.10 .46 .36','.55 .38 .13','.53 .20 .23']):
        bins += f'<geom type="box" pos="{x} {y} .034" size=".111 .092 .011" rgba="{color} 1"/>'
        for sign in [-1,1]:
            bins+=f'<geom type="box" pos="{x+sign*.105} {y} .058" size=".006 .092 .019" rgba="{color} 1"/>'
            bins+=f'<geom type="box" pos="{x} {y+sign*.087} .058" size=".10 .006 .019" rgba="{color} 1"/>'
    # XML-generated fixture, inspection view, dynamic plate, and independent actuator control.
    return mj.MjModel.from_xml_string(f"""
<mujoco model="fitup_inspector">
 <compiler angle="radian" autolimits="true"/>
 <option timestep=".004" gravity="0 0 -9.81" integrator="implicitfast"/>
 <visual><global offwidth="960" offheight="540"/><quality shadowsize="1024"/>
 <headlight ambient=".28 .28 .28" diffuse=".55 .55 .58" specular=".08 .08 .08"/>
 <rgba haze=".12 .16 .20 1"/></visual>
 <default><geom friction=".9 .08 .004" solref=".012 1"/><joint damping="18"/></default>
 <worldbody>
 <light pos="-.5 -.5 1.4" dir=".2 .2 -1" diffuse="{light} {light} {light}"/>
 <geom name="floor" type="plane" size="2 2 .1" rgba=".11 .16 .22 1"/>
 <geom type="box" pos="0 0 .0175" size=".66 .48 .0175" rgba=".15 .19 .24 1"/>
 <geom name="station" type="box" pos="-.29 0 .035" size=".12 .11 .001" rgba=".055 .085 .115 1"/>
 {bins}
 <camera name="inspect" pos="-.29 0 .345" quat="1 0 0 0" fovy="46"/>
 <geom type="box" pos="-.59 0 .30" size=".018 .465 .018" rgba=".34 .45 .50 1" contype="0" conaffinity="0"/>
 <geom type="box" pos=".59 0 .30" size=".018 .465 .018" rgba=".34 .45 .50 1" contype="0" conaffinity="0"/>
 <geom type="box" pos="-.59 -.45 .16" size=".024 .024 .14" rgba=".34 .45 .50 1"/>
 <geom type="box" pos=".59 -.45 .16" size=".024 .024 .14" rgba=".34 .45 .50 1"/>
 <geom type="box" pos="-.59 .45 .16" size=".024 .024 .14" rgba=".34 .45 .50 1"/>
 <geom type="box" pos=".59 .45 .16" size=".024 .024 .14" rgba=".34 .45 .50 1"/>
 <body name="bridge" pos="0 0 .30">
   <joint name="jy" type="slide" axis="0 1 0" range="-.43 .43"/>
   <geom type="box" size=".57 .022 .025" mass="2" rgba=".59 .70 .75 1" contype="0" conaffinity="0"/>
   <body name="carriage">
      <joint name="jx" type="slide" axis="1 0 0" range="-.50 .50"/>
      <geom type="box" size=".041 .039 .03" mass="1" rgba=".93 .67 .22 1" contype="0" conaffinity="0"/>
      <body name="tool">
         <joint name="jz" type="slide" axis="0 0 1" range="-.26 .01"/>
         <geom type="box" pos="0 0 .075" size=".010 .010 .078" mass=".35" rgba=".91 .68 .25 1" contype="0" conaffinity="0"/>
         <geom name="pad" type="cylinder" pos="0 0 -.009" size=".012 .009" mass=".05" rgba=".79 .35 .26 1"/>
      </body>
   </body>
 </body>
 <body name="blank" pos="{SOURCE[0]+dx} {SOURCE[1]+dy} .052">
   <freejoint/>{part}
 </body>
 </worldbody>
 <equality><weld name="cup" body1="tool" body2="blank" active="false" relpose="0 0 -.027 1 0 0 0" solref=".008 1"/></equality>
 <actuator>
   <position name="ay" joint="jy" kp="950" kv="90"/>
   <position name="ax" joint="jx" kp="850" kv="65"/>
   <position name="az" joint="jz" kp="1450" kv="56"/>
 </actuator>
</mujoco>""")


def setup(m):
    d=mj.MjData(m)
    d.qpos[:3]=(-.34,-.40,-.025)
    d.ctrl[:]=d.qpos[:3]
    mj.mj_forward(m,d)
    for _ in range(100): mj.mj_step(m,d)
    return d


def image_feature(im):
    mask=(im[:,:,0]>112)&(im[:,:,1]>115)&(im[:,:,2]>120)
    yy,xx=np.nonzero(mask)
    if len(xx)<110: raise ValueError("plate is not visible")
    l,r,t,b=np.percentile(xx,[1,99]).astype(int).tolist()+np.percentile(yy,[1,99]).astype(int).tolist()
    margin=3
    roi=mask[t+margin:b-margin+1,l+margin:r-margin+1]
    iy,ix=np.nonzero(~roi)
    if roi.size==0 or len(ix)<8: raise ValueError("cutout is not visible")
    cx=(r+l)/2;cy=(b+t)/2
    box=(l,t,r+1,b+1)
    hx=ix.mean()+l+margin;hy=iy.mean()+t+margin
    f=[abs((hx-cx)/(r-l)), abs((hy-cy)/(b-t))]
    # Plate position for the robot is derived from the same camera observation.
    width_m=2*WIDTH; scale=width_m/(r-l)
    xy=(SOURCE[0]+(cx-(im.shape[1]-1)/2)*scale,SOURCE[1]-(cy-(im.shape[0]-1)/2)*scale)
    return f,xy,(box,hx,hy)


def make_samples(n,seed):
    rng=np.random.default_rng(seed)
    features=[]; tags=[]
    for i in range(n):
        label=i%2
        off=rng.uniform(.027,.038)*rng.choice([-1,1]) if label else rng.uniform(-.008,.008)
        m=scene(off,*rng.uniform(-.013,.013,2),hole=rng.uniform(.012,.0155),
                tint=rng.uniform(.69,.87),light=rng.uniform(.65,.91))
        d=setup(m)
        with mj.Renderer(m,144,144) as camera:
            camera.update_scene(d,camera="inspect")
            features.append(image_feature(camera.render())[0])
        tags.append(label)
    return np.asarray(features),np.asarray(tags)


def fit():
    X,y=make_samples(72,11)
    test,truth=make_samples(36,97)
    classifier=make_pipeline(StandardScaler(),LogisticRegression(C=2.0,random_state=0))
    classifier.fit(X,y)
    pred=classifier.predict(test)
    return classifier,{"training":len(y),"validation":len(truth),"correct":int(sum(pred==truth)),
                       "confusion": [[int(sum((truth==i)&(pred==j))) for j in (0,1)] for i in (0,1)]}


def route(prob):
    return "REWORK" if prob>=.72 else "PASS" if prob<=.28 else "REVIEW"


def run_one(spec, classifier, draw_frame):
    off,dx,dy=spec; m=scene(off,dx,dy);d=setup(m)
    with mj.Renderer(m,208,208) as cam:
        cam.update_scene(d,camera="inspect")
        seen=cam.render().copy()
    feat,(x,y),overlay=image_feature(seen)
    probability=float(classifier.predict_proba([feat])[0,1]); dest=route(probability)
    tool=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,"tool"); plate=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,"blank")
    tool_z=.30
    elapsed=0.; pad=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"pad")
    view=mj.MjvCamera(); view.lookat[:]=[0.,0.,.09];view.distance=1.7;view.azimuth=133;view.elevation=-42
    def stage(renderer, phase, seconds, target=None):
        nonlocal elapsed
        start=d.ctrl.copy()
        target=np.array([target[1],target[0],target[2]-tool_z]) if target is not None else start
        last=0
        frames=max(1, round(seconds*FPS)) if draw_frame else max(1,round(seconds*70))
        for i in range(frames):
            a=(i+1)/frames; u=a*a*(3-2*a)
            d.ctrl[:]=start+u*(target-start)
            steps=round((i+1)*seconds/m.opt.timestep)
            for _ in range(steps-last): mj.mj_step(m,d)
            last=steps; elapsed+=seconds/frames
            if draw_frame:
                renderer.update_scene(d,camera=view)
                draw_frame(renderer.render(),seen,overlay,phase,dest,probability,elapsed)
    with (mj.Renderer(m,H,W) if draw_frame else __import__('contextlib').nullcontext()) as renderer:
        stage(renderer,"CAMERA INSPECTION",2.0)
        stage(renderer,"ALIGN ABOVE THE PLATE",2.0,(x,y+PICK_Y,.205))
        stage(renderer,"LOWER VACUUM PAD",1.7,(x,y+PICK_Y,.070))
        stage(renderer,"ESTABLISH CONTACT",.65)
        # Require observed physical overlap/proximity to the rigid plate; the weld represents ideal suction.
        rel=d.xpos[plate]-d.xpos[tool]
        cup_floor=d.geom_xpos[pad][2]-.009
        gap=float(cup_floor-(d.xpos[plate][2]+HALF_H))
        if abs(rel[0])>.044 or not (.015 < abs(rel[1]) < .040) or abs(gap)>.012:
            raise RuntimeError(f"grasp pose outside limit: {rel.tolist()} gap={gap:.4f}")
        m.eq_data[0,3:6]=d.xmat[tool].reshape(3,3).T@rel
        m.eq_data[0,6:10]=d.xquat[plate]
        d.eq_active[0]=True
        stage(renderer,"LIFT",1.35,(x,y+PICK_Y,.245))
        bx,by=BINS[dest]
        stage(renderer,"TRANSFER TO "+dest,2.35,(bx,by-rel[1],.245))
        stage(renderer,"LOWER TO TRAY",1.6,(bx,by-rel[1],.099))
        d.eq_active[0]=False
        stage(renderer,"RELEASE + VERIFY",1.15)
        gx,gy,gz=d.xpos[plate]
        ok=bool(abs(gx-bx)<.065 and abs(gy-by)<.054 and .047<gz<.070)
        if not ok: raise RuntimeError(f"placement outside bin: {dest} {gx,gy,gz}")
        stage(renderer,"PLACEMENT VERIFIED",1.35,(bx,by-rel[1],.233))
    return {"route":dest,"probability":round(probability,4),"placement_ok":ok,"gap_mm":round(gap*1000,2)}


def video_writer(target):
    return subprocess.Popen(["ffmpeg","-y","-hide_banner","-loglevel","error","-f","rawvideo",
      "-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-an","-c:v","libx264",
      "-crf","24","-pix_fmt","yuv420p","-movflags","+faststart",str(target)],stdin=subprocess.PIPE)


def font(size,bold=False):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if bold else "")+".ttf",size)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--no-video",action="store_true");ap.add_argument("--output",type=Path,default=Path("output"));args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    model,stats=fit(); print("validation:",stats,flush=True)
    encoder=None if args.no_video else video_writer(args.output/"PAI_fitup_demo.mp4")
    cases=[]
    colors={"PASS":"#4CE0AF","REWORK":"#FF887E","REVIEW":"#FFD27D"}
    large, medium, small = font(35,True),font(20,True),font(14)
    def write(im):encoder.stdin.write(im.tobytes())
    def card(main,subtitle,items,seconds):
        if not encoder:return
        im=Image.new("RGB",(W,H),"#101C2A"); dr=ImageDraw.Draw(im)
        dr.rectangle((38,48,44,490),fill="#42D9BE");dr.text((69,58),"PHYSICAL AI  /  ORIGINAL SIMULATION",font=small,fill="#70EBDA")
        dr.text((68,132),main,font=large,fill="white");dr.text((70,195),subtitle,font=medium,fill="#BDE6F4")
        for j,item in enumerate(items):dr.text((71,277+46*j),item,font=medium,fill="#DDEBF2")
        for _ in range(round(seconds*FPS)):write(im)
    def overlay(frame,cam,marked,phase,dest,prob,sec):
        i=len(cases)+1
        im=Image.fromarray(frame);dr=ImageDraw.Draw(im)
        dr.rectangle((0,0,W,78),fill="#101C2A");dr.rectangle((0,478,W,H),fill="#101C2A")
        dr.text((22,13),f"FIT-UP INSPECTION CELL   /   PART {i:02d} OF {len(DEMO):02d}",font=medium,fill="#E8F7FC")
        dr.text((22,46),phase,font=small,fill="#80EEDF")
        thumb=Image.fromarray(cam);td=ImageDraw.Draw(thumb);bb,hx,hy=marked
        td.rectangle(bb,outline="#58F9D5",width=2);td.ellipse((hx-5,hy-5,hx+5,hy+5),outline="#FBD56E",width=2)
        thumb=thumb.resize((146,146),Image.Resampling.BILINEAR);im.paste(thumb,(789,105))
        dr.rectangle((781,87,944,107),fill="#101C2A");dr.text((789,89),"Inspection camera",font=small,fill="#DDEBF2")
        dr.text((21,492),f"Decision: {dest}    |    Defect probability {prob:.2f}",font=medium,fill=colors[dest])
        dr.text((651,503),f"{sec:04.1f} s   /   MuJoCo physics",font=small,fill="#DDEBF2");write(im)
    try:
        card("Fit-up inspection and sorting","Camera ML + three-axis gantry robot",[
            "01  See the cutout in the image","02  Classify PASS / REWORK / REVIEW","03  Pick, place and verify the tray"],6)
        for spec in DEMO:
            out=run_one(spec,model,overlay if encoder else None);cases.append(out);print(out,flush=True)
        card("Run complete","Rigid-body placements verified",[
            f"Validation: {stats['correct']} / {stats['validation']} generated images",
            "Demonstration: "+ "   |   ".join(f"{k} {sum(r['route']==k for r in cases)}" for k in BINS),
            "Simulation only  /  No production deployment"],7)
    finally:
        if encoder:encoder.stdin.close();assert encoder.wait()==0
    results={"classifier":stats,"cycles":cases}
    (args.output/"result.json").write_text(json.dumps(results,indent=2)+"\n")
    assert [r["route"] for r in cases]==["PASS","REWORK","PASS","REWORK","REVIEW","PASS"], cases

if __name__=="__main__": main()
