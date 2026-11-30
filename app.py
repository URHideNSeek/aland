import io
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
import cv2
from scenario import Scenario, assumptions, degrade
import json
from sensor_demo import observations
from sample_library import LIBRARY, VIEWS, sample_sequence

st.set_page_config(page_title="ALand | Landing-Site Baselines", layout="wide")
st.markdown("""<style>
.stApp {background: #f4f7fb;}
h1,h2,h3 {color:#102c47;}
[data-testid="stMetric"] {background:white;border:1px solid #dce5ef;border-radius:12px;padding:16px;}
[data-testid="stSidebar"] {background:#e9eff6;}
.block-container {padding-top:4rem;}
[data-testid="stMetricLabel"] {white-space:normal;}
[data-testid="stMetricValue"] {font-size:1.7rem;}
</style>""", unsafe_allow_html=True)
st.title("ALand — Autonomous Landing Research Lab")
st.caption("Research prototype · heuristic candidate regions are NOT verified safe landing locations")

def candidates(img, tile=72, min_score=0.36):
    rgb=np.asarray(img.convert("RGB"))
    h,w=rgb.shape[:2]
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    edges=cv2.Canny(gray,65,140)
    results=[]
    for y in range(0,h-tile+1,max(16,tile//2)):
        for x in range(0,w-tile+1,max(16,tile//2)):
            p=gray[y:y+tile,x:x+tile]
            e=edges[y:y+tile,x:x+tile]
            s=hsv[y:y+tile,x:x+tile,1]
            # Appearance-only suitability proxy: texture, edges, saturation.
            texture=float(np.std(p))/75
            edge=float(np.mean(e>0))*5
            saturation=float(np.mean(s))/255
            score=float(np.clip(1-0.45*texture-0.45*edge-0.1*saturation,0,1))
            if score>=min_score:
                results.append(dict(x=x,y=y,w=tile,h=tile,score=round(score,3)))
    results.sort(key=lambda q:q["score"],reverse=True)
    kept=[]
    for r in results:
        if all((r["x"]-a["x"])**2+(r["y"]-a["y"])**2>(tile*.8)**2 for a in kept):
            kept.append(r)
        if len(kept)>=24:break
    return kept

def iou(a,b):
    x1=max(a["x"],b["x"]);y1=max(a["y"],b["y"])
    x2=min(a["x"]+a["w"],b["x"]+b["w"]);y2=min(a["y"]+a["h"],b["y"]+b["h"])
    inter=max(0,x2-x1)*max(0,y2-y1)
    return inter/(a["w"]*a["h"]+b["w"]*b["h"]-inter+1e-9)

def associate(base, previous, threshold=.18):
    # Pixel alignment is only a placeholder: true cross-altitude matching requires registration.
    out=[]
    for r in base:
        matches=[p for p in previous if iou(r,p)>.25]
        z=r.copy()
        z["score"]=round(float(np.mean([r["score"]]+[p["score"] for p in matches])),3)
        z["observations"]=1+len(matches)
        if z["score"]>=threshold:out.append(z)
    return out

def run_baselines(img,history,tile,cutoff):
    b1=candidates(img,tile,cutoff)
    # B2 retains current candidates with prior-image evidence when images are registered.
    prior=[r for prior_img in history for r in candidates(prior_img,tile,cutoff)]
    b2=associate(b1,prior,cutoff) if prior else [dict(r,observations=1) for r in b1]
    # B3 is a deterministic rule policy on B2 evidence, not a learned adaptive controller.
    b3=[]
    for r in b2:
        if r["score"]>=max(cutoff,.57) and (r["observations"]>=2 or not history):
            b3.append(dict(r,decision="candidate"))
    return {"B1":b1,"B2":b2,"B3":b3}

def render(img,boxes,color):
    output=img.copy().convert("RGB")
    draw=ImageDraw.Draw(output)
    for n,r in enumerate(boxes,1):
        draw.rectangle((r["x"],r["y"],r["x"]+r["w"],r["y"]+r["h"]),outline=color,width=3)
        draw.text((r["x"]+3,r["y"]+3),str(n),fill=color,stroke_width=1,stroke_fill="black")
    return output

def compare(result):
    groups=[]
    for name,items in result.items():
        for item in items:
            hit=next((g for g in groups if any(iou(item,q)>.35 for q in g["items"])),None)
            if hit is None:
                groups.append({"items":[item],"methods":{name}})
            else:
                hit["items"].append(item);hit["methods"].add(name)
    return groups

with st.sidebar:
    st.header("Scenario controls")
    with st.expander("Aircraft and mission", expanded=True):
        altitude=st.slider("Altitude AGL (ft)",20,1500,300,step=10,help="Hypothetical altitude used in optical attenuation and ideal footprint calculations; not measured altitude of uploaded imagery.")
        environment=st.selectbox("Built environment",["Suburban","Urban","Built rural","Open field"],help="Selects synthetic library geometry. Uploaded imagery is unchanged.")
    with st.expander("Light and weather", expanded=True):
        lighting=st.selectbox("Illumination",["Day","Dusk","Night lit","Night unlit"],help="Changes assumed optical quality and brightness when degradation is enabled.")
        visibility=st.select_slider("Meteorological visibility (m)",[50,100,200,500,1000,2000,5000,10000],value=10000,help="Atmospheric attenuation distance in meters; illustrative exponential model.")
        rain=st.selectbox("Rain",["None","Low","Medium","High"],help="Applies illustrative visible quality multipliers, not measured rainfall rates.")
        snow=st.selectbox("Falling snow",["None","Low","Medium","High"],help="Applies illustrative visible quality multipliers, not measured snowfall rates.")
        wet=st.checkbox("Wet / obscured sensor window",help="Reduces modeled optical quality by 35 percent.")
        overcast=st.checkbox("Overcast",help="Reduces assumed optical quality by 25 percent.")
        ground_snow=st.checkbox("Snow-covered ground",help="Applies an illustrative pale surface overlay when degradation is enabled; not a snow segmentation model.")
    with st.expander("Sensors and GPS", expanded=True):
        visible=st.checkbox("Visible forward + downward cameras",True,help="Enables current downward visible analysis; forward rendering is not implemented.")
        thermal=st.checkbox("Thermal / LWIR camera",True,help="Shows a false-color grayscale proxy, not measured thermal radiation.")
        infrared=st.checkbox("Forward IR camera",True,help="Shows a grayscale display proxy, not measured infrared or forward geometry.")
        radar=st.checkbox("Active radar · transmission enabled",False,help="Changes channel status only; no physical radar returns are modeled.")
        lidar=st.checkbox("Downward LiDAR altimeter",True,help="Enables hypothetical single-beam flat-ground range.")
        for label in ["GNSS mode","INS / IMU","Barometer"]:
            st.checkbox(label+" (not implemented)",disabled=True,help="Reserved for multisensor model; no observation is currently generated.")
    with st.expander("Reference map and trust"):
        map_available=st.checkbox("Georeferenced map available (metadata only)",help="Recorded in exported assumptions; does not change scoring.")
    with st.expander("Camera and ranging assumptions"):
        width=st.selectbox("Visible camera width (pixels)",[640,1280,1920,3840,4096],index=4,disabled=not visible,help="Sampling cap for illustrative degradation; cannot recover detail absent from source.")
        fov=st.slider("Visible horizontal field of view (degrees)",30,110,70,disabled=not visible,help="Changes ideal flat-ground footprint, not uploaded image geometry.")
        lidar_max=st.number_input("Selected LiDAR maximum range (m)",5.,1000.,100.,step=10.,disabled=not lidar,help="Nominal range limit; no return above this distance.")
    with st.expander("Accuracy budgets and update rates"):
        st.caption("Not implemented in the current image-only model.")
    with st.expander("Initialization and fault injection"):
        st.caption("Not implemented in the current image-only model.")
    with st.expander("Landing research",expanded=True):
        apply_degradation=st.checkbox("Apply illustrative image degradation",value=True,help="Apply modeled brightness, contrast, blur and sampling to images before scoring.")
        tile=st.slider("Candidate window size (pixels)",32,180,72,8,help="Size of square appearance-analysis windows.")
        cutoff=st.slider("Appearance score threshold (not a safety probability)",0.10,0.95,0.55,0.05,help="Minimum heuristic appearance score for candidate inclusion.")
    scenario=Scenario(environment,lighting,visibility,rain,snow,wet,width,fov,altitude,map_available,visible,overcast,ground_snow)
    info=assumptions(scenario)
    st.metric("Assumed optical quality index",f"{info['quality_index']:.2f}")
    st.metric("Ideal nadir footprint (m)",f"{info['ideal_nadir_width_m']:.1f}")
    st.download_button("Export assumptions",json.dumps(info,indent=2),"scenario.json","application/json",help="Download current model assumptions.")
st.subheader("Choose your imagery")
source=st.radio("Image source",["Sample library","Upload your own images"],horizontal=True,help="Choose synthetic samples or your own image sequence.")
frames=[]
names=[]
if source=="Sample library":
    library_choice={"Suburban":"Suburban neighborhood","Urban":"Urban blocks","Built rural":"Rural fields","Open field":"Open field"}[environment]
    frames=sample_sequence(library_choice)
    names=[f"{library_choice} — {v}" for v in VIEWS]
    st.caption("Synthetic drawings; successive crops of one image, not independent altitude observations. Use the sidebar to explore illustrative lighting and weather degradation.")
else:
    uploads=st.file_uploader("Upload aerial images in observation order",type=["png","jpg","jpeg"],accept_multiple_files=True,help="Upload PNG or JPEG images in observation order.")
    for f in uploads or []:
        try:
            im=Image.open(io.BytesIO(f.getvalue())).convert("RGB")
            im.thumbnail((1100,1100))
            frames.append(im)
            names.append(f.name)
        except Exception as exc:
            st.warning(f"Unable to read {f.name}: {exc}")
if not frames:
    st.info("Upload images or select the sample library.")
    st.stop()
if apply_degradation:
    frames=[degrade(im,scenario) for im in frames]
idx=st.select_slider("Observation",options=list(range(len(frames))),format_func=lambda i:f"{i+1}: {names[i]}",help="Select the current observation; earlier frames supply illustrative history.")
alt=altitude
with st.expander("Sensor observation demonstrations",expanded=True):
    outputs=observations(frames[idx],scenario,thermal,infrared,radar,lidar,lidar_max)
    for label,value in outputs.items():
        if isinstance(value,Image.Image):
            st.image(value,caption=label,use_container_width=True)
        else:
            st.write(label,":",value if value is not None else "Unavailable")
    st.caption("Spectral proxies use the same downward source; no forward geometry or calibrated multisensor fusion is implied.")
if not visible:
    st.warning("Visible camera disabled; appearance scoring unavailable.")
    st.stop()
method=st.radio("Select analysis",["B1","B2","B3","Compare"],horizontal=True,help="Choose the appearance baseline or overlap comparison.")
st.image(frames[idx],caption=f"Observation {idx+1} | {names[idx]} | hypothetical altitude {alt} ft",use_container_width=True)
if st.button("▶ Play analysis",type="primary",help="Run offline image analysis for current settings."):
    results=run_baselines(frames[idx],frames[:idx],tile,cutoff)
    st.session_state["results"]=results
    st.session_state["signature"]=(idx,tile,cutoff,tuple(hashlib.sha256(im.tobytes()).hexdigest() for im in frames))
sig=(idx,tile,cutoff,tuple(hashlib.sha256(im.tobytes()).hexdigest() for im in frames))
if st.session_state.get("signature")!=sig:
    st.info("Press Play analysis to compute results for this image and these settings.")
    st.stop()
results=st.session_state["results"]
if method!="Compare":
    color={"B1":"#22c55e","B2":"#3b82f6","B3":"#f97316"}[method]
    st.image(render(frames[idx],results[method],color),caption=f"{method}: {len(results[method])} appearance-based candidates",use_container_width=True)
    st.dataframe(pd.DataFrame(results[method]),use_container_width=True)
else:
    groups=compare(results)
    palette={"B1":"#22c55e","B2":"#3b82f6","B3":"#f97316","overlap":"#a855f7"}
    overlay=frames[idx].copy()
    for g in groups:
        k="overlap" if len(g["methods"])>1 else next(iter(g["methods"]))
        overlay=render(overlay,[g["items"][0]],palette[k])
    st.image(overlay,caption="Green B1 only · Blue B2 only · Orange B3 only · Purple overlap",use_container_width=True)
    rows=[{"methods":" + ".join(sorted(g["methods"])),"overlap_count":len(g["methods"]),"x":g["items"][0]["x"],"y":g["items"][0]["y"],"score":g["items"][0]["score"]} for g in groups]
    st.dataframe(pd.DataFrame(rows),use_container_width=True)
    if rows:st.download_button("Download comparison CSV",pd.DataFrame(rows).to_csv(index=False),"aland_comparison.csv","text/csv")
st.warning("Research limitation: color/texture and edge heuristics cannot determine physical flatness, clearance, load capacity, thin-wire presence, or actual landing safety. Cross-altitude correspondence is not geometrically registered; B2/B3 outputs are illustrative until image registration and uncertainty modeling are implemented.")
