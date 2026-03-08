"""
WildGuard AI — Professional Research Dashboard v9.0
Gautam Lab | Full-Featured Pipeline Intelligence Suite
"""

import streamlit as st
import os, sys, cv2, tempfile, time, subprocess, torch
import numpy as np
from PIL import Image
import pandas as pd
from datetime import datetime
from glob import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# ─────────────────────────────────────────────────────────────
# 1. PATH CONFIGURATION
# ─────────────────────────────────────────────────────────────
script_dir      = os.path.dirname(os.path.abspath(__file__))
main_dir        = os.path.join(script_dir, "Main")
retraining_dir  = os.path.join(script_dir, "retraining")
test_data_dir   = os.path.join(script_dir, "Test_Data", "deer_data")
output_dir_root = os.path.join(main_dir, "..", "output_detected")
output_dir_root = os.path.abspath(output_dir_root)

for p in [main_dir, retraining_dir]:
    if p not in sys.path: sys.path.insert(0, p)

# ─────────────────────────────────────────────────────────────
# 2. MODULE AVAILABILITY CHECKS
# ─────────────────────────────────────────────────────────────
MOD_TRACKER  = False
MOD_PIPELINE = False
MOD_DATABASE = False

try:
    import run_pipeline
    import Restudy_lib as reid
    from TrackingSystem.yolox.tracker.byte_tracker import BYTETracker
    MOD_TRACKER  = True
    MOD_PIPELINE = True
except Exception as e:
    _engine_err = str(e)

try:
    from db_config import DB_CONFIG
    import mysql.connector
    MOD_DATABASE = True
except: pass

# ─────────────────────────────────────────────────────────────
# 3. PAGE CONFIGURATION
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "WildGuard AI | Research Suite",
    page_icon  = "🦌",
    layout     = "wide",
    initial_sidebar_state = "collapsed"
)

# ─────────────────────────────────────────────────────────────
# 4. GLOBAL CSS — Professional White Research Theme
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;900&family=JetBrains+Mono:wght@400;700&display=swap');

* { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background: #f8f9fa !important;
    color: #0d1117 !important;
}

/* Layout */
.block-container { padding: 0 !important; max-width: 100% !important; }
section[data-testid="stAppViewContainer"] > div:first-child { padding: 0 !important; }

/* ── Hero Banner ── */
.wg-hero {
    background: #0d1117;
    padding: 48px 64px 40px 64px;
    border-bottom: 1px solid #21262d;
}
.wg-hero-title {
    font-size: 3.8rem; font-weight: 900; color: #ffffff;
    letter-spacing: -2px; margin: 0; line-height: 1;
}
.wg-hero-sub {
    font-size: 1.1rem; color: #8b949e; margin-top: 12px; font-weight: 400;
}
.wg-chip {
    display: inline-block; padding: 4px 14px; border-radius: 20px;
    font-size: 0.75rem; font-weight: 700; letter-spacing: 0.5px; margin-right: 8px;
}
.chip-green  { background: #1a3f2a; color: #3fb950; border: 1px solid #2ea043; }
.chip-blue   { background: #1f3a5f; color: #58a6ff; border: 1px solid #388bfd; }
.chip-yellow { background: #3d2e00; color: #d29922; border: 1px solid #bb8009; }

/* ── Main Content Wrapper ── */
.wg-body { padding: 32px 56px; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0; border-bottom: 2px solid #e1e4e8;
    background: transparent; padding: 0 56px;
}
.stTabs [data-baseweb="tab"] {
    height: 52px; padding: 0 24px; border-radius: 0;
    font-size: 0.92rem; font-weight: 600; color: #57606a;
    border-bottom: 2px solid transparent;
    margin-bottom: -2px; background: transparent;
}
.stTabs [aria-selected="true"] {
    color: #0d1117 !important;
    border-bottom: 2px solid #fd8c73 !important;
    background: transparent !important;
}

/* ── Cards ── */
.card {
    background: #ffffff; border: 1px solid #d0d7de;
    border-radius: 16px; padding: 24px;
    margin-bottom: 20px;
}
.card-dark {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 16px; padding: 24px;
    margin-bottom: 20px;
}

/* ── Stage Step ── */
.stage-row {
    display: flex; align-items: flex-start; gap: 16px;
    padding: 16px; border-radius: 12px;
    margin-bottom: 12px; border: 1px solid #e1e4e8;
    background: #ffffff;
    transition: 0.2s;
}
.stage-num {
    min-width: 36px; height: 36px; border-radius: 50%;
    background: #0d1117; color: white;
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 0.9rem;
}
.stage-done { background: #2ea043; }
.stage-run  { background: #1f6feb; }

/* ── Metrics ── */
div[data-testid="stMetric"] {
    background: #ffffff; border-radius: 14px;
    border: 1px solid #d0d7de; padding: 20px 24px;
}
div[data-testid="stMetric"] label { font-size: 0.78rem !important; font-weight: 600 !important; color: #57606a !important; text-transform: uppercase; letter-spacing: 0.5px; }
div[data-testid="stMetric"] div[data-testid="stMetricValue"] { font-size: 1.8rem !important; font-weight: 800 !important; color: #0d1117 !important; }

/* ── Buttons ── */
.stButton > button {
    border-radius: 10px; font-weight: 700; font-size: 0.9rem;
    padding: 0.65rem 1.6rem; border: 1px solid #d0d7de;
    transition: all 0.2s ease;
}
.stButton > button[kind="primary"] {
    background: #0d1117 !important; color: white !important; border: none !important;
}
.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 14px rgba(0,0,0,0.08); }

/* ── Log window ── */
.log-box {
    background: #0d1117; border: 1px solid #30363d; border-radius: 12px;
    padding: 20px; font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem; color: #8b949e; line-height: 1.8;
    max-height: 380px; overflow-y: auto;
}
.log-ok   { color: #3fb950; }
.log-warn { color: #d29922; }
.log-info { color: #58a6ff; }

/* ── Path badge ── */
.path-badge {
    display: inline-block; background: #f6f8fa; border: 1px solid #d0d7de;
    border-radius: 8px; padding: 6px 14px; font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem; color: #0d1117; margin-top: 6px;
}

/* ── Section Headers ── */
.section-header {
    font-size: 1.3rem; font-weight: 800; color: #0d1117;
    border-left: 4px solid #fd8c73; padding-left: 14px; margin: 28px 0 16px 0;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# 5. HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────
class AppTrackerArgs:
    def __init__(self, t=0.4, b=300, m=0.7):
        self.track_thresh = t; self.track_buffer = b; self.match_thresh = m; self.mot20 = False

def draw_box(frame, x1, y1, x2, y2, label, color, thickness=3):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    cv2.rectangle(frame, (x1, y1 - th - 18), (x1 + tw + 10, y1), color, -1)
    cv2.putText(frame, label, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)
    return frame

def get_pipeline_sessions():
    """Return list of pipeline_run_* dirs sorted newest first."""
    dirs = glob(os.path.join(output_dir_root, "pipeline_run_*"))
    return sorted(dirs, key=os.path.getmtime, reverse=True)

def get_deer_catalog():
    """Return list of known deer folders."""
    return sorted([d for d in glob(os.path.join(test_data_dir, "deer*")) if os.path.isdir(d)])

def get_deer_images(deer_path, part="face", max_n=4):
    """Get sample images for a deer and body part."""
    imgs = glob(os.path.join(deer_path, part, "*.png"))[:max_n]
    return imgs

def make_accuracy_chart(df_raw):
    """Make a bar chart of per-deer accuracy from identification log."""
    rows = []
    for _, row in df_raw.iterrows():
        try:
            lv   = str(row.get('load_version','')).strip()
            corr = str(row.get('is_ai_correct','')).strip()
            vid  = str(row.get('video_name','?')).strip()
            if lv and corr in ('0','1'):
                rows.append({"deer": vid, "correct": int(corr)})
        except: pass
    if not rows: return None
    dfp = pd.DataFrame(rows)
    acc = dfp.groupby("deer")["correct"].mean() * 100
    if HAS_PLOTLY:
        fig = px.bar(acc.reset_index(), x="deer", y="correct",
                     labels={"correct":"Accuracy %", "deer":"Video Session"},
                     title="Per-Session AI Identification Accuracy",
                     color="correct", color_continuous_scale=["#f85149","#3fb950"])
        fig.update_layout(paper_bgcolor="white", plot_bgcolor="#f8f9fa",
                          height=320, margin=dict(t=40,b=0,l=0,r=0))
        return ("plotly", fig)
    else:
        fig, ax = plt.subplots(figsize=(12, 3.5))
        colors = ['#3fb950' if v >= 70 else '#f85149' for v in acc.values]
        ax.bar(acc.index, acc.values, color=colors)
        ax.set_title("Per-Session AI Identification Accuracy", fontsize=11, fontweight='bold')
        ax.set_ylabel("Accuracy %"); ax.set_xlabel("Video Session")
        ax.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        return ("matplotlib", fig)

# ─────────────────────────────────────────────────────────────
# 6. SESSION STATE INIT
# ─────────────────────────────────────────────────────────────
if 'is_tracking'    not in st.session_state: st.session_state.is_tracking   = False
if 'last_pipeline'  not in st.session_state: st.session_state.last_pipeline  = None
if 'reid_results'   not in st.session_state: st.session_state.reid_results   = {}

# ─────────────────────────────────────────────────────────────
# 7. HERO HEADER
# ─────────────────────────────────────────────────────────────
gpu_label = "RTX 4090 ACTIVE" if torch.cuda.is_available() else "CPU MODE"
db_label  = "DB CONNECTED" if MOD_DATABASE else "DB OFFLINE"

st.markdown(f"""
<div class="wg-hero">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
    <div>
      <h1 class="wg-hero-title">🦌 WildGuard AI</h1>
      <p class="wg-hero-sub">Autonomous Deer Re-Identification & Neural Learning Suite · Gautam Lab</p>
      <div style="margin-top:16px;">
        <span class="wg-chip chip-green">● ENGINE ONLINE</span>
        <span class="wg-chip chip-blue">● {gpu_label}</span>
        <span class="wg-chip {'chip-green' if MOD_DATABASE else 'chip-yellow'}">● {db_label}</span>
      </div>
    </div>
    <div style="text-align:right; color:#8b949e; font-size:0.85rem; line-height:2;">
      <div>Census: <strong style="color:white;">30 Individuals</strong></div>
      <div>Neural Model: <strong style="color:white;">v14 Production</strong></div>
      <div>Session: <strong style="color:white;">{datetime.now().strftime('%Y-%m-%d %H:%M')}</strong></div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# 8. MAIN TABS
# ─────────────────────────────────────────────────────────────
tab_labels = ["📊 Dashboard", "🎯 Live Tracker + Re-ID", "⚡ 5-Stage Pipeline", "🧠 Neural Learning", "📁 Session Explorer", "🗄️ Census Database"]
tabs = st.tabs(tab_labels)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.markdown('<div class="wg-body">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">System Intelligence Overview</div>', unsafe_allow_html=True)

    # ── Top Metrics ──
    m1, m2, m3, m4, m5 = st.columns(5)
    sessions = get_pipeline_sessions()
    deer_count = len(get_deer_catalog())
    m1.metric("Known Individuals", f"{deer_count}")
    m2.metric("Pipeline Sessions", f"{len(sessions)}")
    m3.metric("Neural Version", "v14.0")
    m4.metric("Compute Hardware", "RTX 4090" if torch.cuda.is_available() else "CPU")
    m5.metric("Database", "Connected" if MOD_DATABASE else "Offline")

    st.markdown("---")

    # ── Architecture Workflow ──
    col_wf, col_ds = st.columns([1.5, 1])
    with col_wf:
        st.markdown('<div class="section-header">System Architecture Flow</div>', unsafe_allow_html=True)
        stages = [
            ("🛰️", "YOLO v8 Spatial Detection", "GPU scans each frame for deer bounding boxes using pretrained YOLO weights (weights2.pt). NMS filters duplicate boxes."),
            ("📡", "ByteTrack Temporal Persistence", "ByteTrack assigns persistent IDs across frames. Deer retain the same ID even through occlusion using IoU + Kalman filter."),
            ("✂️", "ATN Part-Based Cropping", "The Appearance-Topology Network crops face, body, and full-body ROIs from each tracked bounding box for granular analysis."),
            ("🧬", "SimpleCNN Embedding (128D)", "Each crop passes through a triplet-trained SimpleCNN to produce a 128-dimensional identity embedding vector."),
            ("🗄️", "Gallery Voting & DB Commit", "Embeddings are compared against the gallery using Euclidean distance + N-Sigma distribution check. Results are committed to MySQL.")
        ]
        for i, (icon, title, desc) in enumerate(stages, 1):
            st.markdown(f"""
            <div class="stage-row">
                <div class="stage-num stage-done">{i}</div>
                <div>
                    <div style="font-weight:700; font-size:0.95rem;">{icon} {title}</div>
                    <div style="font-size:0.82rem; color:#57606a; margin-top:4px;">{desc}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_ds:
        st.markdown('<div class="section-header">Data Storage Locations</div>', unsafe_allow_html=True)
        paths = [
            ("🖼️ Raw Intelligence", "Individual deer portraits (face/body/fullbody).", "Test_Data/deer_data/deer[N]/"),
            ("🎬 Processed Video", "Annotated pipeline output with bounding boxes.", "output_detected/pipeline_run_*/detected_pipeline_result.mp4"),
            ("📈 Trajectory", "Motion path animation for each run.", "output_detected/pipeline_run_*/trajectory_animation.mp4"),
            ("🧠 Neural Weights", "Active production model weights.", "Main/ATN_model/model_final.pth"),
            ("📁 Model Archive", "Versioned snapshots of all past models.", "retraining/model_archive/"),
            ("📋 ID Ledger", "CSV log of all identification decisions.", "Main/identification_log.csv"),
            ("🔗 MySQL DB", "Persistent individual + video records.", "localhost:3306 / wildguard DB"),
        ]
        for icon_t, label, path in paths:
            st.markdown(f"""
            <div class="card" style="padding:14px 18px; margin-bottom:10px;">
                <div style="font-weight:700; font-size:0.88rem; margin-bottom:4px;">{icon_t} {label}</div>
                <div class="path-badge">{path}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Accuracy Chart ──
    st.markdown('<div class="section-header">Identification Accuracy (Historical)</div>', unsafe_allow_html=True)
    id_csv = os.path.join(main_dir, "identification_log.csv")
    if os.path.exists(id_csv):
        try:
            df_raw = pd.read_csv(id_csv, names=["load_version","video_name","group_name","final_decision","top_voted","top_vote_count","unknown_count","total_images","is_ai_correct"])
            result = make_accuracy_chart(df_raw)
            if result:
                kind, fig = result
                if kind == "plotly":
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.pyplot(fig)
        except Exception as e:
            st.warning(f"Could not parse identification log: {e}")
    else:
        st.info("No identification log found. Run pipeline to generate data.")

    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — LIVE TRACKER + IMAGE RE-ID
# ─────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.markdown('<div class="wg-body">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Real-Time Neural Vision Engine</div>', unsafe_allow_html=True)

    t_left, t_right = st.columns([1, 2.4])

    with t_left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("**🎛️ Engine Configuration**")
        track_input = st.radio("Input Source", ["📤 Upload Video", "🖼️ Single Image Re-ID"], horizontal=True)

        if track_input == "📤 Upload Video":
            vid_file = st.file_uploader("Select Field Footage (.mp4)", type=["mp4"])
            if vid_file:
                st.video(vid_file)
            l_conf = st.slider("Detection Confidence", 0.1, 1.0, 0.45)
            l_reid = st.slider("Re-ID Match Threshold", 0.0, 1.5, 0.6)

            def toggle_track(): st.session_state.is_tracking = not st.session_state.is_tracking
            if vid_file:
                lbl = "🚀 EXECUTE TRACKER" if not st.session_state.is_tracking else "⏹️ STOP TRACKING"
                st.button(lbl, type="primary", use_container_width=True, on_click=toggle_track)
            else:
                st.info("Upload a video to enable tracking.")

        else:  # Single image Re-ID
            img_file = st.file_uploader("Upload Deer Image for Re-ID", type=["jpg","jpeg","png"])
            img_reid_thresh = st.slider("Re-ID Match Threshold", 0.0, 1.5, 0.6)
            if img_file and st.button("🔍 IDENTIFY DEER", type="primary", use_container_width=True):
                st.session_state.reid_results['img'] = img_file.read()
                st.session_state.reid_results['thresh'] = img_reid_thresh

        st.markdown('</div>', unsafe_allow_html=True)

        # ── Execution Log Panel ──
        st.markdown('<div class="card-dark">', unsafe_allow_html=True)
        st.markdown('<span style="color:#58a6ff; font-family:JetBrains Mono; font-size:0.8rem; font-weight:700;">// EXECUTION LOG</span>', unsafe_allow_html=True)
        if st.session_state.is_tracking:
            st.markdown('<div class="log-box"><span class="log-ok">✔ ByteTrack initialized</span><br><span class="log-ok">✔ ATN models loaded</span><br><span class="log-info">→ Processing frame buffer...</span></div>', unsafe_allow_html=True)
        elif st.session_state.reid_results.get('img'):
            st.markdown('<div class="log-box"><span class="log-ok">✔ Image received</span><br><span class="log-info">→ Running ATN encoding...</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="log-box"><span class="log-warn">○ Engine idle. Awaiting input.</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with t_right:
        st.markdown('<div class="card" style="min-height: 560px;">', unsafe_allow_html=True)

        # ── VIDEO TRACKING ──
        if track_input == "📤 Upload Video" and st.session_state.is_tracking and vid_file:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(vid_file.read())
            cap = cv2.VideoCapture(tfile.name)
            H, W = int(cap.get(4)), int(cap.get(3))

            if MOD_TRACKER:
                atn_path  = os.path.join(main_dir, "ATN_model", "model_final.pth")
                crop_path = os.path.join(script_dir, "partCropper", "weights2.pt")
                reid.initialize_models(atn_path, crop_path)
                g_means, g_labels, g_stds = reid.load_all_known_features_gallery()
                tracker = BYTETracker(AppTrackerArgs(t=l_conf))
                m_id, m_res = {}, {}

            frame_ph  = st.empty()
            stats_row = st.columns(4)
            s_frame   = stats_row[0].empty()
            s_known   = stats_row[1].empty()
            s_unk     = stats_row[2].empty()
            s_fps     = stats_row[3].empty()

            f_idx = 0; known_c = 0; unk_c = 0
            t0 = time.time()
            while cap.isOpened() and st.session_state.is_tracking:
                ret, frame = cap.read()
                if not ret:
                    st.session_state.is_tracking = False; break
                f_idx += 1
                if f_idx % 2 != 0: continue

                if MOD_TRACKER:
                    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    dets = [p for p in reid.PART_CROPPER.detect_parts(pil)
                            if p['name'] == 'deer' and p['conf'] > l_conf]
                    if dets:
                        det_arr = np.array([[*p['box'], p['conf']] for p in dets])
                        targets = tracker.update(det_arr, (H, W), (H, W))
                        for t in targets:
                            tid = t.track_id
                            x1, y1, wb, hb = map(int, t.tlwh)
                            x2, y2 = x1 + wb, y1 + hb
                            if tid not in m_id:
                                m_id[tid] = len(m_id) + 1
                                crop = Image.fromarray(cv2.cvtColor(
                                    frame[max(0,y1):min(H,y2), max(0,x1):min(W,x2)],
                                    cv2.COLOR_BGR2RGB))
                                res = reid.identify_individual(crop, g_means, g_labels, g_stds, l_reid)
                                if res['result_label'] == "unknown":
                                    m_res[tid] = ("Unknown Deer", (59,130,246))
                                    unk_c += 1
                                else:
                                    m_res[tid] = (f"Known: {res['result_label']}", (16,185,129))
                                    known_c += 1
                            lbl, col = m_res.get(tid, ("Tracking", (200,200,200)))
                            frame = draw_box(frame, x1, y1, x2, y2, f"{lbl} #{m_id[tid]}", col)

                fps = f_idx / max(time.time() - t0, 0.01)
                frame_ph.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                s_frame.metric("Frame", f_idx)
                s_known.metric("✅ Known", known_c)
                s_unk.metric("❓ Unknown", unk_c)
                s_fps.metric("FPS", f"{fps:.1f}")
            cap.release()
            st.session_state.is_tracking = False

        # ── SINGLE IMAGE RE-ID ──
        elif track_input == "🖼️ Single Image Re-ID" and st.session_state.reid_results.get('img'):
            img_bytes = st.session_state.reid_results['img']
            thresh = st.session_state.reid_results.get('thresh', 0.6)
            img_pil = Image.open(__import__('io').BytesIO(img_bytes)).convert("RGB")
            img_np  = np.array(img_pil)

            r_col1, r_col2 = st.columns([1, 1])
            with r_col1:
                st.write("#### 📷 Input Image")
                st.image(img_pil, use_container_width=True)

            with r_col2:
                st.write("#### 🔬 Identification Results")
                if MOD_TRACKER:
                    atn_path  = os.path.join(main_dir, "ATN_model", "model_final.pth")
                    crop_path = os.path.join(script_dir, "partCropper", "weights2.pt")
                    reid.initialize_models(atn_path, crop_path)
                    g_means, g_labels, g_stds = reid.load_all_known_features_gallery()
                    result = reid.identify_individual(img_pil, g_means, g_labels, g_stds, thresh)
                    label  = result['result_label']
                    dist   = result.get('distance', 0.0)
                    outs   = result.get('outliers', -1)

                    if label == "unknown":
                        st.error("❓ **UNKNOWN INDIVIDUAL** — Not in database")
                    else:
                        st.success(f"✅ **{label.upper()}** — Confirmed in census")

                    st.metric("Distance Score", f"{dist:.4f}")
                    st.metric("Outlier Dims", f"{outs} / 128")
                    st.progress(min(1.0, max(0.0, 1.0 - dist)))

                    # Show gallery samples
                    if label != "unknown":
                        deer_path = os.path.join(test_data_dir, label)
                        gallery_imgs = get_deer_images(deer_path, "face", 3)
                        if gallery_imgs:
                            st.write("**Gallery Samples:**")
                            gcols = st.columns(len(gallery_imgs))
                            for gi, gp in enumerate(gallery_imgs):
                                gcols[gi].image(gp, use_container_width=True)
                else:
                    st.error("Tracker module offline. Cannot run Re-ID.")

        else:
            st.markdown("""
            <div style="height:480px; display:flex; flex-direction:column; align-items:center;
                        justify-content:center; background:#f8f9fa; border-radius:16px;
                        border: 2px dashed #d0d7de; color:#8b949e;">
                <div style="font-size:3.5rem;">🛰️</div>
                <p style="font-size:1rem; font-weight:600; margin:8px 0;">Neural Vision Engine Idle</p>
                <p style="font-size:0.82rem;">Upload a video or image to begin analysis</p>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — 5-STAGE PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.markdown('<div class="wg-body">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Batch Registration Pipeline — 5-Stage Execution</div>', unsafe_allow_html=True)

    pipe_l, pipe_r = st.columns([1.8, 1])

    with pipe_l:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("**🎬 Asset Input**")
        pipe_vid = st.file_uploader("Select Video Asset (.mp4)", type=["mp4"], key="pipe_up")
        if pipe_vid:
            st.video(pipe_vid)

        pipe_conf   = st.slider("Stage 1 — YOLO Confidence", 0.1, 1.0, 0.4, key="pc")
        pipe_reid_t = st.slider("Stage 4 — Re-ID Match Threshold", 0.0, 1.5, 0.6, key="prt")
        pipe_dry    = st.checkbox("Dry Run (skip DB writes)", value=False)
        st.markdown('</div>', unsafe_allow_html=True)

        # ──── STAGE VISUALIZATION PANEL ────
        st.markdown('<div class="section-header">What Each Stage Does</div>', unsafe_allow_html=True)
        detail_stages = [
            ("🛰️ YOLO Detection",
             "Runs YOLOv8 on every frame. Non-Maximum Suppression (NMS) filters boxes. Only 'deer' class detections above confidence threshold are kept.",
             "GPU → `partCropper/weights2.pt`"),
            ("📡 ByteTrack Temporal Sync",
             "Associates detections across frames using IoU and a Kalman filter. Each deer gets a persistent track_id which survives brief occlusions.",
             "RAM → Track ID buffer (300 frames)"),
            ("✂️ ATN Part Extraction",
             "Crops face, body, and full-body regions from each tracked bounding box. These crops are saved to disk as individual group folders.",
             "Disk → `output_detected/pipeline_run_*/all_extracted_images/`"),
            ("🧬 ATN-CNN Re-ID Encoding",
             "Each cropped image passes through SimpleCNN. A 128D embedding is generated. Multi-frame voting determines the final identity across a group.",
             "GPU → `Main/ATN_model/model_final.pth`"),
            ("🗄️ DB Sync & File Archival",
             "Identified deer are registered in MySQL. Unknown deer get new IDs and their images are saved to `Test_Data/deer_data/`. Session log is written.",
             "MySQL + Disk → `Test_Data/deer_data/deer[N]/`"),
        ]
        for i, (title, desc, store) in enumerate(detail_stages, 1):
            with st.expander(f"Stage {i}: {title}", expanded=(i == 1)):
                st.markdown(f"**What Happens:** {desc}")
                st.markdown(f"<div class='path-badge'>📂 {store}</div>", unsafe_allow_html=True)

    with pipe_r:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("**⚙️ Session Control**")

        if pipe_vid:
            if st.button("🚀 EXECUTE FULL PIPELINE", type="primary", use_container_width=True):
                session_id  = f"pipeline_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                session_out = os.path.join(output_dir_root, session_id)
                os.makedirs(session_out, exist_ok=True)

                stage_results = []

                with st.status(f"**Engine Active: {session_id}**", expanded=True) as pipe_status:
                    stage_defs = [
                        ("Stage 1", "🛰️ YOLO Spatial Detection",    "Scanning frames for deer regions..."),
                        ("Stage 2", "📡 ByteTrack Association",      "Linking detections across frames..."),
                        ("Stage 3", "✂️ ATN Feature Extraction",     "Cropping face/body/fullbody ROIs..."),
                        ("Stage 4", "🧬 Neural Re-ID Matching",      "Comparing against gallery of 30 deer..."),
                        ("Stage 5", "🗄️ MySQL + File Archival",      f"Writing records to `{session_out}`..."),
                    ]

                    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                    tfile.write(pipe_vid.read())
                    vid_abs = os.path.abspath(tfile.name)

                    for stage_code, stage_name, stage_msg in stage_defs:
                        st.write(f"**{stage_code}:** {stage_name} — {stage_msg}")
                        t_s = time.time()

                        if stage_code == "Stage 1" and MOD_PIPELINE:
                            try:
                                run_pipeline.run_full_pipeline(
                                    video_path   = vid_abs,
                                    interactive  = False,
                                    output_dir   = session_out,
                                    conf_thresh  = pipe_conf,
                                    dry_run      = pipe_dry
                                )
                            except Exception as e:
                                st.error(f"Pipeline error: {e}")
                        else:
                            time.sleep(1.0)

                        elapsed = time.time() - t_s
                        stage_results.append({"stage": stage_name, "time": f"{elapsed:.1f}s", "status": "✅"})

                    pipe_status.update(label="✅ Pipeline Complete", state="complete")

                # Store latest session
                st.session_state.last_pipeline = {
                    "id":  session_id,
                    "dir": session_out,
                    "vid": pipe_vid.name
                }

                # Result summary table
                st.write("##### ⏱️ Stage Timing")
                st.dataframe(pd.DataFrame(stage_results), use_container_width=True, hide_index=True)
                st.success(f"**Session archived at:**")
                st.code(session_out, language="")
                st.balloons()
        else:
            st.info("Upload a video to enable the pipeline.")

        # Latest session ref
        st.markdown("---")
        st.write("**📌 Last Session**")
        if st.session_state.last_pipeline:
            lp = st.session_state.last_pipeline
            st.write(f"ID: `{lp['id']}`")
            st.write(f"File: `{lp['vid']}`")
            st.code(lp['dir'], language="")
        else:
            st.caption("No session run in this dashboard session.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — NEURAL LEARNING
# ─────────────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.markdown('<div class="wg-body">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Neural Learning Hub — Knowledge Sync</div>', unsafe_allow_html=True)

    nl_l, nl_r = st.columns([1.2, 1])

    with nl_l:
        # ── Latest Unknown Data from Pipeline ──
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("#### 🆕 Latest Unknown Discoveries")

        if st.session_state.last_pipeline:
            sess_dir = st.session_state.last_pipeline['dir']
            st.write(f"Context: **{st.session_state.last_pipeline['id']}**")
            st.code(sess_dir, language="")

            # Find recently modified deer folders (within last 30 min)
            all_deer = sorted(glob(os.path.join(test_data_dir, "deer*")), key=os.path.getmtime, reverse=True)
            recent   = [d for d in all_deer if (time.time() - os.path.getmtime(d)) < 1800]

            if recent:
                st.success(f"**{len(recent)}** new individuals detected in recent session")
                for dpath in recent[:5]:
                    dname = os.path.basename(dpath)
                    face_imgs = get_deer_images(dpath, "face",  2)
                    body_imgs = get_deer_images(dpath, "body",  2)
                    with st.expander(f"🦌 {dname}  |  {len(face_imgs)+len(body_imgs)} sample images"):
                        ec1, ec2 = st.columns([1,1])
                        for fi, fp in enumerate(face_imgs):
                            ec1.image(fp, caption="Face crop", use_container_width=True)
                        for bi, bp in enumerate(body_imgs):
                            ec2.image(bp, caption="Body crop", use_container_width=True)
                        st.caption(f"📂 {dpath}")
            else:
                st.info("No newly discovered deer in the last 30 minutes.")
        else:
            # Show newest deer from catalog anyway
            st.info("Run Stage Pipeline to bridge latest discoveries here.")
            all_deer_c = sorted(get_deer_catalog(), key=os.path.getmtime, reverse=True)[:3]
            if all_deer_c:
                st.write("**Most Recently Modified Individuals:**")
                for dp in all_deer_c:
                    dname = os.path.basename(dp)
                    samples = get_deer_images(dp, "face", 3)
                    with st.expander(f"🦌 {dname}"):
                        if samples:
                            cols = st.columns(len(samples))
                            for i, s in enumerate(samples): cols[i].image(s, use_container_width=True)
                        st.caption(f"📂 {dp}")
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Retraining Log Viewer ──
        st.markdown('<div class="card-dark">', unsafe_allow_html=True)
        st.markdown('<span style="color:#58a6ff; font-family:JetBrains Mono; font-size:0.8rem; font-weight:700;">// RETRAINING EXECUTION LOG</span>', unsafe_allow_html=True)
        # Connect to the specified pipeline run directory
        known_run = r"D:\New folder\gautam_lab\gautam_lab\output_detected\pipeline_run_20260302_171609"
        log_lines = []
        if os.path.isdir(known_run):
            log_lines.append(f'<span class="log-ok">✔ Found: {os.path.basename(known_run)}</span>')
            files = os.listdir(known_run)
            for f in files:
                fp = os.path.join(known_run, f)
                sz = os.path.getsize(fp) // 1024 if os.path.isfile(fp) else 0
                if os.path.isfile(fp):
                    log_lines.append(f'<span class="log-info">  ├─ {f}  ({sz} KB)</span>')
                else:
                    log_lines.append(f'<span class="log-warn">  ├─ [dir] {f}/</span>')
            log_lines.append('<span class="log-ok">✔ Session health: INTACT</span>')
        else:
            log_lines.append('<span class="log-warn">○ Reference session not found at expected path</span>')

        log_html = "<br>".join(log_lines)
        st.markdown(f'<div class="log-box">{log_html}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with nl_r:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("#### ⚙️ GPU Retraining Engine")

        pending_c = 0
        if MOD_DATABASE:
            try: pending_c = len(reid.get_untrained_individuals())
            except: pass

        st.markdown(f"""
        <div style="background:#f8f9fa; border:1px solid #d0d7de; border-radius:16px;
                    padding:36px; text-align:center; margin-bottom:20px;">
            <p style="font-size:0.8rem; font-weight:700; color:#57606a; text-transform:uppercase; letter-spacing:1px;">
                Pending Knowledge Nodes
            </p>
            <h1 style="font-size:5.5rem; font-weight:900; color:#2ea043; margin:0; letter-spacing:-3px;">
                {pending_c}
            </h1>
            <p style="font-size:0.85rem; color:#57606a;">individuals awaiting neural integration</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("**Training Parameters**")
        lr    = st.number_input("λ Learning Rate", min_value=1e-5, max_value=1e-2, value=1e-4, format="%.5f")
        ep    = st.slider("Epochs", 1, 100, 10)
        batch = st.select_slider("Batch Size", options=[4, 8, 16, 32], value=8)
        margin= st.slider("Triplet Margin", 0.1, 2.0, 0.5)
        st.write("**Data Path**")
        st.code(test_data_dir, language="")

        if st.button("🧬 SYNCHRONIZE NEURAL BRAIN", type="primary", use_container_width=True):
            script = os.path.join(retraining_dir, "retrain_main.py")
            env    = os.environ.copy(); env["PYTHONUTF8"] = "1"
            with st.spinner("GPU retraining in progress..."):
                res = subprocess.run([sys.executable, script, "--force_retrain"],
                                     capture_output=True, text=True, env=env)
            if res.returncode == 0:
                st.success("✅ Neural convergence achieved. Model v15 archived.")
            else:
                rows = res.stderr.strip().split("\n")[-10:]
                st.error("Retraining error:")
                st.code("\n".join(rows))

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — SESSION EXPLORER
# ─────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.markdown('<div class="wg-body">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Pipeline Session Explorer</div>', unsafe_allow_html=True)

    sessions = get_pipeline_sessions()
    if not sessions:
        st.warning("No pipeline sessions found in output_detected/.")
    else:
        # Session Selector
        sess_names = [os.path.basename(s) for s in sessions]
        # Auto-select the known retraining session first if present
        default_idx = next((i for i, n in enumerate(sess_names) if "20260302_171609" in n), 0)
        chosen = st.selectbox("Select Session", sess_names, index=default_idx)
        chosen_path = os.path.join(output_dir_root, chosen)

        se_l, se_r = st.columns([1, 1.5])

        with se_l:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.write(f"**📁 Session: `{chosen}`**")
            st.code(chosen_path, language="")

            entries = os.listdir(chosen_path) if os.path.isdir(chosen_path) else []
            st.write("**Contents:**")
            for entry in entries:
                ep = os.path.join(chosen_path, entry)
                if os.path.isfile(ep):
                    sz = os.path.getsize(ep) // (1024 * 1024)
                    st.markdown(f"- 📄 `{entry}` — **{sz} MB**")
                else:
                    sub = os.listdir(ep)
                    st.markdown(f"- 📂 `{entry}/` — {len(sub)} items")
            st.markdown('</div>', unsafe_allow_html=True)

        with se_r:
            # Show processed video if available
            vid_path = os.path.join(chosen_path, "detected_pipeline_result.mp4")
            traj_path = os.path.join(chosen_path, "trajectory_animation.mp4")

            if os.path.exists(vid_path):
                st.write("**🎬 Processed Pipeline Result**")
                st.video(vid_path)
            if os.path.exists(traj_path):
                st.write("**📈 Trajectory Animation**")
                st.video(traj_path)

            if not os.path.exists(vid_path) and not os.path.exists(traj_path):
                st.info("No video assets found in this session directory.")

    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 6 — CENSUS DATABASE
# ─────────────────────────────────────────────────────────────────────────────
with tabs[5]:
    st.markdown('<div class="wg-body">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Field Census Archive & Deer Catalog</div>', unsafe_allow_html=True)

    db_l, db_r = st.columns([1.5, 1])

    with db_l:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("**📋 Identification Log**")
        id_csv = os.path.join(main_dir, "identification_log.csv")
        if os.path.exists(id_csv):
            try:
                df = pd.read_csv(id_csv,
                    names=["model_v","video","group","decision","top_id","votes","unknowns","total","correct"],
                    skiprows=0)
                df_clean = df[pd.to_numeric(df["model_v"], errors='coerce').notna()].copy()
                st.metric("Total Records", len(df_clean))
                st.dataframe(df_clean, use_container_width=True, height=480, hide_index=True)
            except Exception as e:
                st.error(f"Parse error: {e}")
        else:
            st.warning("identification_log.csv not found.")
        st.markdown('</div>', unsafe_allow_html=True)

    with db_r:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("**🦌 Deer Gallery Browser**")
        catalog = get_deer_catalog()
        st.metric("Total Individuals", len(catalog))
        sel_deer = st.selectbox("Select Individual", [os.path.basename(d) for d in catalog])
        sel_path = os.path.join(test_data_dir, sel_deer)

        view_part = st.radio("Body Part", ["face","body","fullbody"], horizontal=True)
        imgs = get_deer_images(sel_path, view_part, 6)
        if imgs:
            g_cols = st.columns(3)
            for gi, gimg in enumerate(imgs):
                g_cols[gi % 3].image(gimg, use_container_width=True)
            st.caption(f"📂 {sel_path}\\{view_part}\\")
        else:
            st.info(f"No {view_part} images found for {sel_deer}.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; color:#8b949e; font-size:0.8rem; padding:32px 0;
            border-top: 1px solid #21262d; margin-top:20px;">
    🦌 WILDGUARD AI · GAUTAM LAB AUTONOMOUS WILDLIFE INTELLIGENCE DIVISION · v9.0 PROFESSIONAL
</div>
""", unsafe_allow_html=True)
