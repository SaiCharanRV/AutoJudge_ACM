import streamlit as st
import joblib
import numpy as np
import sys
import os

# Set page configuration must be the first Streamlit command
st.set_page_config(
    page_title="AutoJudge - Difficulty Predictor",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

sys.path.append("src")
from preprocessing import clean_text
from feature_extraction import get_extra_features

# Custom CSS for premium feel
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Hide Deploy Button */
    .stAppDeployButton {
        display: none;
    }
    
    /* Reduce top whitespace */
    .block-container {
        padding-top: 1rem !important; 
        padding-bottom: 1rem !important;
    }
    
    /* Hide Header */
    header {
        visibility: hidden;
    }
    
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    .stTextArea textarea {
        background-color: #ffffff;
        border-radius: 12px;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        transition: all 0.3s ease;
    }
    
    .stTextArea textarea:focus {
        border-color: #333333;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #333333 0%, #000000 100%);
        color: white;
        font-weight: 600;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        border: none;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4);
    }
    
    h1 {
        color: #1a1a1a;
        font-weight: 600;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.07);
        text-align: center;
        transition: transform 0.3s;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
    }
</style>
""", unsafe_allow_html=True)

# Load the trained intelligence
@st.cache_resource
def load_models():
    tfidf = joblib.load("data/processed/tfidf.pkl")
    clf = joblib.load("data/processed/classifier.pkl")
    reg = joblib.load("data/processed/regressor.pkl")
    return tfidf, clf, reg

tfidf, clf, reg = load_models()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/clouds/100/000000/code.png", width=120)
    st.title("AutoJudge")
    st.markdown("---")
    st.markdown("### 🧠 Intelligent Analysis")
    st.info("Uses **ExtraTrees Ensemble** learning to extract patterns from problem descriptions.")
    st.markdown("---")
    st.markdown("### 🛠️ How to use")
    st.markdown("""
    1. **Paste** the problem statement.
    2. **Add** Input/Output examples.
    3. **Click** Predict to see the magic!
    """)
    st.markdown("---")
   

# Helper function to navigate
def set_step(step):
    st.session_state.step = step

# Initialize Session State
if 'step' not in st.session_state:
    st.session_state.step = 1
if 'inputs' not in st.session_state:
    st.session_state.inputs = {"title": "", "desc": "", "inp": "", "out": ""}

# Main Content
st.title("⚖️ AutoJudge")
st.markdown("#### The AI-Powered Competitive Programming Assistant")

# Progress Indicator
step_cols = st.columns(3)
steps = ["1. Problem Details", "2. I/O Context", "3. Analysis"]
for i, s in enumerate(steps):
    if st.session_state.step == i + 1:
        step_cols[i].markdown(f"**⚫ {s}**")
    else:
        step_cols[i].markdown(f"<span style='color: #999'>{s}</span>", unsafe_allow_html=True)

st.markdown("---")

# Wizard Logic
with st.container():
    # STEP 1: Problem Details
    if st.session_state.step == 1:
        st.subheader("📝 Step 1: Describe the Problem")
        
        # Persist inputs
        st.session_state.inputs['title'] = st.text_input("Problem Title", value=st.session_state.inputs['title'], placeholder="e.g., Dijkstra's Shortest Path")
        st.session_state.inputs['desc'] = st.text_area("Problem Description", value=st.session_state.inputs['desc'], height=250, placeholder="Paste the full problem text here...", key="desc_input")
        
        col1, col2 = st.columns([3, 1])
        with col2:
            if st.button("Next: I/O Context ➡️"):
                if not st.session_state.inputs['desc']:
                    st.error("Please enter a description to proceed.")
                else:
                    set_step(2)
                    st.rerun()

    # STEP 2: Input/Output Context
    elif st.session_state.step == 2:
        st.subheader("🧩 Step 2: Input & Output Format")
        
        st.session_state.inputs['inp'] = st.text_area("Input Format", value=st.session_state.inputs['inp'], height=150, placeholder="e.g., First line contains integer T...")
        st.session_state.inputs['out'] = st.text_area("Output Format", value=st.session_state.inputs['out'], height=150, placeholder="e.g., Print the minimum cost...")
        
        c1, c2, c3 = st.columns([1, 2, 1])
        with c1:
            if st.button("⬅️ Back"):
                set_step(1)
                st.rerun()
        with c3:
            if st.button("Next: Analyze ➡️"):
                set_step(3)
                st.rerun()

    # STEP 3: Review & Predict
    elif st.session_state.step == 3:
        st.subheader("🚀 Step 3: Analysis")
        
        st.info("Ready to analyze! Review your inputs below:")
        with st.expander("View Problem Details", expanded=False):
            st.write(f"**Title:** {st.session_state.inputs['title']}")
            st.write(f"**Description:** {st.session_state.inputs['desc'][:200]}...")
            st.write(f"**Input:** {st.session_state.inputs['inp']}")
        
        c1, c2, c3 = st.columns([1, 2, 1])
        with c1:
            if st.button("⬅️ Edit Details"):
                set_step(2)
                st.rerun()
        
        with c3:
            predict_btn = st.button("✨ Run AutoJudge")

        # Prediction Logic
        if predict_btn:
            with st.spinner("🤖 Crunching numbers & analyzing patterns..."):
                import time
                time.sleep(0.5) 
                
                # Combine from session state
                full_text = (st.session_state.inputs['title'] or "") + " " + st.session_state.inputs['desc'] + " " + st.session_state.inputs['inp'] + " " + st.session_state.inputs['out']
                
                X_t = tfidf.transform([full_text]).toarray()
                X_m = get_extra_features(full_text).reshape(1, -1)
                X_f = np.hstack([X_t, X_m])
                
                # Store results in session state
                st.session_state.pred_class = clf.predict(X_f)[0].capitalize()
                st.session_state.pred_score = reg.predict(X_f)[0]
                st.session_state.show_results = True

        # Display Results if available
        if st.session_state.get('show_results', False):
            pred_class = st.session_state.pred_class
            pred_score = st.session_state.pred_score

            # Result Display
            st.markdown("---")
            params = {
                "Easy": ("linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%)", "#155724", "🧩"),
                "Medium": ("linear-gradient(135deg, #fff3cd 0%, #ffeeba 100%)", "#856404", "⚖️"),
                "Hard": ("linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%)", "#721c24", "🔥")
            }
            bg_grad, text_color, icon = params.get(pred_class, ("#e2e3e5", "#383d41", "❓"))
            
            r_col1, r_col2 = st.columns(2, gap="large")
            
            with r_col1:
                st.markdown(f"""
                <div class="metric-card" style="background: {bg_grad}; color: {text_color}; border: none;">
                    <h1 style="font-size: 3rem; margin:0; color: {text_color};">{icon}</h1>
                    <h2 style="margin:0; color: {text_color};">{pred_class}</h2>
                    <p style="margin:0; opacity: 0.8;">Predicted Class</p>
                </div>
                """, unsafe_allow_html=True)
            
            with r_col2:
                st.markdown(f"""
                <div class="metric-card">
                    <h1 style="font-size: 3rem; margin:0; color: #2c3e50;">{pred_score:.1f}<span style="font-size: 1rem; color: #7f8c8d;">/10</span></h1>
                    <h2 style="margin:0; color: #2c3e50;">Difficulty Score</h2>
                        <p style="margin:0; opacity: 0.8;">Regression Output</p>
                </div>
                """, unsafe_allow_html=True)
                st.progress(min(float(pred_score)/10.0, 1.0))
            
            if st.button("Start Over"):
                    st.session_state.inputs = {"title": "", "desc": "", "inp": "", "out": ""}
                    st.session_state.show_results = False # Reset results
                    set_step(1)
                    st.rerun()
