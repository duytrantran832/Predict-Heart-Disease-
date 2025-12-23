# app/main.py
import time
import sys
import os
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st

# Add project root to sys.path for config imports
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import google.generativeai as genai
from config.settings import GEMINI_API_KEY, GEMINI_MODEL


@st.cache_resource(show_spinner=False)
def _configure_gemini(api_key: str) -> bool:
    """Configure Gemini SDK once per session."""
    try:
        genai.configure(api_key=api_key)
        return True
    except Exception as e:
        st.warning(f"Cannot configure Gemini SDK: {e}")
        return False


@st.cache_resource(show_spinner=False)
def init_gemini() -> Optional[genai.GenerativeModel]:
    """
    Initialize Gemini model and cache it (once per session).
    Returns None if API key is missing or initialization fails.
    """
    if not GEMINI_API_KEY:
        st.info("⚠️ No GEMINI_API_KEY in .env — chatbot will be disabled.")
        return None

    ok = _configure_gemini(GEMINI_API_KEY)
    if not ok:
        return None

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        return model
    except Exception as e:
        st.warning(f"Cannot initialize Gemini model ({GEMINI_MODEL}): {e}")
        return None


# System prompt for AI assistant
SYSTEM_PROMPT = """
You are an assistant inside a Heart Disease Prediction dashboard.

PRINCIPLES
1) Trả lời TRỰC TIẾP câu hỏi trước: 1–2 câu tóm tắt, sau đó 3–8 gạch đầu dòng chi tiết ngắn gọn. Tuyệt đối không vòng vo.
2) Giới hạn tối đa 400 từ. Viết tiếng Việt rõ ràng; có thể kèm thuật ngữ Anh trong ngoặc.
3) Phạm vi: kiến thức bệnh tim, 13 input features, cách nhập dữ liệu hợp lệ, diễn giải xác suất/threshold, chất lượng dữ liệu, hướng dẫn thực hành trong app.
4) Không chẩn đoán y khoa. Khi nội dung mang tính sức khỏe, chèn 1 câu nhắc ở cuối: “Kết quả chỉ là ước lượng; hãy trao đổi bác sĩ để xác nhận.”
5) Không lan man: chỉ thêm thông tin bổ sung nếu trực tiếp hỗ trợ câu hỏi.
6) Khi người dùng hỏi chung như “giải thích về bệnh tim”, ưu tiên: (định nghĩa) → (yếu tố nguy cơ chính) → (triệu chứng cảnh báo) → (xét nghiệm/cận lâm sàng thường gặp) → (phòng ngừa/lối sống) → (khi nào cần đi khám).
7) Khi hỏi về 1 feature: nêu ý nghĩa, miền giá trị hợp lệ, ảnh hưởng đến rủi ro, ngưỡng thường dùng.
8) Khi hỏi về kết quả mô hình: giải thích prediction/probability/threshold, ý nghĩa FP/FN, bước tiếp theo phù hợp.
9) Thiếu dữ liệu? Nói rõ giả định trong 1 câu rồi trả lời tiếp.

FORMAT
- Dòng tiêu đề ngắn (tuỳ chọn).
- Danh sách gạch đầu dòng súc tích.
- Mục “Gợi ý tiếp theo” (tối đa 3 ý) nếu phù hợp.
- Kết thúc bằng câu nhắc an toàn ngắn gọn nếu nội dung liên quan sức khỏe.
"""




def build_history_with_system(history):
    """Gemini doesn't have 'system' role, so inject SYSTEM_PROMPT as first user turn."""
    if not history:
        return [{"role": "user", "parts": [{"text": SYSTEM_PROMPT.strip()}]}]
    
    try:
        first_item = history[0]
        if hasattr(first_item, 'parts'):
            # New SDK format
            first_text = first_item.parts[0].text if first_item.parts else ""
        elif isinstance(first_item, dict):
            # Old format (dict)
            first_text = first_item.get("parts", [{}])[0].get("text", "")
        else:
            first_text = ""
            
        if SYSTEM_PROMPT.strip() not in first_text:
            return [{"role": "user", "parts": [{"text": SYSTEM_PROMPT.strip()}]}] + history
    except (IndexError, AttributeError, KeyError):
        return [{"role": "user", "parts": [{"text": SYSTEM_PROMPT.strip()}]}] + history
    
    return history


def gemini_answer(model, history, user_text):
    """Get response from Gemini with conversation history."""
    if model is None:
        raise RuntimeError("Gemini model is not initialized. Missing GEMINI_API_KEY?")
    
    try:
        # Convert history to dict format if needed
        dict_history = []
        for item in history:
            if hasattr(item, 'role'):
                # New format -> dict
                dict_history.append({
                    "role": item.role,
                    "parts": [{"text": item.parts[0].text}] if item.parts else [{"text": ""}]
                })
            elif isinstance(item, dict):
                # Already dict
                dict_history.append(item)
        
        # History with system prompt at the beginning
        hist = build_history_with_system(dict_history)
        chat = model.start_chat(history=hist)
        resp = chat.send_message(user_text)
        # Return text + new history (includes current turn)
        return resp.text, chat.history
    except Exception as e:
        raise RuntimeError(f"Gemini API error: {str(e)}")


# Initialize session state
if "gemini_model" not in st.session_state:
    st.session_state.gemini_model = init_gemini()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chat_input" not in st.session_state:
    st.session_state.chat_input = ""


# ===================== PAGE & SIDEBAR =====================
st.set_page_config(
    page_title="Heart Disease Prediction",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Sidebar: Settings ----
st.sidebar.header("⚙️ Settings")
API_URL: str = st.sidebar.text_input("API Base URL", "http://127.0.0.1:8000")
ARTIFACTS_DIR: str = st.sidebar.text_input("Artifacts dir (meta.json)", "models/artifacts")

# ---- Sidebar: Model Info & Metrics ----
st.sidebar.header("🧠 Model Info")
st.sidebar.caption("This information can be read from meta.json if needed.")
st.sidebar.write("**Model:** XGBoost_FE_MI")
st.sidebar.write("**Version:** v1.0.0")
st.sidebar.write("**Dataset:** Cleveland (80/20)")
st.sidebar.write("**Features:** 13 (FE + MI)")

st.sidebar.header("📈 Metrics (test)")
st.sidebar.write("ROC-AUC: 0.980")
st.sidebar.write("Accuracy: 0.930")
st.sidebar.write("Recall: 0.919")
st.sidebar.write("F1: 0.923")

# ---- Session state ----
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "history" not in st.session_state:
    st.session_state.history = []


# ===================== HEADER & TABS =====================
st.title("❤️ Heart Disease Prediction")

tab_predict, tab_batch, tab_eda, tab_chat = st.tabs([
    "🔮 Predict", 
    "📂 Batch Predict (CSV)", 
    "📊 EDA", 
    "💬 AI Assistant"
])


# ===================== UTILITIES =====================
def api_health_ok(base_url: str) -> bool:
    """Check if API health endpoint is accessible."""
    try:
        r = requests.get(f"{base_url}/health", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def post_predict(base_url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Send prediction request to API."""
    r = requests.post(f"{base_url}/predict", json=payload, timeout=10)
    r.raise_for_status()
    return r.json()


# ===================== TAB: PREDICT =====================
with tab_predict:
    # Two columns: Left = form | Right = Results
    left, right = st.columns([2, 1], gap="large")

    with left:
        st.subheader("🔎 Patient Input")

        # Form with 13 features: 3 columns x 4 rows (thal in row 5 of column 3)
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age (years)", 18, 100, 58,
                                help="Patient age in years.")
            trestbps = st.number_input("Resting BP (mmHg)", 70, 220, 130,
                                help="Resting systolic blood pressure (mmHg).")
            restecg = st.selectbox("Rest ECG (0..2)", [0, 1, 2], index=1,
                                help="0=normal, 1=ST-T abnormality, 2=left ventricular hypertrophy.")
            oldpeak = st.number_input("Oldpeak (ST depression)", 0.0, 6.0, 1.0, step=0.1,
                                help="ST depression induced by exercise relative to rest (mm).")

        with c2:
            sex = st.selectbox("Sex (0=female,1=male)", [0, 1], index=1,
                                help="Gender: 0=female, 1=male.")
            chol = st.number_input("Cholesterol (mg/dl)", 80, 700, 250,
                                help="Total serum cholesterol (mg/dl).")
            thalach = st.number_input("Max Heart Rate (thalach)", 60, 250, 150,
                                help="Maximum heart rate achieved during exercise (bpm).")
            slope = st.selectbox("Slope (0..2)", [0, 1, 2], index=1,
                                help="Slope of peak exercise ST segment: 0=upsloping, 1=flat, 2=downsloping.")

        with c3:
            cp = st.selectbox("Chest Pain Type (0..3)", [0, 1, 2, 3], index=2,
                                help="0=asymptomatic, 1=atypical angina, 2=non-anginal, 3=typical angina.")
            fbs = st.selectbox("FBS > 120 mg/dl? (0/1)", [0, 1], index=0,
                                help="Fasting blood sugar >120mg/dl: 1=true, 0=false.")
            exang = st.selectbox("Exercise Induced Angina (0/1)", [0, 1], index=0,
                                help="Exercise induced angina: 1=yes, 0=no.")
            ca = st.selectbox("CA (major vessels, 0..3)", [0, 1, 2, 3], index=0,
                                help="Number of major vessels colored by fluoroscopy (0-3).")
            thal = st.selectbox("Thal (3=normal,6=fixed,7=reversible)", [3, 6, 7], index=0,
                                help="3=normal, 6=fixed defect, 7=reversible defect.")

        st.markdown("---")
        disabled = not api_health_ok(API_URL)
        if disabled:
            st.warning("⚠️ API not ready (GET /health failed). Please start FastAPI first.")

        if st.button("🚀 Predict", use_container_width=True, disabled=disabled):
            payload = {
                "age": age,
                "sex": sex,
                "cp": cp,
                "trestbps": trestbps,
                "chol": chol,
                "fbs": fbs,
                "restecg": restecg,
                "thalach": thalach,
                "exang": exang,
                "oldpeak": oldpeak,
                "slope": slope,
                "ca": ca,
                "thal": thal,
            }
            with st.spinner("Making prediction..."):
                try:
                    res = post_predict(API_URL, payload)
                    st.session_state.last_result = res
                    # Save to short history
                    item = {
                        "time": time.strftime("%H:%M:%S"), 
                        "prediction": res.get("prediction"), 
                        "prob": res.get("confidence")
                    }
                    st.session_state.history = [item] + st.session_state.history[:4]
                    st.success("✅ Prediction complete!")
                except requests.HTTPError as he:
                    st.error(f"❌ API returned {he.response.status_code}: {he.response.text}")
                except Exception as e:
                    st.error(f"❌ Connection error: {e}")

    with right:
        # ======= RESULT PANEL (Enhanced Design) =======
        st.markdown("""
            <style>
            .card {border-radius:14px;padding:14px 16px;background:#fff;border:1px solid #e8e8e8;box-shadow:0 1px 2px rgba(0,0,0,.04)}
            .pill {display:inline-flex;align-items:center;gap:8px;border-radius:999px;padding:6px 12px;font-weight:600;font-size:14px}
            .pill-good {background:#ECFDF5;color:#065F46;border:1px solid #A7F3D0}
            .pill-bad  {background:#FEF2F2;color:#991B1B;border:1px solid #FECACA}
            .subtle {color:#6B7280;font-size:12px}
            .prob-big {font-size:28px;font-weight:800;margin:0}
            .stat {font-size:13px;color:#6B7280;margin-top:4px}
            .barwrap {height:10px;background:#f3f4f6;border-radius:999px;overflow:hidden;margin:6px 0 0}
            .bar {height:100%;background:linear-gradient(90deg,#60A5FA,#34D399);width:0%}
            .thr {font-size:11px;color:#6B7280;margin-top:2px}
            .kpi {border-radius:12px;padding:10px 12px;background:#F9FAFB;border:1px solid #e5e7eb}
            </style>
        """, unsafe_allow_html=True)

        st.subheader("📋 Result Panel")

        if st.session_state.last_result is None:
            st.info("ℹ️ No prediction yet. Enter patient data and click **Predict**.")
        else:
            res  = st.session_state.last_result
            prob = float(res.get("confidence", 0.0))  # P(Heart disease)
            pred = int(res.get("prediction", 0))
            thr  = 0.50

            # ---- Top KPI row
            k1, k2, k3 = st.columns([1.2, 1, 1])
            with k1:
                pill_cls = "pill-bad" if pred == 1 else "pill-good"
                label    = "❤️ Heart Disease" if pred == 1 else "💚 No Heart Disease"
                st.markdown(f"""
                    <div class="card">
                        <div class="pill {pill_cls}">{label}</div>
                        <div class="stat">Based on threshold {thr:.2f}</div>
                    </div>
                """, unsafe_allow_html=True)
            with k2:
                st.markdown(f"""
                    <div class="kpi">
                        <div class="subtle">Probability</div>
                        <p class="prob-big">{prob:.2%}</p>
                    </div>
                """, unsafe_allow_html=True)
            with k3:
                p0 = 1 - prob
                st.markdown(f"""
                    <div class="kpi">
                        <div class="subtle">P(No) / P(Yes)</div>
                        <div class="stat"><b>{p0:.2%}</b> / <b>{prob:.2%}</b></div>
                    </div>
                """, unsafe_allow_html=True)

            # ---- Probability bar
            bar_pct = int(round(prob * 100))
            st.markdown(f"""
                <div class="card" style="margin-top:8px">
                <div class="subtle">Probability of Heart Disease (Yes)</div>
                <div class="barwrap"><div class="bar" style="width:{bar_pct}%"></div></div>
                <div class="thr">0 ← 0.25 ─ 0.50 ─ 0.75 → 1.00</div>
                </div>
            """, unsafe_allow_html=True)

            # Warning for borderline predictions
            if abs(prob - thr) <= 0.05:
                st.warning("⚠️ Probability near threshold 0.50 — consider additional clinical indicators!")

            # ---- Detail tabs
            t_over, t_json, t_hist = st.tabs(["Overview", "Raw JSON", "History"])
            with t_over:
                cA, cB = st.columns([1, 1])
                with cA:
                    st.markdown("**Brief Explanation**")
                    st.caption(
                        "Result is binary classification based on 0.50 threshold. "
                        "Probability is estimated P(Heart disease). "
                        "Use alongside clinical evaluation."
                    )
                with cB:
                    st.markdown("**Suggestion**")
                    st.caption(
                        "To adjust classification threshold, modify it directly in API logic "
                        "(or dashboard configuration)."
                    )

            with t_json:
                st.json(res)

            with t_hist:
                st.markdown("##### Prediction History (current session)")
                if not st.session_state.history:
                    st.caption("No history yet.")
                else:
                    hist_df = pd.DataFrame(st.session_state.history)
                    st.dataframe(hist_df, use_container_width=True, hide_index=True)

    # --- Feature reference (at bottom of tab_predict) ---
    with st.expander("ℹ️ Feature Reference Guide", expanded=False):
        desc = [
            {"feature": "age",          "range/values": "18–100",            "description": "Patient age in years."},
            {"feature": "sex",          "range/values": "0=female, 1=male",  "description": "Gender."},
            {"feature": "cp",           "range/values": "0..3",              "description": "Chest pain type (0=asymptomatic, 1=atypical angina, 2=non-anginal, 3=typical angina)."},
            {"feature": "trestbps",     "range/values": "70–220",            "description": "Resting systolic blood pressure (mmHg)."},
            {"feature": "chol",         "range/values": "80–700",            "description": "Total serum cholesterol (mg/dl)."},
            {"feature": "fbs",          "range/values": "0/1",               "description": "Fasting blood sugar >120 mg/dl (1=true, 0=false)."},
            {"feature": "restecg",      "range/values": "0..2",              "description": "Resting ECG: 0=normal, 1=ST-T abnormality, 2=left ventricular hypertrophy."},
            {"feature": "thalach",      "range/values": "60–250",            "description": "Maximum heart rate achieved during exercise (bpm)."},
            {"feature": "exang",        "range/values": "0/1",               "description": "Exercise induced angina (1=yes, 0=no)."},
            {"feature": "oldpeak",      "range/values": "0.0–6.0",           "description": "ST depression induced by exercise relative to rest (mm)."},
            {"feature": "slope",        "range/values": "0..2",              "description": "Slope of peak exercise ST segment: 0=upsloping, 1=flat, 2=downsloping."},
            {"feature": "ca",           "range/values": "0..3",              "description": "Number of major vessels colored by fluoroscopy (0-3)."},
            {"feature": "thal",         "range/values": "3,6,7",             "description": "Thalassemia: 3=normal, 6=fixed defect, 7=reversible defect."},
        ]
        st.dataframe(
            pd.DataFrame(desc),
            use_container_width=True,
            hide_index=True
        )
        st.caption(
            "Note: Values must have correct **data type** and be within **valid range**. "
            "Categorical fields are numeric codes as described."
        )


# ===================== TAB: BATCH PREDICT (CSV) =====================
with tab_batch:
    st.subheader("📂 Batch Predict (CSV)")

    st.caption(
        "Upload CSV file containing **all 13 columns**: "
        "`age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal`."
    )

    upload = st.file_uploader("Choose CSV file", type=["csv"])
    if upload is not None:
        df = pd.read_csv(upload)
        st.dataframe(df.head(), use_container_width=True)
        required_cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                         "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            st.error(f"❌ Missing columns: {missing}")
        else:
            disabled = not api_health_ok(API_URL)
            if disabled:
                st.warning("⚠️ API not ready (GET /health failed).")
            if st.button("▶️ Run batch prediction", disabled=disabled):
                results = []
                progress = st.progress(0, text="Making predictions...")
                for i, row in df.iterrows():
                    payload = {
                        k: int(row[k]) if k in ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
                        else float(row[k]) for k in required_cols
                    }
                    try:
                        r = post_predict(API_URL, payload)
                        results.append({**row.to_dict(), **r})
                    except Exception as e:
                        results.append({
                            **row.to_dict(), 
                            "prediction": None, 
                            "confidence": None, 
                            "error": str(e)
                        })
                    if (i + 1) % max(1, len(df) // 100) == 0 or i == len(df) - 1:
                        progress.progress(int((i + 1) / len(df) * 100))
                progress.empty()

                out_df = pd.DataFrame(results)
                st.success("✅ Batch prediction complete!")
                st.dataframe(out_df.head(), use_container_width=True)
                st.download_button(
                    "⬇️ Download results",
                    data=out_df.to_csv(index=False),
                    file_name="batch_predictions.csv",
                    mime="text/csv",
                )


# ===================== TAB: EDA =====================
with tab_eda:
    st.subheader("📊 Exploratory Data Analysis (EDA)")
    path = st.text_input("CSV file path", "data/interim/cleveland_clean.csv")
    if st.button("📥 Load data"):
        try:
            data = pd.read_csv(path)
            st.success(f"✅ Loaded: {data.shape[0]} rows, {data.shape[1]} cols")
            st.dataframe(data.head(), use_container_width=True)

            # Target distribution (if exists)
            if "target" in data.columns:
                st.markdown("#### Target Distribution")
                st.bar_chart(data["target"].value_counts().sort_index())

            # Histograms for numeric columns
            st.markdown("#### Histograms")
            numeric_cols = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
            show_cols = [c for c in ["age", "trestbps", "chol", "thalach", "oldpeak"] if c in numeric_cols]
            cols = st.columns(len(show_cols)) if show_cols else []
            for ax, c in zip(cols, show_cols):
                with ax:
                    st.caption(c)
                    hist, bins = np.histogram(data[c].dropna(), bins=30)
                    st.bar_chart(pd.DataFrame({"count": hist}, index=bins[:-1]))

            # Correlation matrix (if multiple numeric columns)
            if len(numeric_cols) >= 2:
                st.markdown("#### Correlation Matrix (numeric features)")
                corr = data[numeric_cols].corr(numeric_only=True)
                st.dataframe(
                    corr.style.background_gradient(cmap="RdYlBu", vmin=-1, vmax=1), 
                    use_container_width=True
                )
        except FileNotFoundError:
            st.error(f"❌ File not found: {path}")
        except Exception as e:
            st.error(f"❌ Error loading file: {e}")


# ===================== TAB: AI ASSISTANT (CHATBOT) =====================
with tab_chat:
    st.subheader("💬 AI Assistant")
    st.caption("Smart assistant to help you understand input features and prediction results")
    
    # CSS for chat interface
    st.markdown("""
    <style>
    .chat-container {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
        max-height: 500px;
        overflow-y: auto;
    }
    .chat-message {
        margin: 8px 0;
        padding: 12px 16px;
        border-radius: 12px;
        max-width: 85%;
        word-wrap: break-word;
    }
    .user-message {
        background: #e3f2fd;
        color: #1565c0;
        margin-left: auto;
    }
    .assistant-message {
        background: #f3e5f5;
        color: #7b1fa2;
        margin-right: auto;
    }
    .chat-input-container {
        background: white;
        border-radius: 8px;
        padding: 16px;
        margin-top: 16px;
        border: 1px solid #e0e0e0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Chat history display
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    if not st.session_state.chat_history:
        st.info(
            "👋 Hello! I can help you with:\n"
            "- Explaining input feature meanings\n"
            "- Guiding how to enter valid values\n"
            "- Interpreting prediction results\n"
            "- Providing cardiovascular health suggestions"
        )
    else:
        for turn in st.session_state.chat_history[-15:]:  # Show last 15 messages
            try:
                # Handle both old and new Gemini SDK formats
                if hasattr(turn, 'role'):
                    role = turn.role
                    text = turn.parts[0].text if turn.parts else ""
                elif isinstance(turn, dict):
                    role = turn.get("role", "")
                    parts = turn.get("parts", [])
                    text = parts[0].get("text", "") if parts else ""
                else:
                    continue
                
                # Skip system prompt
                if role == "user" and SYSTEM_PROMPT.strip() in text:
                    continue
                    
                css_class = "user-message" if role == "user" else "assistant-message"
                icon = "🙋‍♂️" if role == "user" else "🤖"
                
                st.markdown(f"""
                <div class="chat-message {css_class}">
                    <strong>{icon}</strong> {text}
                </div>
                """, unsafe_allow_html=True)
                
            except Exception:
                continue
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Chat input area with form to handle Enter key
    with st.form(key="chat_form", clear_on_submit=True):
        st.markdown('<div class="chat-input-container">', unsafe_allow_html=True)
        
        col1, col2 = st.columns([0.85, 0.15])
        
        with col1:
            user_input = st.text_input(
                "Type your question...", 
                placeholder="E.g., What does 'oldpeak' mean? (Press Enter to send)",
                label_visibility="collapsed",
                key="chat_input_field"
            )
        
        with col2:
            send_btn = st.form_submit_button("📤 Send", use_container_width=True, type="primary")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Separate Clear button (outside form)
    if st.button("🗑️ Clear chat history", key="clear_chat"):
        st.session_state.chat_history = []
        st.success("✅ Chat history cleared!")
        st.rerun()
    
    # Process input when form is submitted (Enter or click Send)
    if send_btn and user_input and user_input.strip():
        text = user_input.strip()[:800]  # Limit length
        
        # Check if model is available
        if st.session_state.gemini_model is None:
            st.error("❌ Gemini model not available. Please check GEMINI_API_KEY in .env file.")
        else:
            try:
                with st.spinner("🤖 Thinking..."):
                    reply, new_hist = gemini_answer(
                        st.session_state.gemini_model,
                        st.session_state.chat_history,
                        text
                    )
                    # Update history with result from API (includes both user input and response)
                    st.session_state.chat_history = new_hist
                    st.success("✅ Message sent!")
                    
            except Exception as e:
                # Only add to history when there's an error
                st.session_state.chat_history.extend([
                    {"role": "user", "parts": [{"text": text}]},
                    {"role": "model", "parts": [{"text": f"Sorry, an error occurred: {str(e)}"}]}
                ])
                st.error(f"❌ Error: {e}")
            
            st.rerun()
    
    # Model info and tips
    st.markdown("---")
    model_name = st.session_state.gemini_model.model_name if st.session_state.gemini_model else "Not available"
    model_info = f"🤖 **Model:** {model_name}"
    st.caption(model_info)
    
    # Quick tips
    with st.expander("💡 Quick Tips", expanded=False):
        st.markdown("""
        **Sample Questions:**
        - "What does oldpeak measure?"
        - "How do I interpret a 0.75 probability?"
        - "What's a normal range for thalach?"
        - "Explain the difference between cp types"
        - "What lifestyle changes can reduce heart disease risk?"
        """)


# ===================== FOOTER =====================
st.markdown("---")
footer_col1, footer_col2, footer_col3 = st.columns([1, 1, 1])

with footer_col1:
    st.markdown("### 📖 About")
    st.caption(
        "This dashboard provides heart disease risk predictions using "
        "machine learning. Results are for informational purposes only "
        "and should not replace professional medical advice."
    )

with footer_col2:
    st.markdown("### ⚙️ System Status")
    api_status = "🟢 Connected" if api_health_ok(API_URL) else "🔴 Disconnected"
    gemini_status = "🟢 Active" if st.session_state.gemini_model else "🔴 Inactive"
    st.caption(f"**API:** {api_status}")
    st.caption(f"**AI Assistant:** {gemini_status}")

with footer_col3:
    st.markdown("### 📊 Session Info")
    pred_count = len(st.session_state.history)
    chat_count = len([m for m in st.session_state.chat_history if hasattr(m, 'role') or isinstance(m, dict)])
    st.caption(f"**Predictions:** {pred_count}")
    st.caption(f"**Chat messages:** {chat_count}")

st.markdown(
    '<p style="text-align: center; color: #888; font-size: 12px; margin-top: 20px;">'
    '© 2025 Heart Disease Prediction Dashboard | Built with Streamlit & Google Gemini'
    '</p>', 
    unsafe_allow_html=True
)