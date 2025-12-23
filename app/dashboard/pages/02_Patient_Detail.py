"""
👤 Patient Detail - Form nhập bệnh nhân / CSV → dự đoán + SHAP local
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path
from io import StringIO

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))

st.set_page_config(page_title="Patient Detail", page_icon="👤", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .prediction-card {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
    }
    
    .high-risk {
        background: linear-gradient(135deg, #FF6B6B, #FF8E8E);
        color: white;
    }
    
    .low-risk {
        background: linear-gradient(135deg, #4ECDC4, #6ED7D0);
        color: white;
    }
    
    .feature-input {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    
    .shap-explanation {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load trained model pipeline"""
    try:
        model_path = project_root / "models" / "artifacts" / "model_pipeline.joblib"
        if not model_path.exists():
            model_path = Path("d:/5/DAP/LAB1/models/artifacts/model_pipeline.joblib")
        
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"❌ Không thể load mô hình: {e}")
        return None

@st.cache_data
def load_metadata():
    """Load model metadata"""
    try:
        metadata_path = project_root / "models" / "artifacts" / "meta.json"
        if not metadata_path.exists():
            metadata_path = Path("d:/5/DAP/LAB1/models/artifacts/meta.json")
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        return metadata
    except Exception as e:
        st.error(f"❌ Không thể load metadata: {e}")
        return None

def get_feature_descriptions():
    """Get feature descriptions for user interface"""
    return {
        'age': ('Tuổi', 'năm', 'Tuổi của bệnh nhân (20-80)'),
        'sex': ('Giới tính', '', '0: Nữ, 1: Nam'),
        'cp': ('Loại đau ngực', '', '0: Không đau, 1: Đau thắt ngực, 2: Đau không điển hình, 3: Không triệu chứng'),
        'trestbps': ('Huyết áp nghỉ', 'mmHg', 'Huyết áp tâm thu khi nghỉ (90-200)'),
        'chol': ('Cholesterol', 'mg/dl', 'Cholesterol huyết thanh (100-600)'),
        'fbs': ('Đường huyết đói', '', '0: ≤120 mg/dl, 1: >120 mg/dl'),
        'restecg': ('Kết quả ECG nghỉ', '', '0: Bình thường, 1: Bất thường sóng ST-T, 2: Phì đại thất trái'),
        'thalach': ('Nhịp tim tối đa', 'bpm', 'Nhịp tim tối đa đạt được (60-220)'),
        'exang': ('Đau ngực khi gắng sức', '', '0: Không, 1: Có'),
        'oldpeak': ('ST depression', '', 'ST depression gây ra bởi gắng sức (0-6)'),
        'slope': ('Độ dốc ST', '', '0: Xuống, 1: Phẳng, 2: Lên'),
        'ca': ('Số mạch máu chính', '', 'Số mạch máu lớn được nhuộm màu (0-3)'),
        'thal': ('Thalassemia', '', '1: Bình thường, 2: Khuyết tật cố định, 3: Khuyết tật có thể phục hồi')
    }

def create_patient_form():
    """Create patient input form"""
    st.markdown("### 📝 Nhập thông tin bệnh nhân")
    
    feature_descriptions = get_feature_descriptions()
    patient_data = {}
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 👤 Thông tin cơ bản")
        
        patient_data['age'] = st.slider(
            "Tuổi", min_value=20, max_value=80, value=50,
            help=feature_descriptions['age'][2]
        )
        
        patient_data['sex'] = st.selectbox(
            "Giới tính", options=[0, 1], format_func=lambda x: "Nữ" if x == 0 else "Nam",
            help=feature_descriptions['sex'][2]
        )
        
        patient_data['cp'] = st.selectbox(
            "Loại đau ngực", options=[0, 1, 2, 3],
            format_func=lambda x: ["Không đau", "Đau thắt ngực", "Đau không điển hình", "Không triệu chứng"][x],
            help=feature_descriptions['cp'][2]
        )
        
        patient_data['trestbps'] = st.slider(
            "Huyết áp nghỉ (mmHg)", min_value=90, max_value=200, value=120,
            help=feature_descriptions['trestbps'][2]
        )
        
        patient_data['chol'] = st.slider(
            "Cholesterol (mg/dl)", min_value=100, max_value=600, value=200,
            help=feature_descriptions['chol'][2]
        )
        
        patient_data['fbs'] = st.selectbox(
            "Đường huyết đói", options=[0, 1],
            format_func=lambda x: "≤120 mg/dl" if x == 0 else ">120 mg/dl",
            help=feature_descriptions['fbs'][2]
        )
        
        patient_data['restecg'] = st.selectbox(
            "Kết quả ECG nghỉ", options=[0, 1, 2],
            format_func=lambda x: ["Bình thường", "Bất thường sóng ST-T", "Phì đại thất trái"][x],
            help=feature_descriptions['restecg'][2]
        )
    
    with col2:
        st.markdown("#### 🔬 Thông số y tế")
        
        patient_data['thalach'] = st.slider(
            "Nhịp tim tối đa (bpm)", min_value=60, max_value=220, value=150,
            help=feature_descriptions['thalach'][2]
        )
        
        patient_data['exang'] = st.selectbox(
            "Đau ngực khi gắng sức", options=[0, 1],
            format_func=lambda x: "Không" if x == 0 else "Có",
            help=feature_descriptions['exang'][2]
        )
        
        patient_data['oldpeak'] = st.slider(
            "ST depression", min_value=0.0, max_value=6.0, value=0.0, step=0.1,
            help=feature_descriptions['oldpeak'][2]
        )
        
        patient_data['slope'] = st.selectbox(
            "Độ dốc ST", options=[0, 1, 2],
            format_func=lambda x: ["Xuống", "Phẳng", "Lên"][x],
            help=feature_descriptions['slope'][2]
        )
        
        patient_data['ca'] = st.selectbox(
            "Số mạch máu chính", options=[0, 1, 2, 3],
            help=feature_descriptions['ca'][2]
        )
        
        patient_data['thal'] = st.selectbox(
            "Thalassemia", options=[1, 2, 3],
            format_func=lambda x: ["Bình thường", "Khuyết tật cố định", "Khuyết tật có thể phục hồi"][x-1],
            help=feature_descriptions['thal'][2]
        )
    
    return patient_data

def predict_patient(model, patient_data):
    """Make prediction for a single patient"""
    try:
        # Convert to DataFrame
        df = pd.DataFrame([patient_data])
        
        # Make prediction
        prediction = model.predict(df)[0]
        prediction_proba = model.predict_proba(df)[0]
        
        return {
            'prediction': prediction,
            'probability': prediction_proba[1],  # Probability of heart disease
            'confidence': max(prediction_proba)
        }
    except Exception as e:
        st.error(f"❌ Lỗi khi dự đoán: {e}")
        return None

def explain_prediction_shap(model, patient_data, sample_data=None):
    """Generate SHAP explanation for prediction"""
    try:
        # Convert patient data to DataFrame
        patient_df = pd.DataFrame([patient_data])
        
        # Get the classifier from pipeline
        classifier = model.named_steps['classifier']
        preprocessor = model.named_steps['preprocessor']
        
        # Preprocess patient data
        patient_processed = preprocessor.transform(patient_df)
        
        # Create SHAP explainer
        if hasattr(classifier, 'predict_proba'):
            # Use a small sample as background
            if sample_data is not None:
                background = preprocessor.transform(sample_data.sample(min(100, len(sample_data))))
            else:
                # Use patient data as background (not ideal but works)
                background = patient_processed
            
            # Create explainer
            explainer = shap.Explainer(classifier.predict_proba, background)
            shap_values = explainer(patient_processed)
            
            # Get feature names
            feature_names = []
            if hasattr(preprocessor.named_transformers_['num'], 'get_feature_names_out'):
                num_features = preprocessor.named_transformers_['num'].get_feature_names_out()
            else:
                num_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
            
            feature_names.extend(num_features)
            
            if 'cat' in preprocessor.named_transformers_:
                cat_features = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out()
                feature_names.extend(cat_features)
            
            # Get SHAP values for positive class
            if len(shap_values.values.shape) == 3:  # Multiple outputs
                shap_vals = shap_values.values[0][:, 1]  # Positive class
            else:
                shap_vals = shap_values.values[0]
            
            # Create feature importance dictionary
            feature_importance = dict(zip(feature_names, shap_vals))
            
            return feature_importance
            
    except Exception as e:
        st.warning(f"⚠️ Không thể tạo SHAP explanation: {e}")
        return None

def plot_shap_waterfall(shap_values, feature_names):
    """Create SHAP waterfall plot"""
    if shap_values is None:
        return None
    
    try:
        # Sort by absolute importance
        sorted_features = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
        
        features = [item[0] for item in sorted_features[:10]]  # Top 10
        values = [item[1] for item in sorted_features[:10]]
        
        # Create waterfall plot
        fig = go.Figure()
        
        colors = ['red' if v < 0 else 'green' for v in values]
        
        fig.add_trace(go.Bar(
            x=features,
            y=values,
            marker_color=colors,
            text=[f'{v:.3f}' for v in values],
            textposition='auto'
        ))
        
        fig.update_layout(
            title="SHAP Feature Importance (Top 10)",
            xaxis_title="Features",
            yaxis_title="SHAP Value",
            xaxis_tickangle=-45,
            height=500
        )
        
        return fig
        
    except Exception as e:
        st.error(f"❌ Lỗi tạo biểu đồ SHAP: {e}")
        return None

def process_csv_file(uploaded_file, model):
    """Process uploaded CSV file"""
    try:
        # Read CSV
        df = pd.read_csv(uploaded_file)
        
        # Check required columns
        required_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            st.error(f"❌ Thiếu các cột: {missing_cols}")
            return None
        
        # Make predictions
        predictions = model.predict(df[required_cols])
        probabilities = model.predict_proba(df[required_cols])[:, 1]
        
        # Add results to dataframe
        df['prediction'] = predictions
        df['probability'] = probabilities
        df['risk_level'] = ['Cao' if p > 0.5 else 'Thấp' for p in probabilities]
        
        return df
        
    except Exception as e:
        st.error(f"❌ Lỗi xử lý file CSV: {e}")
        return None

def main():
    st.title("👤 Patient Detail - Dự đoán bệnh tim cá nhân")
    
    # Load model
    model = load_model()
    metadata = load_metadata()
    
    if model is None or metadata is None:
        st.error("❌ Không thể load mô hình. Vui lòng train mô hình trước.")
        st.stop()
    
    # Tabs for different input methods
    tab1, tab2 = st.tabs(["📝 Nhập thủ công", "📁 Upload CSV"])
    
    with tab1:
        # Single patient prediction
        st.markdown("## 🔍 Dự đoán cho bệnh nhân đơn lẻ")
        
        # Patient form
        patient_data = create_patient_form()
        
        if st.button("🎯 Dự đoán nguy cơ bệnh tim", type="primary"):
            with st.spinner("Đang phân tích..."):
                # Make prediction
                result = predict_patient(model, patient_data)
                
                if result:
                    # Display prediction result
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        risk_class = "high-risk" if result['prediction'] == 1 else "low-risk"
                        risk_text = "CAO" if result['prediction'] == 1 else "THẤP"
                        risk_icon = "⚠️" if result['prediction'] == 1 else "✅"
                        
                        st.markdown(f"""
                        <div class="prediction-card {risk_class}">
                            <h2>{risk_icon} NGUY CƠ {risk_text}</h2>
                            <h3>Xác suất: {result['probability']:.1%}</h3>
                            <p>Độ tin cậy: {result['confidence']:.1%}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        # Risk gauge
                        fig = go.Figure(go.Indicator(
                            mode = "gauge+number+delta",
                            value = result['probability'] * 100,
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            title = {'text': "Nguy cơ bệnh tim (%)"},
                            delta = {'reference': 50},
                            gauge = {
                                'axis': {'range': [None, 100]},
                                'bar': {'color': "darkblue"},
                                'steps': [
                                    {'range': [0, 30], 'color': "lightgreen"},
                                    {'range': [30, 70], 'color': "yellow"},
                                    {'range': [70, 100], 'color': "red"}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 90
                                }
                            }
                        ))
                        fig.update_layout(height=300)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # SHAP Explanation
                    st.markdown("## 🔍 Giải thích dự đoán (SHAP)")
                    
                    try:
                        # Load sample data for SHAP background
                        data_path = project_root / "data" / "raw" / "Heart_disease.csv"
                        if not data_path.exists():
                            data_path = Path("d:/5/DAP/LAB1/data/raw/Heart_disease.csv")
                        
                        sample_data = pd.read_csv(data_path).sample(1000)  # Use sample for faster SHAP
                        
                        shap_values = explain_prediction_shap(model, patient_data, sample_data)
                        
                        if shap_values:
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                # SHAP waterfall plot
                                fig = plot_shap_waterfall(shap_values, list(patient_data.keys()))
                                if fig:
                                    st.plotly_chart(fig, use_container_width=True)
                            
                            with col2:
                                # Feature importance table
                                st.markdown("### 📊 Đóng góp của từng yếu tố")
                                
                                sorted_shap = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
                                
                                for feature, importance in sorted_shap:
                                    direction = "Tăng" if importance > 0 else "Giảm"
                                    color = "🔴" if importance > 0 else "🟢"
                                    st.write(f"{color} **{feature}**: {direction} nguy cơ ({importance:.3f})")
                            
                            # Explanation text
                            st.markdown(f"""
                            <div class="shap-explanation">
                                <h4>💡 Giải thích SHAP values:</h4>
                                <ul>
                                    <li><strong>Giá trị dương (+)</strong>: Tăng nguy cơ bệnh tim</li>
                                    <li><strong>Giá trị âm (-)</strong>: Giảm nguy cơ bệnh tim</li>
                                    <li><strong>Giá trị tuyệt đối lớn</strong>: Ảnh hưởng mạnh đến dự đoán</li>
                                </ul>
                                <p><strong>Kết luận:</strong> Mô hình dự đoán dựa trên sự kết hợp của tất cả các yếu tố trên.</p>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    except Exception as e:
                        st.warning(f"⚠️ Không thể tạo SHAP explanation: {e}")
                    
                    # Recommendations
                    st.markdown("## 💡 Khuyến nghị")
                    
                    if result['prediction'] == 1:
                        st.error("""
                        ### ⚠️ Nguy cơ cao - Cần chú ý:
                        - Tham khảo ý kiến bác sĩ tim mạch ngay
                        - Kiểm tra sức khỏe định kỳ
                        - Thay đổi lối sống: ăn uống lành mạnh, tập thể dục
                        - Kiểm soát huyết áp, cholesterol
                        - Tránh stress, hút thuốc
                        """)
                    else:
                        st.success("""
                        ### ✅ Nguy cơ thấp - Duy trì:
                        - Tiếp tục lối sống lành mạnh
                        - Tập thể dục đều đặn
                        - Ăn uống cân bằng
                        - Kiểm tra sức khỏe định kỳ
                        - Tránh các yếu tố nguy cơ
                        """)
    
    with tab2:
        # Batch prediction from CSV
        st.markdown("## 📁 Dự đoán hàng loạt từ file CSV")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Chọn file CSV chứa dữ liệu bệnh nhân",
            type=['csv'],
            help="File CSV cần có các cột: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal"
        )
        
        if uploaded_file is not None:
            # Process CSV
            result_df = process_csv_file(uploaded_file, model)
            
            if result_df is not None:
                st.success(f"✅ Đã xử lý {len(result_df)} bệnh nhân")
                
                # Summary statistics
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    high_risk_count = (result_df['prediction'] == 1).sum()
                    st.metric("Nguy cơ cao", high_risk_count)
                
                with col2:
                    low_risk_count = (result_df['prediction'] == 0).sum()
                    st.metric("Nguy cơ thấp", low_risk_count)
                
                with col3:
                    avg_probability = result_df['probability'].mean()
                    st.metric("Xác suất trung bình", f"{avg_probability:.1%}")
                
                # Results table
                st.markdown("### 📊 Kết quả chi tiết")
                
                # Add risk color coding
                def highlight_risk(row):
                    if row['risk_level'] == 'Cao':
                        return ['background-color: #ffebee'] * len(row)
                    else:
                        return ['background-color: #e8f5e8'] * len(row)
                
                styled_df = result_df.style.apply(highlight_risk, axis=1)
                st.dataframe(styled_df, use_container_width=True)
                
                # Download results
                csv = result_df.to_csv(index=False)
                st.download_button(
                    label="📥 Tải kết quả",
                    data=csv,
                    file_name="heart_disease_predictions.csv",
                    mime="text/csv"
                )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        ⚠️ <strong>Lưu ý quan trọng:</strong> Kết quả dự đoán chỉ mang tính chất tham khảo.<br>
        Vui lòng tham khảo ý kiến bác sĩ chuyên khoa để có chẩn đoán chính xác.
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()