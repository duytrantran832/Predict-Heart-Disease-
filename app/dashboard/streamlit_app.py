"""
Heart Disease Prediction Dashboard
Main Streamlit App - Entry Point
"""
import streamlit as st
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Page config
st.set_page_config(
    page_title="Heart Disease Prediction Dashboard",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #FF6B6B;
        margin-bottom: 1rem;
    }
    
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    
    .feature-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #FF6B6B;
        margin: 0.5rem 0;
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main dashboard page"""
    
    # Header
    st.markdown('<div class="main-header">❤️ Heart Disease Prediction Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Hệ thống dự đoán bệnh tim sử dụng Machine Learning & AI</div>', unsafe_allow_html=True)
    
    # Sidebar navigation info
    with st.sidebar:
        st.markdown("## 🧭 Điều hướng")
        st.markdown("""
        **Sử dụng menu bên trái để truy cập:**
        
        📊 **Overview** - Tổng quan dữ liệu
        
        👤 **Patient Detail** - Dự đoán cá nhân
        
        📈 **Model Metrics** - Đánh giá mô hình
        
        🔍 **XAI Explain** - Giải thích AI
        
        🤖 **Chatbot Gemini** - Tư vấn thông minh
        """)
        
        st.markdown("---")
        st.info("💡 **Chatbot**: API key được tự động load từ file .env")
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🎯 Tính năng chính</h3>
            <ul>
                <li><strong>Dự đoán chính xác:</strong> Sử dụng XGBoost với độ chính xác cao</li>
                <li><strong>Giải thích AI:</strong> SHAP values cho từng dự đoán</li>
                <li><strong>Phân tích tổng quan:</strong> EDA chi tiết về dữ liệu</li>
                <li><strong>Chatbot thông minh:</strong> Tư vấn bằng Gemini AI</li>
                <li><strong>Giao diện thân thiện:</strong> Dễ sử dụng cho mọi người</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>🔬 Công nghệ sử dụng</h3>
            <ul>
                <li><strong>Machine Learning:</strong> XGBoost, Random Forest</li>
                <li><strong>Explainable AI:</strong> SHAP, LIME</li>
                <li><strong>Frontend:</strong> Streamlit</li>
                <li><strong>Data Science:</strong> Pandas, NumPy, Scikit-learn</li>
                <li><strong>AI Chatbot:</strong> Google Gemini 2.5 pro</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Model metrics preview
    st.markdown("## 📊 Hiệu suất mô hình")
    
    try:
        # Load model metadata
        import json
        metadata_path = project_root / "models" / "artifacts" / "meta.json"
        
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <h4>🎯 Accuracy</h4>
                    <h2>{metadata['performance']['test_accuracy']:.3f}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <h4>🔍 Precision</h4>
                    <h2>{metadata['performance']['test_precision']:.3f}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <h4>📈 Recall</h4>
                    <h2>{metadata['performance']['test_recall']:.3f}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                <div class="metric-card">
                    <h4>⚖️ F1-Score</h4>
                    <h2>{metadata['performance']['test_f1_score']:.3f}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            # Model info
            st.markdown("### 🤖 Thông tin mô hình")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.info(f"**Mô hình:** {metadata['model_name']}")
            with col2:
                st.info(f"**Dữ liệu:** {metadata['data_shape'][0]:,} mẫu")
            with col3:
                st.info(f"**Features:** {len(metadata['features'])} đặc trưng")
                
        else:
            st.warning("⚠️ Không tìm thấy metadata mô hình. Vui lòng train mô hình trước.")
            
    except Exception as e:
        st.error(f"❌ Lỗi khi load metadata: {e}")
    
    # Quick start guide
    st.markdown("## 🚀 Hướng dẫn sử dụng")
    
    with st.expander("📖 Xem hướng dẫn chi tiết"):
        st.markdown("""
        ### 1. 📊 Overview
        - Xem thống kê tổng quan về dataset
        - Phân tích phân bố các yếu tố nguy cơ
        - Biểu đồ tương quan và insights
        
        ### 2. 👤 Patient Detail  
        - Nhập thông tin bệnh nhân
        - Upload file CSV cho nhiều bệnh nhân
        - Xem kết quả dự đoán và giải thích SHAP
        
        ### 3. 📈 Model Metrics
        - Đánh giá hiệu suất mô hình
        - ROC curve, Precision-Recall curve
        - Confusion matrix và calibration plot
        
        ### 4. 🔍 XAI Explain
        - SHAP summary plots
        - Feature importance
        - Waterfall plots cho từng dự đoán
        
        ### 5. 🤖 Chatbot Gemini
        - Đặt câu hỏi về bệnh tim
        - Giải thích kết quả dự đoán
        - Tư vấn yếu tố nguy cơ
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        💝 Được phát triển với ❤️ để hỗ trợ chẩn đoán bệnh tim sớm<br>
        ⚠️ <strong>Lưu ý:</strong> Đây chỉ là công cụ hỗ trợ, không thay thế ý kiến bác sĩ chuyên khoa
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()