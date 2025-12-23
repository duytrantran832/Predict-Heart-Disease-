"""
🤖 Chatbot Gemini - AI Assistant for Heart Disease Analysis
"""
import streamlit as st
import pandas as pd
import sys
from pathlib import Path
import json
import os
from dotenv import load_dotenv

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))

# Load environment variables
env_path = project_root / ".env"
load_dotenv(env_path)

try:
    from app.chatbot.api import GeminiChatbot
    from app.chatbot.tools_pandas import HeartDataAnalyzer
except ImportError as e:
    st.error(f"❌ Không thể import chatbot modules: {e}")
    st.stop()

st.set_page_config(page_title="Chatbot Gemini", page_icon="🤖", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .chatbot-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
    }
    
    .chat-message {
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 10px;
        max-width: 80%;
    }
    
    .user-message {
        background: #e3f2fd;
        margin-left: auto;
        border-bottom-right-radius: 5px;
    }
    
    .assistant-message {
        background: #f1f8e9;
        margin-right: auto;
        border-bottom-left-radius: 5px;
    }
    
    .chat-input {
        position: sticky;
        bottom: 0;
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 -2px 10px rgba(0,0,0,0.1);
        margin-top: 2rem;
    }
    
    .quick-question {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 20px;
        padding: 0.5rem 1rem;
        margin: 0.2rem;
        cursor: pointer;
        display: inline-block;
        transition: all 0.3s ease;
    }
    
    .quick-question:hover {
        background: #e9ecef;
        border-color: #adb5bd;
    }
    
    .analysis-result {
        background: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .data-insight {
        background: #d1ecf1;
        border: 1px solid #bee5eb;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .warning-box {
        background: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
        color: #721c24;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'chatbot' not in st.session_state:
        st.session_state.chatbot = None
    
    if 'data_analyzer' not in st.session_state:
        st.session_state.data_analyzer = None

def load_chatbot():
    """Load and initialize chatbot"""
    try:
        # Get configuration from environment variables
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
        
        if not api_key:
            st.error("❌ API Key không được tìm thấy trong file .env")
            return False
        
        if st.session_state.chatbot is None:
            st.session_state.chatbot = GeminiChatbot(api_key=api_key, model_name=model_name)
        
        if st.session_state.data_analyzer is None:
            st.session_state.data_analyzer = HeartDataAnalyzer()
        
        return True
    except Exception as e:
        st.error(f"❌ Không thể khởi tạo chatbot: {e}")
        return False

def get_quick_questions():
    """Get predefined quick questions"""
    return [
        "📊 Phân tích tổng quan về dataset bệnh tim",
        "🔍 Các yếu tố nguy cơ quan trọng nhất là gì?",
        "📈 Thống kê về tỷ lệ mắc bệnh theo giới tính",
        "💗 Mối quan hệ giữa tuổi và nguy cơ bệnh tim",
        "🏥 Phân tích cholesterol và huyết áp",
        "⚡ Tại sao nhịp tim tối đa quan trọng?",
        "🔬 Giải thích về kết quả ECG",
        "📋 So sánh các loại đau ngực",
        "🎯 Dự đoán nguy cơ cho bệnh nhân 45 tuổi, nam",
        "💡 Khuyến nghị phòng ngừa bệnh tim"
    ]

def display_chat_message(message, is_user=True):
    """Display a chat message"""
    message_class = "user-message" if is_user else "assistant-message"
    sender = "👤 Bạn" if is_user else "🤖 AI Assistant"
    
    st.markdown(f"""
    <div class="chat-message {message_class}">
        <strong>{sender}:</strong><br>
        {message}
    </div>
    """, unsafe_allow_html=True)

def process_data_analysis_request(question, data_analyzer):
    """Process data analysis requests"""
    try:
        # Analyze the question to determine what kind of analysis is needed
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['tổng quan', 'overview', 'thống kê chung']):
            result = data_analyzer.get_basic_statistics()
            return format_analysis_result("📊 Thống kê tổng quan", result)
        
        elif any(word in question_lower for word in ['giới tính', 'nam nữ', 'gender']):
            result = data_analyzer.analyze_gender_distribution()
            return format_analysis_result("👫 Phân tích theo giới tính", result)
        
        elif any(word in question_lower for word in ['tuổi', 'age', 'độ tuổi']):
            result = data_analyzer.analyze_age_distribution()
            return format_analysis_result("📅 Phân tích theo độ tuổi", result)
        
        elif any(word in question_lower for word in ['cholesterol', 'huyết áp', 'blood pressure']):
            result = data_analyzer.analyze_cholesterol_bp()
            return format_analysis_result("🔬 Phân tích Cholesterol & Huyết áp", result)
        
        elif any(word in question_lower for word in ['nguy cơ', 'risk factors', 'yếu tố']):
            result = data_analyzer.analyze_risk_factors()
            return format_analysis_result("⚠️ Các yếu tố nguy cơ", result)
        
        else:
            return "🤔 Tôi có thể giúp bạn phân tích dữ liệu bệnh tim. Hãy thử một trong những câu hỏi gợi ý bên dưới!"
    
    except Exception as e:
        return f"❌ Lỗi khi phân tích dữ liệu: {e}"

def format_analysis_result(title, result):
    """Format analysis result for display"""
    if isinstance(result, dict):
        formatted = f"<h4>{title}</h4>"
        for key, value in result.items():
            if isinstance(value, (int, float)):
                if isinstance(value, float):
                    value = f"{value:.2f}"
                formatted += f"<p><strong>{key}:</strong> {value}</p>"
            else:
                formatted += f"<p><strong>{key}:</strong> {value}</p>"
        return formatted
    else:
        return f"<h4>{title}</h4><p>{result}</p>"

def handle_quick_question(question):
    """Handle predefined quick questions"""
    question_lower = question.lower()
    
    if 'tổng quan' in question_lower or 'dataset' in question_lower:
        return process_data_analysis_request(question, st.session_state.data_analyzer)
    
    elif 'yếu tố nguy cơ' in question_lower:
        return """
        <div class="data-insight">
            <h4>🔍 Các yếu tố nguy cơ quan trọng nhất:</h4>
            <ol>
                <li><strong>Đau ngực (cp)</strong>: Loại và mức độ đau ngực</li>
                <li><strong>Nhịp tim tối đa (thalach)</strong>: Khả năng hoạt động của tim</li>
                <li><strong>ST depression (oldpeak)</strong>: Dấu hiệu trên ECG</li>
                <li><strong>Số mạch máu chính (ca)</strong>: Tình trạng mạch máu</li>
                <li><strong>Tuổi (age)</strong>: Yếu tố tự nhiên</li>
            </ol>
            <p><em>Các yếu tố này được xác định qua phân tích SHAP và feature importance.</em></p>
        </div>
        """
    
    elif 'giới tính' in question_lower:
        return process_data_analysis_request(question, st.session_state.data_analyzer)
    
    elif 'tuổi' in question_lower:
        return process_data_analysis_request(question, st.session_state.data_analyzer)
    
    elif 'cholesterol' in question_lower or 'huyết áp' in question_lower:
        return process_data_analysis_request(question, st.session_state.data_analyzer)
    
    elif 'nhịp tim' in question_lower:
        return """
        <div class="data-insight">
            <h4>⚡ Tại sao nhịp tim tối đa quan trọng?</h4>
            <ul>
                <li><strong>Chỉ số sức khỏe tim mạch</strong>: Phản ánh khả năng hoạt động của tim</li>
                <li><strong>Tuổi và nhịp tim</strong>: Nhịp tim tối đa giảm theo tuổi (220 - tuổi)</li>
                <li><strong>Nguy cơ bệnh tim</strong>: Nhịp tim tối đa thấp có thể báo hiệu vấn đề</li>
                <li><strong>Khả năng gắng sức</strong>: Quan trọng cho chẩn đoán và điều trị</li>
            </ul>
            <p><strong>Lưu ý:</strong> Cần kết hợp với các yếu tố khác để đánh giá chính xác.</p>
        </div>
        """
    
    elif 'ecg' in question_lower:
        return """
        <div class="data-insight">
            <h4>🔬 Giải thích về kết quả ECG:</h4>
            <ul>
                <li><strong>Bình thường (0)</strong>: Không có bất thường trên ECG</li>
                <li><strong>Bất thường sóng ST-T (1)</strong>: Có thể báo hiệu thiếu máu cơ tim</li>
                <li><strong>Phì đại thất trái (2)</strong>: Tim phải làm việc nhiều hơn</li>
            </ul>
            <p><strong>ST depression (oldpeak)</strong> cũng là chỉ số quan trọng từ ECG khi gắng sức.</p>
        </div>
        """
    
    elif 'đau ngực' in question_lower:
        return """
        <div class="data-insight">
            <h4>📋 Các loại đau ngực:</h4>
            <ul>
                <li><strong>Không đau (0)</strong>: Không có triệu chứng đau ngực</li>
                <li><strong>Đau thắt ngực (1)</strong>: Đau ngực do thiếu máu cơ tim</li>
                <li><strong>Đau không điển hình (2)</strong>: Đau ngực không rõ nguyên nhân</li>
                <li><strong>Không triệu chứng (3)</strong>: Không có đau ngực</li>
            </ul>
            <p><strong>Quan trọng:</strong> Đau thắt ngực là dấu hiệu nghiêm trọng cần theo dõi.</p>
        </div>
        """
    
    elif 'dự đoán' in question_lower and '45' in question_lower:
        return """
        <div class="analysis-result">
            <h4>🎯 Ví dụ dự đoán cho nam 45 tuổi:</h4>
            <p><strong>Thông tin giả định:</strong></p>
            <ul>
                <li>Tuổi: 45, Giới tính: Nam</li>
                <li>Huyết áp: 130 mmHg</li>
                <li>Cholesterol: 250 mg/dl</li>
                <li>Nhịp tim tối đa: 170 bpm</li>
            </ul>
            <p><strong>Dự đoán:</strong> Nguy cơ trung bình (cần thêm thông tin để đánh giá chính xác)</p>
            <p><em>Sử dụng trang "Patient Detail" để dự đoán chính xác với đầy đủ thông tin.</em></p>
        </div>
        """
    
    elif 'phòng ngừa' in question_lower:
        return """
        <div class="data-insight">
            <h4>💡 Khuyến nghị phòng ngừa bệnh tim:</h4>
            <ol>
                <li><strong>Lối sống lành mạnh:</strong> Tập thể dục đều đặn, ăn uống cân bằng</li>
                <li><strong>Kiểm soát yếu tố nguy cơ:</strong> Huyết áp, cholesterol, đường huyết</li>
                <li><strong>Tránh thuốc lá:</strong> Hút thuốc tăng đáng kể nguy cơ bệnh tim</li>
                <li><strong>Quản lý stress:</strong> Stress có thể ảnh hưởng đến tim mạch</li>
                <li><strong>Khám định kỳ:</strong> Phát hiện sớm các vấn đề tim mạch</li>
            </ol>
            <p><strong>Quan trọng:</strong> Tham khảo ý kiến bác sĩ để có kế hoạch phù hợp.</p>
        </div>
        """
    
    else:
        return "🤔 Tôi có thể giúp bạn với các câu hỏi về phân tích dữ liệu bệnh tim. Hãy thử các câu hỏi gợi ý!"

def main():
    st.title("🤖 Chatbot Gemini - AI Assistant")
    
    # Initialize session state
    initialize_session_state()
    
    # Display configuration info
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
    
    # Configuration status in sidebar
    st.sidebar.markdown("### ⚙️ Cấu hình hệ thống")
    if api_key:
        st.sidebar.success("✅ API Key: Đã cấu hình từ .env")
        st.sidebar.info(f"🤖 Model: {model_name}")
        masked_key = f"{api_key[:10]}...{api_key[-4:]}" if len(api_key) > 14 else "***"
        st.sidebar.caption(f"Key: {masked_key}")
    else:
        st.sidebar.error("❌ API Key: Chưa cấu hình")
        st.sidebar.markdown("""
        **Cách cấu hình:**
        1. Mở file `.env` trong thư mục gốc
        2. Cập nhật: `GEMINI_API_KEY=your_api_key_here`
        3. Restart ứng dụng
        """)
        st.sidebar.warning("💡 Không cần nhập API key thủ công nữa!")
    
    st.sidebar.markdown("---")
    st.sidebar.info("💡 **Lưu ý:** API key được tự động load từ file .env, bạn không cần nhập thủ công.")
    
    # Introduction
    st.markdown(f"""
    <div class="chatbot-container">
        <h3>🎯 Trợ lý AI chuyên về phân tích bệnh tim</h3>
        <p><strong>Model:</strong> {model_name}</p>
        <p><strong>Cấu hình:</strong> Tự động từ file .env</p>
        <p><strong>Trạng thái:</strong> {'🟢 Sẵn sàng' if api_key else '🔴 Chưa cấu hình'}</p>
        <p>Tôi có thể giúp bạn:</p>
        <ul>
            <li>📊 Phân tích dữ liệu và thống kê</li>
            <li>🔍 Giải thích các yếu tố nguy cơ</li>
            <li>💡 Đưa ra khuyến nghị y tế</li>
            <li>❓ Trả lời câu hỏi về bệnh tim</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Load chatbot
    with st.spinner("🤖 Đang khởi tạo AI chatbot..."):
        chatbot_loaded = load_chatbot()
    
    if not chatbot_loaded:
        st.error("❌ Không thể khởi tạo chatbot. Vui lòng kiểm tra cấu hình API key trong file .env.")
        if not api_key:
            st.info("""
            **Để sử dụng chatbot:**
            1. Mở file `.env` trong thư mục dự án
            2. Đảm bảo có dòng: `GEMINI_API_KEY=your_actual_api_key`
            3. Restart ứng dụng Streamlit
            4. API key sẽ tự động được load, không cần nhập thủ công
            """)
        st.stop()
    
    st.success("✅ Chatbot đã sẵn sàng! API key được load tự động từ file .env")
    
    # Quick questions
    st.markdown("### 💬 Câu hỏi nhanh")
    st.markdown("Nhấn vào một câu hỏi để bắt đầu:")
    
    quick_questions = get_quick_questions()
    
    # Display quick questions in a grid
    cols = st.columns(2)
    for i, question in enumerate(quick_questions):
        with cols[i % 2]:
            if st.button(question, key=f"quick_{i}", use_container_width=True):
                # Add question to chat history
                st.session_state.chat_history.append({"role": "user", "content": question})
                
                # Get response
                response = handle_quick_question(question)
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                
                # Rerun to update chat
                st.rerun()
    
    # Chat history
    if st.session_state.chat_history:
        st.markdown("### 💬 Cuộc trò chuyện")
        
        # Display chat messages
        for message in st.session_state.chat_history:
            is_user = message["role"] == "user"
            
            if is_user:
                display_chat_message(message["content"], is_user=True)
            else:
                # For assistant messages, render HTML
                st.markdown(f"""
                <div class="chat-message assistant-message">
                    <strong>🤖 AI Assistant:</strong><br>
                    {message["content"]}
                </div>
                """, unsafe_allow_html=True)
    
    # Chat input
    st.markdown("### ✍️ Đặt câu hỏi")
    
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_area(
            "Nhập câu hỏi của bạn:",
            placeholder="Ví dụ: Phân tích mối quan hệ giữa tuổi và nguy cơ bệnh tim...",
            height=100
        )
        
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            submit_button = st.form_submit_button("🚀 Gửi câu hỏi", type="primary")
        
        with col2:
            if st.form_submit_button("🔄 Xóa lịch sử"):
                st.session_state.chat_history = []
                st.rerun()
        
        with col3:
            if st.form_submit_button("💾 Xuất chat"):
                if st.session_state.chat_history:
                    chat_export = []
                    for msg in st.session_state.chat_history:
                        chat_export.append({
                            "role": msg["role"],
                            "content": msg["content"],
                            "timestamp": "N/A"  # Could add timestamps if needed
                        })
                    
                    import json
                    chat_json = json.dumps(chat_export, indent=2, ensure_ascii=False)
                    st.download_button(
                        "📥 Tải file chat",
                        data=chat_json,
                        file_name="chat_history.json",
                        mime="application/json"
                    )
    
    if submit_button and user_input.strip():
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        
        with st.spinner("🤖 AI đang suy nghĩ..."):
            try:
                # Try to get response from Gemini API first
                if st.session_state.chatbot:
                    try:
                        response = st.session_state.chatbot.get_response(user_input)
                    except Exception as e:
                        st.warning(f"⚠️ Lỗi API Gemini: {e}")
                        # Fallback to predefined responses
                        response = handle_quick_question(user_input)
                else:
                    # Use predefined responses
                    response = handle_quick_question(user_input)
                
                # Add assistant response to history
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                
            except Exception as e:
                error_response = f"❌ Xin lỗi, tôi gặp lỗi khi xử lý câu hỏi: {e}"
                st.session_state.chat_history.append({"role": "assistant", "content": error_response})
        
        # Rerun to update chat
        st.rerun()
    
    # AI capabilities and limitations
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### ✅ Khả năng của AI:
        - Phân tích dữ liệu bệnh tim chi tiết
        - Giải thích các yếu tố nguy cơ
        - Đưa ra thông tin y tế cơ bản
        - Hỗ trợ hiểu kết quả dự đoán
        """)
    
    with col2:
        st.markdown("""
        ### ⚠️ Hạn chế quan trọng:
        - Không thay thế chẩn đoán y tế
        - Chỉ mang tính chất tham khảo
        - Cần xác nhận với bác sĩ chuyên khoa
        - Dựa trên dữ liệu có sẵn
        """)
    
    # Warning
    st.markdown("""
    <div class="warning-box">
        <strong>⚠️ QUAN TRỌNG:</strong> Thông tin từ AI chỉ mang tính chất tham khảo. 
        Vui lòng tham khảo ý kiến bác sĩ chuyên khoa tim mạch để có chẩn đoán và điều trị chính xác.
    </div>
    """, unsafe_allow_html=True)
    
    # Technical info
    with st.expander("🔧 Thông tin kỹ thuật"):
        st.markdown(f"""
        **Mô hình AI:** {model_name}  
        **Dữ liệu:** Heart Disease Dataset (63,321 samples)  
        **Phân tích:** Pandas, NumPy, Statistical Analysis  
        **Khả năng:** Tiếng Việt + English  
        **Cấu hình:** Tự động từ file .env  
        **API Key:** {'🟢 Đã cấu hình' if api_key else '🔴 Chưa cấu hình'}  
        """)

if __name__ == "__main__":
    main()