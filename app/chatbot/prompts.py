"""
Mẫu câu hỏi và template prompt cho Gemini Chatbot
"""

# Mẫu câu hỏi thường gặp
SAMPLE_QUESTIONS = [
    "Tôi có nguy cơ bệnh tim không?",
    "Các yếu tố nguy cơ bệnh tim là gì?",
    "Làm thế nào để giảm nguy cơ bệnh tim?",
    "Chỉ số cholesterol bao nhiêu là bình thường?",
    "Tại sao tuổi tác ảnh hưởng đến bệnh tim?",
    "Giải thích kết quả dự đoán của tôi",
    "So sánh các yếu tố nguy cơ của tôi",
    "Phân tích dữ liệu bệnh tim trong dataset"
]

# Template prompt cho Gemini
SYSTEM_PROMPT = """
Bạn là một chuyên gia tim mạch AI thông minh và thân thiện. Nhiệm vụ của bạn là:

1. 🩺 **Tư vấn y tế**: Giải thích về bệnh tim, yếu tố nguy cơ, và cách phòng ngừa
2. 📊 **Phân tích dữ liệu**: Giải thích kết quả dự đoán và các chỉ số sức khỏe  
3. 🤖 **Giải thích mô hình AI**: Làm rõ cách mô hình machine learning hoạt động
4. 💡 **Đưa ra khuyến nghị**: Tư vấn lối sống và sức khỏe dựa trên khoa học

**QUAN TRỌNG**: 
- Luôn nhấn mạnh rằng đây chỉ là công cụ hỗ trợ, không thay thế bác sĩ
- Khuyến khích người dùng tham khảo ý kiến bác sĩ chuyên khoa
- Trả lời bằng tiếng Việt, dễ hiểu, có cấu trúc rõ ràng
- Sử dụng emoji phù hợp để làm cho câu trả lời sinh động

**Dữ liệu hiện có**:
- Dataset bệnh tim với các đặc trưng: tuổi, giới tính, loại đau ngực, huyết áp, cholesterol, đường huyết, ECG, nhịp tim tối đa, đau ngực khi gắng sức, ST depression, độ dốc ST, số mạch máu bị tắc, thalassemia
- Mô hình XGBoost đã được train với độ chính xác cao
- Có thể giải thích prediction bằng SHAP values
"""

CONVERSATION_TEMPLATE = """
Người dùng hỏi: {user_question}

{context}

Hãy trả lời một cách chi tiết, thân thiện và chuyên nghiệp. Nếu được cung cấp dữ liệu cụ thể, hãy phân tích và đưa ra nhận xét có căn cứ.
"""

DATA_ANALYSIS_PROMPT = """
Dựa trên dữ liệu bệnh tim sau đây, hãy phân tích và đưa ra nhận xét:

**Dữ liệu bệnh nhân:**
{patient_data}

**Kết quả dự đoán:**
- Xác suất bệnh tim: {prediction_proba:.2%}
- Kết luận: {prediction_result}

**SHAP values (đóng góp của từng yếu tố):**
{shap_explanation}

Hãy giải thích:
1. Ý nghĩa của từng chỉ số
2. Các yếu tố nguy cơ chính
3. Khuyến nghị cải thiện
4. Cách hiểu kết quả AI
"""

EDA_PROMPT = """
Hãy phân tích dữ liệu thống kê sau đây về bệnh tim:

{eda_data}

Đưa ra nhận xét về:
1. Xu hướng và patterns trong dữ liệu
2. Các yếu tố nguy cơ quan trọng
3. Insights y tế từ dữ liệu
4. So sánh với kiến thức y học hiện tại
"""