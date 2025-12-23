"""
Gemini API integration for chatbot functionality
"""
import google.generativeai as genai
import streamlit as st
from typing import Dict, Any, Optional
import os
from pathlib import Path
from dotenv import load_dotenv
from .prompts import SYSTEM_PROMPT, CONVERSATION_TEMPLATE, DATA_ANALYSIS_PROMPT, EDA_PROMPT
from .tools_pandas import HeartDataAnalyzer

# Load environment variables from .env file
project_root = Path(__file__).parent.parent.parent
env_path = project_root / ".env"
load_dotenv(env_path)

class GeminiChatbot:
    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        """
        Initialize Gemini chatbot
        
        Args:
            api_key: Google API key for Gemini. If None, will look for GEMINI_API_KEY env var
            model_name: Gemini model name. If None, will look for GEMINI_MODEL env var
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
        
        if not self.api_key:
            st.error("⚠️ Cần Google API Key để sử dụng chatbot. Vui lòng cấu hình trong .env file.")
            return
            
        try:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(self.model_name)
            self.chat = self.model.start_chat(history=[])
            self.analyzer = HeartDataAnalyzer()
            st.success(f"✅ Đã khởi tạo chatbot với model: {self.model_name}")
        except Exception as e:
            st.error(f"❌ Lỗi khởi tạo Gemini: {e}")
            self.model = None
            self.chat = None
            self.analyzer = None
    
    def is_available(self) -> bool:
        """Check if chatbot is properly initialized"""
        return self.model is not None and self.chat is not None
    
    def get_response(self, user_message: str, context: Dict[str, Any] = None) -> str:
        """
        Get response from Gemini for user message
        
        Args:
            user_message: User's question/message
            context: Additional context (patient data, analysis results, etc.)
            
        Returns:
            AI response string
        """
        if not self.is_available():
            return "❌ Chatbot chưa sẵn sàng. Vui lòng kiểm tra API key."
        
        try:
            # Prepare context string
            context_str = ""
            if context:
                if "patient_data" in context:
                    context_str += f"\\n**Dữ liệu bệnh nhân:** {context['patient_data']}"
                if "prediction" in context:
                    context_str += f"\\n**Kết quả dự đoán:** {context['prediction']}"
                if "shap_values" in context:
                    context_str += f"\\n**SHAP Analysis:** {context['shap_values']}"
                if "eda_data" in context:
                    context_str += f"\\n**Dữ liệu thống kê:** {context['eda_data']}"
            
            # Create full prompt
            full_prompt = f"{SYSTEM_PROMPT}\\n\\n{CONVERSATION_TEMPLATE.format(user_question=user_message, context=context_str)}"
            
            # Get response from Gemini
            response = self.chat.send_message(full_prompt)
            return response.text
            
        except Exception as e:
            return f"❌ Lỗi khi gọi API: {str(e)}"
    
    def analyze_patient_data(self, patient_data: Dict[str, Any], prediction_result: Dict[str, Any]) -> str:
        """
        Analyze patient data with AI explanation
        
        Args:
            patient_data: Patient's health data
            prediction_result: Model prediction results including SHAP values
            
        Returns:
            AI analysis of the patient's condition
        """
        if not self.is_available():
            return "❌ Chatbot chưa sẵn sàng để phân tích."
        
        try:
            # Format SHAP explanation
            shap_explanation = ""
            if "shap_values" in prediction_result:
                shap_values = prediction_result["shap_values"]
                if isinstance(shap_values, dict):
                    shap_explanation = "\\n".join([f"- {feature}: {value:.3f}" for feature, value in shap_values.items()])
                else:
                    shap_explanation = str(shap_values)
            
            # Create analysis prompt
            analysis_prompt = DATA_ANALYSIS_PROMPT.format(
                patient_data=patient_data,
                prediction_proba=prediction_result.get("probability", 0),
                prediction_result=prediction_result.get("prediction", "Không xác định"),
                shap_explanation=shap_explanation
            )
            
            response = self.model.generate_content(analysis_prompt)
            return response.text
            
        except Exception as e:
            return f"❌ Lỗi phân tích dữ liệu: {str(e)}"
    
    def get_eda_insights(self, analysis_type: str = "basic") -> str:
        """
        Get EDA insights from the dataset
        
        Args:
            analysis_type: Type of analysis ("basic", "risk_factors", "correlations")
            
        Returns:
            AI insights about the dataset
        """
        if not self.is_available() or not self.analyzer:
            return "❌ Không thể phân tích dữ liệu."
        
        try:
            # Get data analysis
            eda_data = self.analyzer.format_for_chatbot(analysis_type)
            
            # Create EDA prompt
            eda_prompt = EDA_PROMPT.format(eda_data=eda_data)
            
            response = self.model.generate_content(eda_prompt)
            return response.text
            
        except Exception as e:
            return f"❌ Lỗi phân tích EDA: {str(e)}"
    
    def get_risk_comparison(self, patient_data: Dict[str, Any]) -> str:
        """
        Compare patient to population and provide insights
        
        Args:
            patient_data: Patient's health data
            
        Returns:
            AI comparison and recommendations
        """
        if not self.is_available() or not self.analyzer:
            return "❌ Không thể so sánh dữ liệu."
        
        try:
            # Get population comparison
            comparison = self.analyzer.compare_patient_to_population(patient_data)
            similar_patients = self.analyzer.get_similar_patients(patient_data)
            
            context = {
                "patient_data": patient_data,
                "population_comparison": comparison,
                "similar_patients": similar_patients
            }
            
            prompt = f"""
Dựa trên so sánh với quần thể:

**Dữ liệu bệnh nhân:** {patient_data}

**So sánh với quần thể:**
{comparison}

**Bệnh nhân tương tự:**
{similar_patients}

Hãy phân tích và đưa ra:
1. Đánh giá tổng quan về tình trạng sức khỏe
2. So sánh với quần thể bình thường
3. Các yếu tố cần lưu ý
4. Khuyến nghị cải thiện
"""
            
            response = self.model.generate_content(prompt)
            return response.text
            
        except Exception as e:
            return f"❌ Lỗi so sánh dữ liệu: {str(e)}"
    
    def reset_conversation(self):
        """Reset chat history"""
        if self.is_available():
            self.chat = self.model.start_chat(history=[])
    
    def get_sample_questions(self) -> list:
        """Get sample questions for the UI"""
        from .prompts import SAMPLE_QUESTIONS
        return SAMPLE_QUESTIONS