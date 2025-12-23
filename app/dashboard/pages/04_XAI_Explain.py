"""
🔍 XAI Explain - SHAP global analysis, feature importance, LIME explanations
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))

st.set_page_config(page_title="XAI Explain", page_icon="🔍", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .explanation-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .shap-section {
        background: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #28a745;
    }
    
    .lime-section {
        background: #fff3cd;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #ffc107;
    }
    
    .interpretation-box {
        background: #e3f2fd;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
    }
    
    .feature-importance-item {
        padding: 0.5rem;
        margin: 0.2rem 0;
        border-radius: 5px;
        background: #f0f0f0;
    }
    
    .positive-impact {
        background: linear-gradient(to right, #ffebee, #ffcdd2);
        border-left: 4px solid #f44336;
    }
    
    .negative-impact {
        background: linear-gradient(to right, #e8f5e8, #c8e6c9);
        border-left: 4px solid #4caf50;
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
def load_data():
    """Load training and test data"""
    try:
        # Load training data for SHAP background
        train_path = project_root / "data" / "processed" / "splits" / "train.csv"
        if not train_path.exists():
            train_path = Path("d:/5/DAP/LAB1/data/processed/splits/train.csv")
        
        train_data = pd.read_csv(train_path)
        
        # Load test data for analysis
        test_path = project_root / "data" / "processed" / "splits" / "test.csv"
        if not test_path.exists():
            test_path = Path("d:/5/DAP/LAB1/data/processed/splits/test.csv")
        
        test_data = pd.read_csv(test_path)
        
        return train_data, test_data
    except Exception as e:
        st.error(f"❌ Không thể load dữ liệu: {e}")
        return None, None

@st.cache_resource
def create_shap_explainer(_model, _background_data):
    """Create SHAP explainer"""
    try:
        # Get feature columns
        feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        
        X_background = _background_data[feature_cols].sample(min(500, len(_background_data)))
        
        # Preprocess background data
        X_background_processed = _model.named_steps['preprocessor'].transform(X_background)
        
        # Create explainer for the classifier
        classifier = _model.named_steps['classifier']
        
        # Use TreeExplainer for tree-based models, Explainer for others
        if hasattr(classifier, 'predict_proba'):
            explainer = shap.Explainer(classifier.predict_proba, X_background_processed)
        else:
            explainer = shap.Explainer(classifier, X_background_processed)
        
        return explainer, feature_cols
    except Exception as e:
        st.error(f"❌ Không thể tạo SHAP explainer: {e}")
        return None, None

@st.cache_data
def calculate_shap_values(_explainer, _model, _data, _feature_cols):
    """Calculate SHAP values for dataset"""
    try:
        X = _data[_feature_cols].sample(min(1000, len(_data)))  # Limit for performance
        X_processed = _model.named_steps['preprocessor'].transform(X)
        
        # Get processed feature names
        try:
            processed_feature_names = _model.named_steps['preprocessor'].get_feature_names_out()
            # Convert numpy array to list for compatibility
            processed_feature_names = list(processed_feature_names)
        except:
            # Fallback if get_feature_names_out() is not available
            processed_feature_names = [f'feature_{i}' for i in range(X_processed.shape[1])]
        
        shap_values = _explainer(X_processed)
        
        # Handle different SHAP value formats
        if hasattr(shap_values, 'values'):
            if len(shap_values.values.shape) == 3:  # Multi-class
                shap_vals = shap_values.values[:, :, 1]  # Positive class
            else:
                shap_vals = shap_values.values
        else:
            shap_vals = shap_values
        
        return shap_vals, X, X_processed, processed_feature_names
    except Exception as e:
        st.error(f"❌ Lỗi tính SHAP values: {e}")
        return None, None, None, None

def create_shap_summary_plot(shap_values, feature_names, X_processed):
    """Create SHAP summary plot"""
    try:
        # Ensure shapes match
        if len(feature_names) != shap_values.shape[1]:
            # Create generic feature names if lengths don't match
            feature_names = [f'feature_{i}' for i in range(shap_values.shape[1])]
        
        # Ensure X_processed has correct shape
        if hasattr(X_processed, 'shape') and X_processed.shape[1] != shap_values.shape[1]:
            st.warning(f"⚠️ Shape mismatch: X_processed {X_processed.shape} vs shap_values {shap_values.shape}")
            return None
            
        plt.figure(figsize=(10, 8))
        
        # Create summary plot using processed data
        shap.summary_plot(
            shap_values, 
            X_processed,  # Use processed data instead of original
            feature_names=feature_names,
            show=False
        )
        
        plt.title("SHAP Summary Plot - Feature Impact on Predictions", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        fig = plt.gcf()  # Get current figure
        return fig
    except Exception as e:
        st.error(f"❌ Lỗi tạo SHAP summary plot: {e}")
        return None

def create_shap_waterfall_plotly(shap_values, feature_names, instance_idx=0):
    """Create SHAP waterfall plot using Plotly"""
    try:
        # Get SHAP values for specific instance
        instance_shap = shap_values[instance_idx]
        
        # Ensure feature_names and instance_shap have compatible lengths
        if len(feature_names) != len(instance_shap):
            # Create generic feature names if lengths don't match
            feature_names = [f'feature_{i}' for i in range(len(instance_shap))]
        
        # Sort by absolute importance
        importance_order = np.argsort(np.abs(instance_shap))[::-1]
        
        # Take top 10 features (or all if less than 10)
        top_n = min(10, len(importance_order))
        top_features = importance_order[:top_n]
        features = [feature_names[i] for i in top_features]
        values = [instance_shap[i] for i in top_features]
        
        # Create waterfall plot
        fig = go.Figure()
        
        colors = ['red' if v < 0 else 'green' for v in values]
        
        fig.add_trace(go.Bar(
            x=features,
            y=values,
            marker_color=colors,
            text=[f'{v:.3f}' for v in values],
            textposition='auto',
            name='SHAP Value'
        ))
        
        fig.update_layout(
            title=f"SHAP Waterfall Plot - Instance {instance_idx}",
            xaxis_title="Features",
            yaxis_title="SHAP Value",
            xaxis_tickangle=-45,
            height=500
        )
        
        return fig
    except Exception as e:
        st.error(f"❌ Lỗi tạo waterfall plot: {e}")
        return None

def create_shap_force_plot_data(shap_values, feature_names, base_value, instance_idx=0):
    """Prepare data for SHAP force plot visualization"""
    try:
        instance_shap = shap_values[instance_idx]
        
        # Ensure feature_names and instance_shap have compatible lengths
        if len(feature_names) != len(instance_shap):
            # Create generic feature names if lengths don't match
            feature_names = [f'feature_{i}' for i in range(len(instance_shap))]
        
        # Calculate final prediction
        prediction = base_value + np.sum(instance_shap)
        
        # Sort features by absolute importance
        importance_order = np.argsort(np.abs(instance_shap))[::-1]
        
        force_data = []
        top_n = min(10, len(importance_order))  # Top 10 features or all if less than 10
        for i in importance_order[:top_n]:
            force_data.append({
                'feature': feature_names[i],
                'shap_value': instance_shap[i],
                'impact': 'Increases risk' if instance_shap[i] > 0 else 'Decreases risk'
            })
        
        return {
            'base_value': base_value,
            'prediction': prediction,
            'features': force_data
        }
    except Exception as e:
        st.error(f"❌ Lỗi chuẩn bị force plot data: {e}")
        return None

@st.cache_resource
def create_lime_explainer(_model, _training_data, _feature_cols):
    """Create LIME explainer"""
    try:
        # Sample training data for LIME background
        X_train = _training_data[_feature_cols].sample(min(1000, len(_training_data)))
        
        # Create LIME explainer with categorical features identified
        categorical_features = []
        for i, col in enumerate(_feature_cols):
            # Identify categorical features (those with few unique values)
            if X_train[col].nunique() <= 10:
                categorical_features.append(i)
        
        # Create LIME explainer
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train.values,
            feature_names=_feature_cols,
            class_names=['No Disease', 'Disease'],
            mode='classification',
            discretize_continuous=True,
            categorical_features=categorical_features,
            random_state=42
        )
        
        return explainer
    except Exception as e:
        st.error(f"❌ Không thể tạo LIME explainer: {e}")
        return None

def explain_instance_lime(lime_explainer, model, instance, feature_cols):
    """Generate LIME explanation for a single instance"""
    try:
        # Create prediction function for LIME
        def predict_fn(X):
            try:
                # Convert to DataFrame with original feature names
                df = pd.DataFrame(X, columns=feature_cols)
                # Ensure data types match training data
                for col in feature_cols:
                    if col in ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']:
                        df[col] = df[col].astype(int)
                    else:
                        df[col] = df[col].astype(float)
                        
                # Use the model pipeline which includes preprocessing
                probas = model.predict_proba(df)
                return probas
            except Exception as e:
                # Fallback: return neutral probabilities
                return np.array([[0.5, 0.5]] * len(X))
        
        # Generate explanation using raw instance values
        explanation = lime_explainer.explain_instance(
            instance.values.astype(float),  # Ensure numeric types
            predict_fn,
            num_features=min(len(feature_cols), 8),  # Limit features for clarity
            num_samples=1000  # Reduce samples for performance
        )
        
        return explanation
    except Exception as e:
        st.error(f"❌ Lỗi tạo LIME explanation: {e}")
        return None

def create_lime_plot(lime_explanation):
    """Create LIME explanation plot"""
    try:
        # Get explanation data
        exp_data = lime_explanation.as_list()
        
        features = [item[0] for item in exp_data]
        values = [item[1] for item in exp_data]
        
        # Create plot
        fig = go.Figure()
        
        colors = ['red' if v < 0 else 'green' for v in values]
        
        fig.add_trace(go.Bar(
            x=values,
            y=features,
            orientation='h',
            marker_color=colors,
            text=[f'{v:.3f}' for v in values],
            textposition='auto'
        ))
        
        fig.update_layout(
            title="LIME Explanation - Feature Contributions",
            xaxis_title="Contribution to Prediction",
            yaxis_title="Features",
            height=600
        )
        
        return fig
    except Exception as e:
        st.error(f"❌ Lỗi tạo LIME plot: {e}")
        return None

def create_feature_dependence_plot(shap_values, feature_names, X_data, feature_idx):
    """Create SHAP dependence plot"""
    try:
        # Ensure feature_names and shap_values have compatible dimensions
        if len(feature_names) != shap_values.shape[1]:
            # Create generic feature names if lengths don't match
            feature_names = [f'feature_{i}' for i in range(shap_values.shape[1])]
        
        # Validate feature index
        feature_idx = min(feature_idx, len(feature_names) - 1)
        
        fig = go.Figure()
        
        feature_name = feature_names[feature_idx]
        
        # Handle both DataFrame and numpy array
        if hasattr(X_data, 'iloc'):  # DataFrame
            feature_values = X_data.iloc[:, feature_idx] if feature_idx < X_data.shape[1] else X_data.iloc[:, 0]
        else:  # numpy array
            feature_values = X_data[:, feature_idx] if feature_idx < X_data.shape[1] else X_data[:, 0]
            
        shap_vals = shap_values[:, feature_idx]
        
        fig.add_trace(go.Scatter(
            x=feature_values,
            y=shap_vals,
            mode='markers',
            marker=dict(
                size=6,
                color=shap_vals,
                colorscale='RdYlGn_r',
                showscale=True,
                colorbar=dict(title="SHAP Value")
            ),
            text=[f"Value: {v:.2f}<br>SHAP: {s:.3f}" for v, s in zip(feature_values, shap_vals)],
            hovertemplate='%{text}<extra></extra>',
            name=feature_name
        ))
        
        fig.update_layout(
            title=f"SHAP Dependence Plot - {feature_name}",
            xaxis_title=feature_name,
            yaxis_title="SHAP Value",
            height=500
        )
        
        return fig
    except Exception as e:
        st.error(f"❌ Lỗi tạo dependence plot: {e}")
        return None

def get_feature_descriptions():
    """Get detailed feature descriptions"""
    return {
        # Original features
        'age': 'Tuổi của bệnh nhân',
        'sex': 'Giới tính (0: Nữ, 1: Nam)',
        'cp': 'Loại đau ngực',
        'trestbps': 'Huyết áp tâm thu khi nghỉ',
        'chol': 'Cholesterol huyết thanh',
        'fbs': 'Đường huyết đói > 120 mg/dl',
        'restecg': 'Kết quả điện tâm đồ khi nghỉ',
        'thalach': 'Nhịp tim tối đa đạt được',
        'exang': 'Đau ngực do gắng sức',
        'oldpeak': 'ST depression gây ra bởi gắng sức',
        'slope': 'Độ dốc của đoạn ST',
        'ca': 'Số mạch máu chính',
        'thal': 'Thalassemia',
        
        # Processed numerical features
        'num__age': 'Tuổi của bệnh nhân (chuẩn hóa)',
        'num__trestbps': 'Huyết áp tâm thu khi nghỉ (chuẩn hóa)',
        'num__chol': 'Cholesterol huyết thanh (chuẩn hóa)',
        'num__thalach': 'Nhịp tim tối đa đạt được (chuẩn hóa)',
        'num__oldpeak': 'ST depression gây ra bởi gắng sức (chuẩn hóa)',
        
        # Processed categorical features
        'cat__sex_0': 'Giới tính: Nữ',
        'cat__sex_1': 'Giới tính: Nam',
        'cat__cp_0': 'Loại đau ngực: Không triệu chứng',
        'cat__cp_1': 'Loại đau ngực: Đau thắt ngực không điển hình',
        'cat__cp_2': 'Loại đau ngực: Đau không phải tim',
        'cat__cp_3': 'Loại đau ngực: Đau thắt ngực điển hình',
        'cat__fbs_0': 'Đường huyết đói ≤ 120 mg/dl',
        'cat__fbs_1': 'Đường huyết đói > 120 mg/dl',
        'cat__restecg_0': 'ECG bình thường khi nghỉ',
        'cat__restecg_1': 'Bất thường sóng ST-T',
        'cat__restecg_2': 'Phì đại thất trái',
        'cat__exang_0': 'Không đau ngực khi gắng sức',
        'cat__exang_1': 'Có đau ngực khi gắng sức',
        'cat__slope_0': 'Độ dốc ST: Dốc xuống',
        'cat__slope_1': 'Độ dốc ST: Phẳng',
        'cat__slope_2': 'Độ dốc ST: Dốc lên',
        'cat__ca_0': '0 mạch máu chính bị tắc',
        'cat__ca_1': '1 mạch máu chính bị tắc',
        'cat__ca_2': '2 mạch máu chính bị tắc',
        'cat__ca_3': '3 mạch máu chính bị tắc',
        'cat__thal_0': 'Thalassemia: Bình thường',
        'cat__thal_1': 'Thalassemia: Khiếm khuyết cố định',
        'cat__thal_2': 'Thalassemia: Khiếm khuyết có thể phục hồi',
        'cat__thal_3': 'Thalassemia: Khiếm khuyết có thể phục hồi (nghiêm trọng)'
    }

def main():
    st.title("🔍 XAI Explain - Giải thích mô hình AI")
    
    # Load data and model
    model = load_model()
    train_data, test_data = load_data()
    
    if model is None or train_data is None or test_data is None:
        st.error("❌ Không thể load mô hình hoặc dữ liệu")
        st.stop()
    
    # Introduction
    st.markdown("""
    <div class="explanation-card">
        <h3>🎯 Mục tiêu của XAI (Explainable AI)</h3>
        <p>Hiểu được <strong>tại sao</strong> mô hình đưa ra dự đoán cụ thể và <strong>các yếu tố nào</strong> ảnh hưởng nhất đến quyết định của mô hình.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature descriptions
    feature_descriptions = get_feature_descriptions()
    
    # Tabs for different explanation methods
    tab1, tab2, tab3, tab4 = st.tabs([
        "🌍 SHAP Global", 
        "🎯 SHAP Local", 
        "🍋 LIME Analysis", 
        "📊 Feature Dependence"
    ])
    
    with tab1:
        st.markdown("""
        <div class="shap-section">
            <h3>🌍 SHAP Global Analysis</h3>
            <p>Phân tích tầm quan trọng của các features trên toàn bộ dataset</p>
        </div>
        """, unsafe_allow_html=True)
        
        with st.spinner("Đang tính toán SHAP values..."):
            # Create SHAP explainer
            explainer, feature_cols = create_shap_explainer(model, train_data)
            
            if explainer is not None:
                # Calculate SHAP values
                shap_values, X_test_sample, X_processed, processed_feature_names = calculate_shap_values(
                    explainer, model, test_data, feature_cols
                )
                
                if shap_values is not None:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # SHAP summary plot
                        st.markdown("### 📊 SHAP Summary Plot")
                        fig_summary = create_shap_summary_plot(shap_values, processed_feature_names, X_processed)
                        if fig_summary:
                            st.pyplot(fig_summary)
                        
                    with col2:
                        # Feature importance bar plot
                        st.markdown("### 📈 Global Feature Importance")
                        
                        try:
                            # Calculate mean absolute SHAP values
                            mean_shap = np.mean(np.abs(shap_values), axis=0)
                            
                            # Ensure arrays have same length
                            min_length = min(len(processed_feature_names), len(mean_shap))
                            feature_names_to_use = processed_feature_names[:min_length]
                            mean_shap = mean_shap[:min_length]
                            
                            importance_df = pd.DataFrame({
                                'feature': feature_names_to_use,
                                'importance': mean_shap
                            }).sort_values('importance', ascending=True)
                            
                            fig_bar = px.bar(
                                importance_df.tail(10),
                                x='importance',
                                y='feature',
                                orientation='h',
                                title='Top 10 Most Important Features'
                            )
                            fig_bar.update_layout(height=500)
                            st.plotly_chart(fig_bar, use_container_width=True)
                            
                        except Exception as e:
                            st.error(f"Lỗi tạo feature importance plot: {e}")
                            st.info("SHAP values đã được tính thành công nhưng không thể hiển thị feature importance.")
                    
                    # Global insights
                    st.markdown("### 💡 Insights từ Global Analysis")
                    
                    top_features = importance_df.tail(5)['feature'].tolist()
                    
                    insights_text = f"""
                    <div class="interpretation-box">
                        <h4>🔍 Các yếu tố quan trọng nhất:</h4>
                        <ol>
                    """
                    
                    for i, feature in enumerate(reversed(top_features)):
                        desc = feature_descriptions.get(feature, f"Feature {feature}")
                        # Only show the meaningful description, not the technical feature name
                        if desc.startswith('Feature '):
                            insights_text += f"<li><strong>{feature}</strong></li>"
                        else:
                            insights_text += f"<li><strong>{desc}</strong></li>"
                    
                    insights_text += """
                        </ol>
                        <p><strong>Kết luận:</strong> Những yếu tố này có ảnh hưởng lớn nhất đến khả năng dự đoán bệnh tim của mô hình.</p>
                    </div>
                    """
                    
                    st.markdown(insights_text, unsafe_allow_html=True)
    
    with tab2:
        st.markdown("""
        <div class="shap-section">
            <h3>🎯 SHAP Local Analysis</h3>
            <p>Giải thích dự đoán cho từng bệnh nhân cụ thể</p>
        </div>
        """, unsafe_allow_html=True)
        
        if 'shap_values' in locals() and shap_values is not None:
            # Instance selector
            st.markdown("### 👤 Chọn bệnh nhân để phân tích")
            
            max_instances = min(len(X_test_sample), 100)  # Limit for performance
            instance_idx = st.selectbox(
                "Chọn bệnh nhân:", 
                range(max_instances),
                format_func=lambda x: f"Bệnh nhân #{x+1}"
            )
            
            if st.button("🔍 Phân tích bệnh nhân", type="primary"):
                col1, col2 = st.columns(2)
                
                with col1:
                    # Patient info
                    st.markdown("### 📋 Thông tin bệnh nhân")
                    patient_data = X_test_sample.iloc[instance_idx]
                    
                    for feature, value in patient_data.items():
                        desc = feature_descriptions.get(feature, feature)
                        st.write(f"**{feature}** ({desc}): {value}")
                    
                    # Prediction
                    y_pred = model.predict(X_test_sample.iloc[[instance_idx]])[0]
                    y_proba = model.predict_proba(X_test_sample.iloc[[instance_idx]])[0, 1]
                    
                    risk_class = "high-risk" if y_pred == 1 else "low-risk"
                    risk_text = "CAO" if y_pred == 1 else "THẤP"
                    
                    st.markdown(f"""
                    <div class="prediction-card {risk_class}">
                        <h3>Dự đoán: NGUY CƠ {risk_text}</h3>
                        <p>Xác suất: {y_proba:.1%}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    # SHAP waterfall plot
                    st.markdown("### 🌊 SHAP Waterfall Plot")
                    fig_waterfall = create_shap_waterfall_plotly(shap_values, feature_cols, instance_idx)
                    if fig_waterfall:
                        st.plotly_chart(fig_waterfall, use_container_width=True)
                
                # Force plot data
                st.markdown("### ⚡ SHAP Force Plot Analysis")
                
                base_value = 0.5  # Assuming binary classification
                force_data = create_shap_force_plot_data(shap_values, feature_cols, base_value, instance_idx)
                
                if force_data:
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        st.metric("Base Value", f"{force_data['base_value']:.3f}")
                        st.metric("Final Prediction", f"{force_data['prediction']:.3f}")
                    
                    with col2:
                        st.markdown("#### 🎯 Đóng góp của từng yếu tố:")
                        
                        for feature_data in force_data['features']:
                            impact_class = "positive-impact" if feature_data['shap_value'] > 0 else "negative-impact"
                            direction = "↗️" if feature_data['shap_value'] > 0 else "↘️"
                            
                            st.markdown(f"""
                            <div class="feature-importance-item {impact_class}">
                                {direction} <strong>{feature_data['feature']}</strong>: {feature_data['shap_value']:.3f}<br>
                                <small>{feature_data['impact']}</small>
                            </div>
                            """, unsafe_allow_html=True)
        else:
            st.info("Vui lòng chạy Global Analysis trước để tính SHAP values")
    
    with tab3:
        st.markdown("""
        <div class="lime-section">
            <h3>🍋 LIME Analysis</h3>
            <p>Local Interpretable Model-agnostic Explanations</p>
        </div>
        """, unsafe_allow_html=True)
        
        with st.spinner("Đang tạo LIME explainer..."):
            lime_explainer = create_lime_explainer(model, train_data, feature_cols)
            
            if lime_explainer is not None:
                st.markdown("### 👤 Chọn bệnh nhân để giải thích với LIME")
                
                max_instances = min(len(test_data), 50)  # Limit for performance
                lime_instance_idx = st.selectbox(
                    "Chọn bệnh nhân (LIME):", 
                    range(max_instances),
                    format_func=lambda x: f"Bệnh nhân #{x+1}",
                    key="lime_selector"
                )
                
                if st.button("🍋 Tạo LIME explanation", type="primary"):
                    with st.spinner("Đang tạo LIME explanation..."):
                        instance = test_data[feature_cols].iloc[lime_instance_idx]
                        
                        lime_explanation = explain_instance_lime(
                            lime_explainer, model, instance, feature_cols
                        )
                        
                        if lime_explanation:
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                # Patient info
                                st.markdown("### 📋 Thông tin bệnh nhân")
                                for feature, value in instance.items():
                                    desc = feature_descriptions.get(feature, feature)
                                    st.write(f"**{feature}** ({desc}): {value}")
                                
                                # Prediction
                                y_pred = model.predict(instance.to_frame().T)[0]
                                y_proba = model.predict_proba(instance.to_frame().T)[0, 1]
                                
                                st.markdown(f"""
                                **Dự đoán:** {'Nguy cơ cao' if y_pred == 1 else 'Nguy cơ thấp'}  
                                **Xác suất:** {y_proba:.1%}
                                """)
                            
                            with col2:
                                # LIME plot
                                st.markdown("### 🍋 LIME Feature Contributions")
                                fig_lime = create_lime_plot(lime_explanation)
                                if fig_lime:
                                    st.plotly_chart(fig_lime, use_container_width=True)
                            
                            # LIME vs SHAP comparison
                            st.markdown("### 🆚 So sánh LIME vs SHAP")
                            
                            st.markdown("""
                            <div class="interpretation-box">
                                <h4>🔍 Điểm khác biệt giữa LIME và SHAP:</h4>
                                <ul>
                                    <li><strong>LIME</strong>: Tạo mô hình đơn giản xung quanh điểm cần giải thích</li>
                                    <li><strong>SHAP</strong>: Sử dụng lý thuyết Game Theory để phân bổ đóng góp</li>
                                    <li><strong>LIME</strong>: Nhanh hơn, dễ hiểu</li>
                                    <li><strong>SHAP</strong>: Chính xác hơn, nhất quán hơn</li>
                                </ul>
                            </div>
                            """, unsafe_allow_html=True)
    
    with tab4:
        st.markdown("### 📊 SHAP Feature Dependence Plots")
        st.markdown("Phân tích mối quan hệ giữa giá trị feature và SHAP value")
        
        if 'shap_values' in locals() and shap_values is not None:
            # Feature selector
            selected_feature = st.selectbox(
                "Chọn feature để phân tích:",
                processed_feature_names,
                format_func=lambda x: f"{x} ({feature_descriptions.get(x, x)})"
            )
            
            # Convert to list if it's numpy array and find index
            feature_names_list = list(processed_feature_names)
            feature_idx = feature_names_list.index(selected_feature)
            
            # Create dependence plot
            fig_dependence = create_feature_dependence_plot(
                shap_values, processed_feature_names, X_processed, feature_idx
            )
            
            if fig_dependence:
                st.plotly_chart(fig_dependence, use_container_width=True)
                
                # Interpretation
                st.markdown(f"""
                <div class="interpretation-box">
                    <h4>📖 Giải thích Dependence Plot cho {selected_feature}:</h4>
                    <ul>
                        <li><strong>Trục X</strong>: Giá trị của feature {selected_feature}</li>
                        <li><strong>Trục Y</strong>: SHAP value (ảnh hưởng đến dự đoán)</li>
                        <li><strong>Màu sắc</strong>: Thể hiện cường độ ảnh hưởng</li>
                        <li><strong>Xu hướng</strong>: Cho thấy mối quan hệ giữa feature và dự đoán</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Vui lòng chạy Global Analysis trước để tính SHAP values")
    
    # Summary and Recommendations
    st.markdown("## 📋 Tóm tắt và Khuyến nghị")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### ✅ Lợi ích của XAI:
        - **Tin cậy**: Hiểu được logic của mô hình
        - **Minh bạch**: Giải thích được cho bệnh nhân
        - **Cải thiện**: Phát hiện bias và lỗi trong mô hình
        - **Tuân thủ**: Đáp ứng yêu cầu pháp lý về AI
        """)
    
    with col2:
        st.markdown("""
        ### 💡 Khuyến nghị sử dụng:
        - **SHAP Global**: Hiểu overall behavior của mô hình
        - **SHAP Local**: Giải thích từng trường hợp cụ thể
        - **LIME**: Kiểm tra và so sánh với SHAP
        - **Dependence**: Phân tích mối quan hệ feature-prediction
        """)
    
    # Footer warning
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        ⚠️ <strong>Lưu ý:</strong> Kết quả XAI chỉ giải thích cách mô hình hoạt động, không thay thế chẩn đoán y tế chuyên nghiệp.
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()