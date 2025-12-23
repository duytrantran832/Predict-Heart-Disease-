"""
📊 Model Metrics - Hiệu suất mô hình, confusion matrix, ROC curve
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))

st.set_page_config(page_title="Model Metrics", page_icon="📊", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-size: 1.2rem;
        opacity: 0.9;
    }
    
    .performance-section {
        background: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .interpretation-box {
        background: #e3f2fd;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
    }
    
    .comparison-table {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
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

@st.cache_data
def load_test_data():
    """Load test data for evaluation"""
    try:
        test_path = project_root / "data" / "processed" / "splits" / "test.csv"
        if not test_path.exists():
            test_path = Path("d:/5/DAP/LAB1/data/processed/splits/test.csv")
        
        df = pd.read_csv(test_path)
        return df
    except Exception as e:
        st.error(f"❌ Không thể load dữ liệu test: {e}")
        return None

@st.cache_data
def load_model_comparison():
    """Load model comparison results"""
    try:
        comparison_path = project_root / "models" / "artifacts" / "model_comparison.csv"
        if not comparison_path.exists():
            comparison_path = Path("d:/5/DAP/LAB1/models/artifacts/model_comparison.csv")
        
        df = pd.read_csv(comparison_path)
        return df
    except Exception as e:
        st.warning(f"⚠️ Không thể load kết quả so sánh mô hình: {e}")
        return None

def create_confusion_matrix_plot(y_true, y_pred):
    """Create confusion matrix visualization"""
    cm = confusion_matrix(y_true, y_pred)
    
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=['No Disease', 'Disease'],
        y=['No Disease', 'Disease'],
        color_continuous_scale='Blues',
        text_auto=True
    )
    
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        height=400
    )
    
    return fig

def create_roc_curve_plot(y_true, y_scores):
    """Create ROC curve visualization"""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    fig = go.Figure()
    
    # ROC curve
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name=f'ROC Curve (AUC = {roc_auc:.3f})',
        line=dict(color='darkorange', width=2)
    ))
    
    # Diagonal line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='navy', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title='ROC Curve',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=500,
        showlegend=True
    )
    
    return fig, roc_auc

def create_precision_recall_curve_plot(y_true, y_scores):
    """Create Precision-Recall curve visualization"""
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    avg_precision = average_precision_score(y_true, y_scores)
    
    fig = go.Figure()
    
    # PR curve
    fig.add_trace(go.Scatter(
        x=recall, y=precision,
        mode='lines',
        name=f'PR Curve (AP = {avg_precision:.3f})',
        line=dict(color='blue', width=2)
    ))
    
    # Baseline
    baseline = np.sum(y_true) / len(y_true)
    fig.add_hline(
        y=baseline, 
        line_dash="dash", 
        line_color="red",
        annotation_text=f"Baseline = {baseline:.3f}"
    )
    
    fig.update_layout(
        title='Precision-Recall Curve',
        xaxis_title='Recall',
        yaxis_title='Precision',
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=500
    )
    
    return fig, avg_precision

def create_feature_importance_plot(model, feature_names):
    """Create feature importance visualization"""
    try:
        # Get feature importance from the trained model
        if hasattr(model.named_steps['classifier'], 'feature_importances_'):
            importances = model.named_steps['classifier'].feature_importances_
            
            # Get feature names after preprocessing
            if hasattr(model.named_steps['preprocessor'], 'get_feature_names_out'):
                features = model.named_steps['preprocessor'].get_feature_names_out()
            else:
                features = feature_names
            
            # Create DataFrame
            importance_df = pd.DataFrame({
                'feature': features,
                'importance': importances
            }).sort_values('importance', ascending=True)
            
            # Take top 15 features
            top_features = importance_df.tail(15)
            
            fig = px.bar(
                top_features,
                x='importance',
                y='feature',
                orientation='h',
                title='Top 15 Feature Importances',
                labels={'importance': 'Importance Score', 'feature': 'Features'}
            )
            
            fig.update_layout(height=600, showlegend=False)
            
            return fig
        else:
            st.warning("Model không hỗ trợ feature importance")
            return None
    except Exception as e:
        st.error(f"Lỗi tạo feature importance plot: {e}")
        return None

def create_model_comparison_plot(comparison_df):
    """Create model comparison visualization"""
    if comparison_df is None:
        return None
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    
    fig = go.Figure()
    
    for metric in metrics:
        if metric in comparison_df.columns:
            fig.add_trace(go.Scatter(
                x=comparison_df['Model'],
                y=comparison_df[metric],
                mode='lines+markers',
                name=metric,
                line=dict(width=3),
                marker=dict(size=8)
            ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Models',
        yaxis_title='Score',
        yaxis=dict(range=[0, 1]),
        height=500,
        hovermode='x unified'
    )
    
    return fig

def calculate_additional_metrics(y_true, y_pred, y_scores):
    """Calculate additional performance metrics"""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,  # Recall
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'ppv': tp / (tp + fp) if (tp + fp) > 0 else 0,  # Precision
        'npv': tn / (tn + fn) if (tn + fn) > 0 else 0,
        'f1_score': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
    }
    
    return metrics

def interpret_model_performance(metadata):
    """Provide interpretation of model performance"""
    performance = metadata.get('performance', {})
    accuracy = performance.get('test_accuracy', 0)
    roc_auc = performance.get('test_roc_auc', 0)
    
    interpretations = []
    
    # Accuracy interpretation
    if accuracy >= 0.9:
        interpretations.append("🟢 **Accuracy xuất sắc** (≥90%): Mô hình có khả năng dự đoán rất tốt")
    elif accuracy >= 0.8:
        interpretations.append("🟡 **Accuracy tốt** (80-89%): Mô hình hoạt động ổn định")
    elif accuracy >= 0.7:
        interpretations.append("🟠 **Accuracy khá** (70-79%): Mô hình cần cải thiện")
    else:
        interpretations.append("🔴 **Accuracy thấp** (<70%): Mô hình cần được điều chỉnh")
    
    # ROC-AUC interpretation
    if roc_auc >= 0.9:
        interpretations.append("🟢 **ROC-AUC xuất sắc** (≥0.9): Khả năng phân biệt rất tốt")
    elif roc_auc >= 0.8:
        interpretations.append("🟡 **ROC-AUC tốt** (0.8-0.89): Khả năng phân biệt tốt")
    elif roc_auc >= 0.7:
        interpretations.append("🟠 **ROC-AUC khá** (0.7-0.79): Khả năng phân biệt khá")
    else:
        interpretations.append("🔴 **ROC-AUC thấp** (<0.7): Khả năng phân biệt kém")
    
    return interpretations

def main():
    st.title("📊 Model Metrics - Đánh giá hiệu suất mô hình")
    
    # Load data
    model = load_model()
    metadata = load_metadata()
    test_data = load_test_data()
    comparison_df = load_model_comparison()
    
    if model is None or metadata is None:
        st.error("❌ Không thể load mô hình hoặc metadata")
        st.stop()
    
    # Model Overview
    st.markdown("## 🎯 Tổng quan mô hình")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Get performance metrics from metadata
    performance = metadata.get('performance', {})
    
    with col1:
        accuracy = performance.get('test_accuracy', 0)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Accuracy</div>
            <div class="metric-value">{accuracy:.3f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        roc_auc = performance.get('test_roc_auc', 0)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">ROC-AUC</div>
            <div class="metric-value">{roc_auc:.3f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        precision = performance.get('test_precision', 0)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Precision</div>
            <div class="metric-value">{precision:.3f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        recall = performance.get('test_recall', 0)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Recall</div>
            <div class="metric-value">{recall:.3f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Model Information
    st.markdown("### ℹ️ Thông tin mô hình")
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_type = metadata.get('model_type', 'Unknown')
        train_date = metadata.get('train_date', 'Unknown')
        data_shape = metadata.get('data_shape', [0, 0])
        
        st.info(f"""
        **Thuật toán:** {model_type}
        **Training date:** {train_date[:10] if train_date != 'Unknown' else 'Unknown'}
        **Data shape:** {data_shape[0]:,} samples, {data_shape[1]} features
        """)
    
    with col2:
        features = metadata.get('features', [])
        class_dist = metadata.get('class_distribution', {})
        is_balanced = metadata.get('data_balanced', False)
        
        st.info(f"""
        **Số features:** {len(features)}
        **Class 0:** {class_dist.get('0', 'Unknown'):,} samples
        **Class 1:** {class_dist.get('1', 'Unknown'):,} samples
        **Balanced:** {'Có' if is_balanced else 'Không'}
        """)
    
    # Performance Interpretation
    st.markdown("### 🔍 Đánh giá hiệu suất")
    
    interpretations = interpret_model_performance(metadata)
    
    st.markdown(f"""
    <div class="interpretation-box">
        <h4>💡 Giải thích kết quả:</h4>
        <ul>
    """, unsafe_allow_html=True)
    
    for interpretation in interpretations:
        st.markdown(f"<li>{interpretation}</li>", unsafe_allow_html=True)
    
    st.markdown("</ul></div>", unsafe_allow_html=True)
    
    # Detailed Metrics with Test Data
    if test_data is not None:
        st.markdown("## 📈 Phân tích chi tiết trên dữ liệu test")
        
        # Prepare test data
        feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        
        X_test = test_data[feature_cols]
        y_test = test_data['target']
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_scores = model.predict_proba(X_test)[:, 1]
        
        # Create visualizations
        tab1, tab2, tab3, tab4 = st.tabs(["🔄 Confusion Matrix", "📊 ROC Curve", "📈 PR Curve", "🎯 Feature Importance"])
        
        with tab1:
            st.markdown("### Confusion Matrix")
            fig_cm = create_confusion_matrix_plot(y_test, y_pred)
            st.plotly_chart(fig_cm, use_container_width=True)
            
            # Additional metrics
            additional_metrics = calculate_additional_metrics(y_test, y_pred, y_scores)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Sensitivity (Recall)", f"{additional_metrics['sensitivity']:.3f}")
                st.metric("Specificity", f"{additional_metrics['specificity']:.3f}")
            
            with col2:
                st.metric("PPV (Precision)", f"{additional_metrics['ppv']:.3f}")
                st.metric("NPV", f"{additional_metrics['npv']:.3f}")
            
            with col3:
                st.metric("F1-Score", f"{additional_metrics['f1_score']:.3f}")
            
        with tab2:
            st.markdown("### ROC Curve")
            fig_roc, roc_auc = create_roc_curve_plot(y_test, y_scores)
            st.plotly_chart(fig_roc, use_container_width=True)
            
            st.markdown(f"""
            <div class="interpretation-box">
                <h4>📖 Giải thích ROC Curve:</h4>
                <ul>
                    <li><strong>AUC = {roc_auc:.3f}</strong>: Diện tích dưới đường cong ROC</li>
                    <li><strong>AUC = 1.0</strong>: Classifier hoàn hảo</li>
                    <li><strong>AUC = 0.5</strong>: Classifier ngẫu nhiên</li>
                    <li><strong>AUC > 0.8</strong>: Classifier tốt</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with tab3:
            st.markdown("### Precision-Recall Curve")
            fig_pr, avg_precision = create_precision_recall_curve_plot(y_test, y_scores)
            st.plotly_chart(fig_pr, use_container_width=True)
            
            st.markdown(f"""
            <div class="interpretation-box">
                <h4>📖 Giải thích PR Curve:</h4>
                <ul>
                    <li><strong>Average Precision = {avg_precision:.3f}</strong></li>
                    <li><strong>Precision</strong>: Tỷ lệ dự đoán đúng trong các ca dương tính</li>
                    <li><strong>Recall</strong>: Tỷ lệ phát hiện được các ca dương tính thực sự</li>
                    <li><strong>PR Curve</strong>: Hữu ích khi dữ liệu mất cân bằng</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with tab4:
            st.markdown("### Feature Importance")
            fig_importance = create_feature_importance_plot(model, feature_cols)
            if fig_importance:
                st.plotly_chart(fig_importance, use_container_width=True)
                
                st.markdown("""
                <div class="interpretation-box">
                    <h4>📖 Giải thích Feature Importance:</h4>
                    <ul>
                        <li><strong>Importance score cao</strong>: Feature có ảnh hưởng lớn đến dự đoán</li>
                        <li><strong>Importance score thấp</strong>: Feature ít quan trọng</li>
                        <li><strong>Top features</strong>: Các yếu tố quan trọng nhất trong chẩn đoán</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
    
    # Model Comparison
    if comparison_df is not None:
        st.markdown("## 🆚 So sánh các mô hình")
        
        # Comparison plot
        fig_comparison = create_model_comparison_plot(comparison_df)
        if fig_comparison:
            st.plotly_chart(fig_comparison, use_container_width=True)
        
        # Comparison table
        st.markdown("### 📋 Bảng so sánh chi tiết")
        
        st.markdown('<div class="comparison-table">', unsafe_allow_html=True)
        
        # Format the dataframe for better display
        display_df = comparison_df.copy()
        for col in display_df.columns:
            if col != 'Model' and display_df[col].dtype in ['float64', 'float32']:
                display_df[col] = display_df[col].round(3)
        
        st.dataframe(display_df, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Best model highlight
        if 'ROC-AUC' in comparison_df.columns:
            best_model_idx = comparison_df['ROC-AUC'].idxmax()
            best_model = comparison_df.loc[best_model_idx, 'Model']
            best_auc = comparison_df.loc[best_model_idx, 'ROC-AUC']
            
            st.success(f"🏆 **Mô hình tốt nhất:** {best_model} (ROC-AUC: {best_auc:.3f})")
    
    # Cross-Validation Results
    if 'cv_scores' in metadata:
        st.markdown("## 🔄 Kết quả Cross-Validation")
        
        cv_scores = metadata['cv_scores']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("CV Mean", f"{np.mean(cv_scores):.3f}")
        
        with col2:
            st.metric("CV Std", f"{np.std(cv_scores):.3f}")
        
        with col3:
            st.metric("CV Range", f"{np.min(cv_scores):.3f} - {np.max(cv_scores):.3f}")
        
        # CV scores plot
        fig_cv = px.box(
            y=cv_scores,
            title="Cross-Validation Scores Distribution"
        )
        fig_cv.update_layout(height=400)
        st.plotly_chart(fig_cv, use_container_width=True)
    
    # Model Limitations and Recommendations
    st.markdown("## ⚠️ Hạn chế và khuyến nghị")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🚨 Hạn chế của mô hình:
        - Dựa trên dữ liệu lịch sử, có thể không phản ánh tình hình hiện tại
        - Không thay thế được chẩn đoán của bác sĩ chuyên khoa
        - Hiệu suất có thể thay đổi với dữ liệu mới
        - Cần được cập nhật định kỳ
        """)
    
    with col2:
        st.markdown("""
        ### 💡 Khuyến nghị cải thiện:
        - Thu thập thêm dữ liệu để cải thiện độ chính xác
        - Thử nghiệm các thuật toán khác
        - Feature engineering nâng cao
        - Ensemble methods để tăng độ tin cậy
        """)
    
    # Export Results
    st.markdown("## 📥 Xuất kết quả")
    
    if st.button("📊 Tạo báo cáo hiệu suất"):
        # Create performance report
        report_data = {
            'model_info': metadata,
            'test_metrics': performance if test_data is not None else None,
            'comparison': comparison_df.to_dict() if comparison_df is not None else None
        }
        
        import json
        report_json = json.dumps(report_data, indent=2, ensure_ascii=False)
        
        st.download_button(
            label="📥 Tải báo cáo JSON",
            data=report_json,
            file_name="model_performance_report.json",
            mime="application/json"
        )

if __name__ == "__main__":
    main()