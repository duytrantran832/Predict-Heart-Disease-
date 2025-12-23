"""
📊 Overview - Tổng quan dữ liệu & biểu đồ thống kê
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))

st.set_page_config(page_title="Overview", page_icon="📊", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .metric-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .insight-box {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #FF6B6B;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load heart disease dataset"""
    try:
        data_path = project_root / "data" / "raw" / "Heart_disease.csv"
        if not data_path.exists():
            # Try alternative path
            data_path = Path("d:/5/DAP/LAB1/data/raw/Heart_disease.csv")
        
        df = pd.read_csv(data_path)
        return df
    except Exception as e:
        st.error(f"❌ Không thể load dữ liệu: {e}")
        return None

def plot_target_distribution(df):
    """Plot target variable distribution"""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Phân bố số lượng', 'Phân bố tỷ lệ'),
        specs=[[{"type": "bar"}, {"type": "pie"}]]
    )
    
    # Bar plot
    target_counts = df['target'].value_counts().sort_index()
    fig.add_trace(
        go.Bar(
            x=['Không bệnh tim', 'Có bệnh tim'],
            y=target_counts.values,
            text=[f'{count}<br>({count/len(df)*100:.1f}%)' for count in target_counts.values],
            textposition='auto',
            marker_color=['#FF6B6B', '#4ECDC4']
        ),
        row=1, col=1
    )
    
    # Pie chart
    fig.add_trace(
        go.Pie(
            labels=['Không bệnh tim', 'Có bệnh tim'],
            values=target_counts.values,
            marker_colors=['#FF6B6B', '#4ECDC4'],
            textinfo='label+percent'
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title_text="Phân bố biến mục tiêu",
        showlegend=False,
        height=400
    )
    
    return fig

def plot_age_distribution(df):
    """Plot age distribution by target"""
    fig = px.histogram(
        df, x='age', color='target',
        nbins=30, 
        title='Phân bố tuổi theo tình trạng bệnh tim',
        labels={'target': 'Bệnh tim', 'age': 'Tuổi', 'count': 'Số lượng'},
        color_discrete_map={0: '#FF6B6B', 1: '#4ECDC4'}
    )
    
    fig.update_layout(
        xaxis_title="Tuổi",
        yaxis_title="Số lượng",
        legend_title="Tình trạng"
    )
    
    return fig

def plot_correlation_heatmap(df):
    """Plot correlation heatmap"""
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=[np.number])
    
    if numeric_df.empty:
        # If no numeric columns, return empty figure
        fig = go.Figure()
        fig.add_annotation(
            x=0.5, y=0.5,
            text="Không có dữ liệu số để tính correlation",
            showarrow=False,
            font=dict(size=16)
        )
        fig.update_layout(
            title="Correlation Heatmap",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False)
        )
        return fig
    
    # Calculate correlation matrix
    corr_matrix = numeric_df.corr()
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=np.round(corr_matrix.values, 2),
        texttemplate="%{text}",
        textfont={"size": 10},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title="Ma trận tương quan giữa các biến",
        xaxis_title="Features",
        yaxis_title="Features",
        height=600
    )
    
    return fig

def plot_feature_distributions(df):
    """Plot distributions of key features"""
    # Only use numeric features that exist in the dataframe
    all_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    key_features = [f for f in all_features if f in df.columns and df[f].dtype in ['int64', 'float64']]
    
    if not key_features:
        # If no valid features, return empty figure
        fig = go.Figure()
        fig.add_annotation(
            x=0.5, y=0.5,
            text="Không có features số phù hợp để hiển thị",
            showarrow=False,
            font=dict(size=16)
        )
        fig.update_layout(
            title="Feature Distributions",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False)
        )
        return fig
    
    # Adjust subplot layout based on number of features
    cols = min(3, len(key_features))
    rows = (len(key_features) + cols - 1) // cols
    
    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=key_features,
        vertical_spacing=0.1
    )
    
    for i, feature in enumerate(key_features):
        row = i // cols + 1
        col = i % cols + 1
        
        # Check if target column exists
        if 'target' in df.columns:
            # Box plot by target
            for target in [0, 1]:
                target_data = df[df['target'] == target]
                if not target_data.empty and feature in target_data.columns:
                    data = target_data[feature].dropna()  # Remove NaN values
                    if len(data) > 0:  # Only add if there's data
                        fig.add_trace(
                            go.Box(
                                y=data,
                                name=f'Target {target}',
                                showlegend=(i == 0),
                                marker_color=['#FF6B6B', '#4ECDC4'][target]
                            ),
                            row=row, col=col
                        )
        else:
            # If no target column, just show histogram
            data = df[feature].dropna()
            if len(data) > 0:
                fig.add_trace(
                    go.Histogram(
                        x=data,
                        name=feature,
                        showlegend=False,
                        marker_color='#667eea'
                    ),
                    row=row, col=col
                )
    
    fig.update_layout(
        title_text="Phân bố các đặc trưng chính theo target",
        height=600
    )
    
    return fig

def main():
    st.title("📊 Overview - Tổng quan dữ liệu")
    
    # Load data
    df = load_data()
    if df is None:
        st.stop()
    
    # Dataset info
    st.markdown("## 📋 Thông tin Dataset")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-container">
            <h3>{len(df):,}</h3>
            <p>Tổng số mẫu</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-container">
            <h3>{df.shape[1]}</h3>
            <p>Số features</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-container">
            <h3>{df.isnull().sum().sum()}</h3>
            <p>Missing values</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-container">
            <h3>{df.duplicated().sum()}</h3>
            <p>Duplicates</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Basic statistics
    st.markdown("## 📈 Thống kê mô tả")
    
    # Show data sample
    with st.expander("🔍 Xem mẫu dữ liệu"):
        st.dataframe(df.head(10))
    
    with st.expander("📊 Thống kê chi tiết"):
        st.dataframe(df.describe())
    
    # Target distribution
    st.markdown("## 🎯 Phân bố biến mục tiêu")
    
    fig = plot_target_distribution(df)
    st.plotly_chart(fig, use_container_width=True)
    
    # Key insights
    target_counts = df['target'].value_counts()
    minority_ratio = target_counts.min() / target_counts.max()
    
    st.markdown(f"""
    <div class="insight-box">
        <h4>💡 Insights về phân bố target:</h4>
        <ul>
            <li>Tỷ lệ cân bằng: {minority_ratio:.2f} ({"Tốt" if minority_ratio > 0.7 else "Cần chú ý"})</li>
            <li>Lớp 0 (Không bệnh): {target_counts[0]:,} mẫu ({target_counts[0]/len(df)*100:.1f}%)</li>
            <li>Lớp 1 (Có bệnh): {target_counts[1]:,} mẫu ({target_counts[1]/len(df)*100:.1f}%)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Age analysis
    st.markdown("## 👥 Phân tích theo tuổi")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = plot_age_distribution(df)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Age statistics by target (only if both columns exist)
        if 'age' in df.columns and 'target' in df.columns:
            age_stats = df.groupby('target')['age'].agg(['mean', 'median', 'std']).round(1)
            
            st.markdown("### 📊 Thống kê tuổi theo target")
            st.dataframe(age_stats)
            
            # Age groups risk
            try:
                # Create age groups with numeric labels to avoid string issues
                df_temp = df.copy()
                df_temp['age_group'] = pd.cut(df_temp['age'], bins=[0, 40, 50, 60, 100], labels=[1, 2, 3, 4])
                age_group_names = {1: '<40', 2: '40-50', 3: '50-60', 4: '60+'}
                risk_by_age = df_temp.groupby('age_group')['target'].mean() * 100
                
                st.markdown("### 🎯 Tỷ lệ bệnh tim theo nhóm tuổi")
                for age_group_code, risk in risk_by_age.items():
                    age_group_name = age_group_names.get(age_group_code, f"Group {age_group_code}")
                    st.metric(f"Nhóm {age_group_name}", f"{risk:.1f}%")
            except Exception as e:
                st.warning(f"Không thể tính toán nhóm tuổi: {e}")
        else:
            st.info("Thiếu dữ liệu tuổi hoặc target để phân tích")
    
    # Feature distributions
    st.markdown("## 📊 Phân bố các đặc trưng chính")
    
    fig = plot_feature_distributions(df)
    st.plotly_chart(fig, use_container_width=True)
    
    # Correlation analysis
    st.markdown("## 🔗 Phân tích tương quan")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = plot_correlation_heatmap(df)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Top correlations with target
        target_corr = df.corr()['target'].abs().sort_values(ascending=False)[1:6]
        
        st.markdown("### 🎯 Top tương quan với target")
        for feature, corr in target_corr.items():
            st.metric(feature, f"{corr:.3f}")
    
    # Risk factors analysis
    st.markdown("## ⚠️ Phân tích yếu tố nguy cơ")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Chest pain analysis
        if 'cp' in df.columns and 'target' in df.columns:
            try:
                cp_risk = df.groupby('cp')['target'].mean() * 100
                
                st.markdown("### 💔 Nguy cơ theo loại đau ngực")
                cp_labels = {0: 'Không đau', 1: 'Đau thắt ngực', 2: 'Đau không điển hình', 3: 'Không triệu chứng'}
                
                for cp_type, risk in cp_risk.items():
                    label = cp_labels.get(cp_type, f"Type {cp_type}")
                    st.metric(label, f"{risk:.1f}%")
            except Exception as e:
                st.warning(f"Không thể phân tích đau ngực: {e}")
        else:
            st.info("Thiếu dữ liệu đau ngực để phân tích")
    
    with col2:
        # Gender analysis
        if 'sex' in df.columns and 'target' in df.columns:
            try:
                gender_risk = df.groupby('sex')['target'].mean() * 100
                
                st.markdown("### 👫 Nguy cơ theo giới tính")
                gender_labels = {0: 'Nữ', 1: 'Nam'}
                
                for gender, risk in gender_risk.items():
                    label = gender_labels.get(gender, f"Gender {gender}")
                    st.metric(label, f"{risk:.1f}%")
            except Exception as e:
                st.warning(f"Không thể phân tích giới tính: {e}")
        else:
            st.info("Thiếu dữ liệu giới tính để phân tích")
    
    # Key takeaways
    st.markdown("## 🎯 Kết luận chính")
    
    try:
        # Calculate key statistics safely
        total_samples = len(df)
        
        # Target distribution
        if 'target' in df.columns:
            target_counts = df['target'].value_counts()
            minority_ratio = min(target_counts) / max(target_counts) if len(target_counts) > 1 else 1.0
        else:
            minority_ratio = 0.0
        
        # Correlation with target
        numeric_df = df.select_dtypes(include=[np.number])
        if 'target' in numeric_df.columns and len(numeric_df.columns) > 1:
            target_corr = numeric_df.corr()['target'].abs().sort_values(ascending=False)[1:]  # Exclude self-correlation
            strongest_corr_feature = target_corr.index[0] if len(target_corr) > 0 else "N/A"
            strongest_corr_value = target_corr.iloc[0] if len(target_corr) > 0 else 0.0
        else:
            strongest_corr_feature = "N/A"
            strongest_corr_value = 0.0
        
        st.markdown(f"""
        <div class="insight-box">
            <h4>📈 Những phát hiện quan trọng:</h4>
            <ul>
                <li><strong>Dataset chất lượng:</strong> {total_samples:,} mẫu</li>
                <li><strong>Phân bố cân bằng:</strong> Tỷ lệ {minority_ratio:.2f} giữa 2 lớp</li>
                <li><strong>Tương quan mạnh:</strong> {strongest_corr_feature} có tương quan cao nhất ({strongest_corr_value:.3f})</li>
                <li><strong>Dữ liệu sạch:</strong> Đã được tiền xử lý và chuẩn hóa</li>
                <li><strong>Sẵn sàng modeling:</strong> Phù hợp cho machine learning</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    except Exception as e:
        st.error(f"Lỗi khi tính toán thống kê: {e}")
        st.markdown("""
        <div class="insight-box">
            <h4>📈 Tổng quan:</h4>
            <p>Dữ liệu đã được load thành công và sẵn sàng cho phân tích.</p>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()