"""
Tools for pandas data analysis and EDA
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json

class HeartDataAnalyzer:
    def __init__(self):
        self.data_path = Path("data/raw/Heart_disease.csv")
        self.df = None
        self.load_data()
    
    def load_data(self):
        """Load heart disease dataset"""
        try:
            data_path = Path(__file__).parent.parent.parent / "data" / "raw" / "Heart_disease.csv"
            if data_path.exists():
                self.df = pd.read_csv(data_path)
            else:
                # Fallback path
                alt_path = Path("d:/5/DAP/LAB1/data/raw/Heart_disease.csv")
                if alt_path.exists():
                    self.df = pd.read_csv(alt_path)
                else:
                    raise FileNotFoundError("Cannot find heart disease dataset")
        except Exception as e:
            print(f"Error loading data: {e}")
            self.df = None
    
    def get_basic_stats(self):
        """Get basic statistics about the dataset"""
        if self.df is None:
            return "Dataset not available"
        
        stats = {
            "total_patients": len(self.df),
            "features": list(self.df.columns),
            "target_distribution": self.df['target'].value_counts().to_dict(),
            "missing_values": self.df.isnull().sum().sum(),
            "duplicates": self.df.duplicated().sum()
        }
        return stats
    
    def get_risk_factors_analysis(self):
        """Analyze risk factors from the dataset"""
        if self.df is None:
            return "Dataset not available"
        
        analysis = {}
        
        # Age analysis
        age_stats = {
            "mean_age": self.df['age'].mean(),
            "age_risk_by_group": self.df.groupby(pd.cut(self.df['age'], bins=[0, 40, 50, 60, 100], 
                                                       labels=['<40', '40-50', '50-60', '60+']))['target'].mean().to_dict()
        }
        
        # Gender analysis
        gender_stats = {
            "gender_distribution": self.df['sex'].value_counts().to_dict(),
            "risk_by_gender": self.df.groupby('sex')['target'].mean().to_dict()
        }
        
        # Chest pain analysis
        cp_stats = {
            "chest_pain_types": self.df['cp'].value_counts().to_dict(),
            "risk_by_cp": self.df.groupby('cp')['target'].mean().to_dict()
        }
        
        # Blood pressure analysis
        bp_stats = {
            "mean_bp": self.df['trestbps'].mean(),
            "high_bp_risk": self.df[self.df['trestbps'] > 140]['target'].mean() if len(self.df[self.df['trestbps'] > 140]) > 0 else 0
        }
        
        # Cholesterol analysis
        chol_stats = {
            "mean_cholesterol": self.df['chol'].mean(),
            "high_chol_risk": self.df[self.df['chol'] > 240]['target'].mean() if len(self.df[self.df['chol'] > 240]) > 0 else 0
        }
        
        analysis = {
            "age": age_stats,
            "gender": gender_stats,
            "chest_pain": cp_stats,
            "blood_pressure": bp_stats,
            "cholesterol": chol_stats
        }
        
        return analysis
    
    def get_correlations(self):
        """Get correlation analysis"""
        if self.df is None:
            return "Dataset not available"
        
        # Correlation with target
        correlations = self.df.corr()['target'].abs().sort_values(ascending=False)
        return correlations.to_dict()
    
    def compare_patient_to_population(self, patient_data):
        """Compare a patient's data to the population"""
        if self.df is None:
            return "Dataset not available"
        
        comparison = {}
        
        for feature, value in patient_data.items():
            if feature in self.df.columns and feature != 'target':
                pop_mean = self.df[feature].mean()
                pop_std = self.df[feature].std()
                percentile = (self.df[feature] <= value).mean() * 100
                
                comparison[feature] = {
                    "patient_value": value,
                    "population_mean": pop_mean,
                    "population_std": pop_std,
                    "percentile": percentile,
                    "z_score": (value - pop_mean) / pop_std if pop_std > 0 else 0
                }
        
        return comparison
    
    def get_similar_patients(self, patient_data, n=10):
        """Find similar patients in the dataset"""
        if self.df is None:
            return "Dataset not available"
        
        # Calculate similarity based on key features
        key_features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'thalach']
        available_features = [f for f in key_features if f in patient_data and f in self.df.columns]
        
        if not available_features:
            return "No comparable features available"
        
        # Normalize features
        df_norm = self.df[available_features].copy()
        patient_norm = {}
        
        for feature in available_features:
            mean_val = self.df[feature].mean()
            std_val = self.df[feature].std()
            if std_val > 0:
                df_norm[feature] = (df_norm[feature] - mean_val) / std_val
                patient_norm[feature] = (patient_data[feature] - mean_val) / std_val
            else:
                df_norm[feature] = 0
                patient_norm[feature] = 0
        
        # Calculate distances
        distances = []
        for idx, row in df_norm.iterrows():
            distance = sum((row[f] - patient_norm[f])**2 for f in available_features)**0.5
            distances.append((idx, distance))
        
        # Get n most similar patients
        distances.sort(key=lambda x: x[1])
        similar_indices = [idx for idx, _ in distances[:n]]
        
        similar_patients = self.df.iloc[similar_indices]
        outcome_stats = {
            "total_similar": len(similar_patients),
            "with_heart_disease": similar_patients['target'].sum(),
            "risk_percentage": similar_patients['target'].mean() * 100
        }
        
        return outcome_stats
    
    def format_for_chatbot(self, analysis_type="basic"):
        """Format analysis results for chatbot display"""
        if analysis_type == "basic":
            stats = self.get_basic_stats()
            return f"""
📊 **Thống kê cơ bản về dataset:**
- Tổng số bệnh nhân: {stats['total_patients']:,}
- Số features: {len(stats['features'])}
- Phân bố target: {stats['target_distribution']}
- Dữ liệu thiếu: {stats['missing_values']} ô
- Dữ liệu trùng lặp: {stats['duplicates']} dòng
"""
        
        elif analysis_type == "risk_factors":
            analysis = self.get_risk_factors_analysis()
            return f"""
🔍 **Phân tích yếu tố nguy cơ:**

**Tuổi tác:**
- Tuổi trung bình: {analysis['age']['mean_age']:.1f}
- Nguy cơ theo nhóm tuổi: {analysis['age']['age_risk_by_group']}

**Giới tính:**
- Phân bố: {analysis['gender']['gender_distribution']}
- Nguy cơ theo giới: {analysis['gender']['risk_by_gender']}

**Huyết áp:**
- Trung bình: {analysis['blood_pressure']['mean_bp']:.1f} mmHg
- Nguy cơ với BP cao (>140): {analysis['blood_pressure']['high_bp_risk']:.2%}

**Cholesterol:**
- Trung bình: {analysis['cholesterol']['mean_cholesterol']:.1f} mg/dl
- Nguy cơ với chol cao (>240): {analysis['cholesterol']['high_chol_risk']:.2%}
"""
        
        elif analysis_type == "correlations":
            corr = self.get_correlations()
            top_corr = dict(list(corr.items())[:6])  # Top 5 + target itself
            return f"""
📈 **Tương quan với bệnh tim:**
{chr(10).join([f"- {feature}: {corr:.3f}" for feature, corr in top_corr.items() if feature != 'target'])}
"""
        
        return "Không có dữ liệu phân tích"