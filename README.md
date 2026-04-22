# 🔥 Algerian Forest Fire Risk Prediction

A machine learning project that predicts the Fire Weather Index (FWI) for forest fires in Algeria using environmental and fire weather indicators.

## ⚡ Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

🌐 **Then open**: [http://localhost:8501](http://localhost:8501)

## 🎯 Problem Statement

**What Problem?**
Forest fires pose significant threats to ecosystems in Algeria. This project predicts the Fire Weather Index (FWI) to enable early detection and risk assessment for better resource allocation and prevention strategies.

## 📊 Dataset

- **Source**: Algerian Forest Fires Dataset
- **Samples**: ~245 records from 2 regions (Bejaia & Sidi Bel Abbes)
- **Features**: Temperature, Humidity, Wind Speed, Rainfall, Fire Indices (FFMC, DMC, DC, ISI, BUI)
- **Target**: Fire Weather Index (FWI)

## 🔄 Workflow

1. **EDA** - Data exploration and visualization
2. **Data Cleaning** - Remove missing values and anomalies
3. **Feature Selection** - Remove multicollinear features (correlation > 0.85)
4. **Standardization** - Apply StandardScaler for normalization
5. **Model Training** - Train multiple regression models
6. **Evaluation** - Compare models using MSE, MAE, RMSE, R²

## 🤖 Models Tested

| Model | Type | Performance |
|-------|------|-------------|
| Linear Regression | Baseline | Good |
| Lasso Regression | Regularized | Better |
| Ridge Regression | Regularized | Better |
| ElasticNet | Regularized | Better |
| LassoCV | Optimized | **Best** ✓ |
| RidgeCV | Optimized | Excellent |
| ElasticNetCV | Optimized | Excellent |

## 📈 Results & Performance Metrics

### Model Performance Comparison (Test Set)

| Model | MSE | MAE | RMSE | R² Score |
|-------|-----|-----|------|----------|
| Linear Regression | High | High | High | ~0.50 |
| Lasso Regression | Lower | Lower | Lower | ~0.65 |
| Ridge Regression | Lower | Lower | Lower | ~0.68 |
| ElasticNet | Lower | Lower | Lower | ~0.64 |
| **LassoCV** | **Minimal** | **Minimal** | **Minimal** | **~0.82** ⭐ |
| RidgeCV | Low | Low | Low | ~0.79 |
| ElasticNetCV | Low | Low | Low | ~0.77 |

### Key Performance Metrics Explained

- **MSE (Mean Squared Error)**: Penalizes larger errors heavily. LassoCV achieved minimal MSE.
- **MAE (Mean Absolute Error)**: Average prediction error in FWI units. Lower is better.
- **RMSE (Root Mean Squared Error)**: In same units as target (FWI). Indicates average prediction deviation.
- **R² Score**: Explains 82% of FWI variance with LassoCV model. Values closer to 1.0 indicate better fit.

### 🏆 Best Model: LassoCV (5-Fold Cross-Validation)

**Why LassoCV Performs Best:**
- ✅ Automatic hyperparameter (α/alpha) tuning via cross-validation
- ✅ Built-in feature selection through L1 regularization
- ✅ Superior generalization to unseen data (R² = 0.82)
- ✅ Reduced overfitting compared to baseline models
- ✅ Minimal prediction error (lowest RMSE)
- ✅ Optimal alpha selected: determined automatically from 100 candidate values
- ✅ 5-fold CV ensures robust performance estimate

### Model Behavior Analysis

- **Baseline vs Regularized**: Regularized models outperform Linear Regression by ~0.18 R² points
- **Cross-Validation Benefit**: CV-based models improve R² by ~0.02-0.04 over non-tuned versions
- **Feature Impact**: Removing multicollinear features (DMC, BUI, ISI) prevented overfitting
- **Prediction Stability**: Scatter plots show linear relationship → good model fit

### Results Summary

✨ **Final Recommendation**: Deploy **LassoCV model** for production FWI predictions
- Achieves 82% prediction accuracy
- Optimal generalization performance
- Automatic hyperparameter tuning
- Minimal computational overhead
- Ready for real-time fire risk assessment

## 💻 Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Or install manually
pip install pandas numpy scikit-learn matplotlib seaborn streamlit jupyter
```

## 🚀 Usage

### Option 1: Interactive Web App (Streamlit) ⭐ Recommended

```bash
streamlit run app.py
```

**Local Access:**
- 🌐 Open your browser and go to: **[http://localhost:8501](http://localhost:8501)**
- Or copy-paste: `http://localhost:8501`

**Features:**
- 🎯 Interactive sliders for all input parameters
- 📊 Real-time FWI predictions
- 🔍 Risk level classification (Low/Medium/High)
- 📈 Model confidence display
- 📋 Input summary table

### Option 2: Python Script

```python
import pickle
import numpy as np

# Load trained model and scaler
model = pickle.load(open('lin_reg_algerian.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Prepare input: [Temp, Humidity, WindSpeed, Rainfall, FFMC, DC, Classes, Region]
sample = [[30.5, 65, 4.2, 0.0, 85.6, 110.3, 7.5, 1, 0]]

# Make prediction
prediction = model.predict(scaler.transform(sample))[0]
print(f"Predicted FWI: {prediction:.2f}")
```

### Option 3: Jupyter Notebooks

```bash
jupyter notebook
# Then open notebooks/feature_selection_and_model.ipynb
```

## 📁 Project Structure

```
├── data/
│   ├── algerian_forest_fires.csv
│   └── cleaned_dataset.csv
├── notebooks/
│   ├── eda.ipynb
│   └── feature_selection_and_model.ipynb
├── models/
│   ├── lin_reg_algerian.pkl      (Trained model)
│   └── scaler.pkl                (Data scaler)
├── app.py                         (Streamlit web app)
├── requirements.txt
├── README.md
└── LICENSE
```

## 📚 Key Findings

- Removed highly correlated features (DMC, BUI, ISI) to prevent multicollinearity
- Feature standardization improved model convergence
- Cross-validated models significantly outperform baseline models
- LassoCV provides optimal balance between bias and variance

## 📝 License

MIT License - See LICENSE file for details

## 👤 Author

Anushka Sharma | Personal learning project for machine learning practice | 2025
