import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import streamlit.components.v1 as components

# 1. 加载模型和特征名
model = joblib.load("rf_model.pkl")
features = joblib.load("feature_names.pkl")
explainer = shap.TreeExplainer(model)

# 2. 页面标题
st.title("🩺 Prolonged Hospitalization Risk Calculator (LOHS ≥14 days)")

# 3. 输入表单
st.header("📋 Enter Patient Data")
user_input = {}

user_input["SteroidDose"] = st.number_input("Steroid Dose (mg)", min_value=0.0, step=10.0)
user_input["WBC"] = st.number_input("White Blood Cell (×10⁹/L)", min_value=0.0, step=0.1)
user_input["NLR"] = st.number_input("Neutrophil-to-Lymphocyte Ratio", min_value=0.0, step=0.1)
user_input["PLR"] = st.number_input("Platelet-to-Lymphocyte Ratio", min_value=0.0, step=0.1)
user_input["CRP"] = st.number_input("C-Reactive Protein (mg/L)", min_value=0.0, step=0.1)
user_input["RDW"] = st.number_input("Red Cell Distribution Width (%)", min_value=0.0, step=0.1)
user_input["PaCO2"] = st.number_input("PaCO₂ (mmHg)", min_value=0.0, step=1.0)
user_input["Albumin"] = st.number_input("Albumin (g/L)", min_value=0.0, step=0.1)
user_input["cTnI"] = st.number_input("Cardiac Troponin I (μg/L)", min_value=0.0, step=0.01)

# 4. 预测与解释
if st.button("🔍 Predict Risk"):
    input_df = pd.DataFrame([user_input])[features]
    
    # 模型预测
    prob = model.predict_proba(input_df)[0][1]
    result = "High Risk (LOHS ≥14 days)" if prob > 0.5 else "Low Risk (LOHS <14 days)"

    # 显示结果
    st.subheader("📊 Prediction Result")
    st.write(f"**Predicted Probability:** `{prob:.3f}`")
    st.write(f"**Classification:** `{result}`")

    # 5. 显示整体变量重要性图（预先保存为图片）
    st.subheader("📌 Feature Importance (Model Level)")
    st.image("importance.png", width=800)

    # 6. SHAP Summary beeswarm plot
    st.subheader("🌀 SHAP Summary Plot (Beeswarm)")
    st.image("shap_beeswarm.png", width=800)

    # 7. SHAP Force Plot（用户个体解释）
    st.subheader("🧠 SHAP Force Plot (This Patient)")
    import shap
    import streamlit.components.v1 as components

# 计算当前输入样本的 SHAP 值
# SHAP explainer
if st.button("Predict Risk"):

    # 1️⃣ 构造输入
    input_df = pd.DataFrame([user_input])[features]

    # 2️⃣ 预测
    prob = model.predict_proba(input_df)[0][1]
    st.subheader("Prediction Result")
    st.write(f"Predicted probability: {prob:.3f}")

    # 3️⃣ SHAP（只在有输入时才算）
    st.subheader("🧠 SHAP Force Plot (This Patient)")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)

    # 二分类：取正类
    shap_value = shap_values[0, :, 1]
    expected_value = explainer.expected_value[1]

    force_plot = shap.plots.force(
        base_value=expected_value,
        shap_values=shap_value,
        features=input_df.iloc[0],
        show=False
    )

    shap.save_html("force_plot.html", force_plot)
    components.html(open("force_plot.html").read(), height=300)
# 8. 页面结尾
st.markdown("---")
st.markdown("Developed by You · Powered by Streamlit + SHAP")