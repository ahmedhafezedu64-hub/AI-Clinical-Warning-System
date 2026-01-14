import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="AI Clinical Assistant", layout="wide")

# --- الجزء بتاع الـ AI (Training Phase) ---
@st.cache_resource
def train_ai_model():
    # بنجمع عينات من الملفات اللي إنت رفعتها عشان نعلم الموديل
    # الموديل هنا "بيذاكر" الفرق بين الحالات
    files = ['100.csv', '101.csv', '232.csv', '233.csv', '234.csv']
    X_train = []
    y_train = []
    
    for f in files:
        try:
            temp_df = pd.read_csv(f)
            # استخراج "المميزات" (Features) اللي الـ AI بيبص عليها
            sig = temp_df.iloc[:2000, 1].values
            features = [np.mean(sig), np.std(sig), np.max(sig), np.min(sig), np.std(np.diff(sig))]
            X_train.append(features)
            
            # بنحط "ليبل" (Label) للموديل: 100 و 101 سليم (0)، والباقي تعبان (1)
            label = 0 if f in ['100.csv', '101.csv'] else 1
            y_train.append(label)
        except:
            continue
            
    # بناء الموديل (الذكاء الاصطناعي)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    return clf

# نده الموديل اللي اتدرب
ai_brain = train_ai_model()

st.title("🏥 Smart AI Early Warning System")
st.write("This system uses a **Random Forest Classifier** trained on real ECG data")

uploaded_file = st.sidebar.file_uploader("Upload Patient CSV File", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    column_name = 'MLII' if 'MLII' in df.columns else df.columns[1]
    signal = df[column_name].values[:2000]
    
    # استخراج مميزات الملف الجديد اللي إنت رفعته
    current_features = [np.mean(signal), np.std(signal), np.max(signal), np.min(signal), np.std(np.diff(signal))]
    
    # الـ AI بياخد قراره دلوقتي (Inference)
    prediction = ai_brain.predict([current_features])[0]
    confidence = ai_brain.predict_proba([current_features]).max() * 100

    # عرض الرسمة
    st.subheader(f"📊 Analyzing Signal: {uploaded_file.name}")
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(signal, color='#1f77b4')
    st.pyplot(fig)

    st.divider()
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🤖 AI Model Decision")
        if prediction == 1:
            st.error(f"STATUS: ABNORMAL (Confidence: {confidence:.1f}%)")
            st.write("The AI detected patterns matching physiological deterioration.")
        else:
            st.success(f"STATUS: NORMAL (Confidence: {confidence:.1f}%)")
            st.write("The AI confirms the signal is within stable reference ranges.")

    with col2:
        st.markdown("### 🔍 Explainable AI (XAI)")
        st.write("Why did the AI make this choice?")
        st.info(f"The model analyzed 5 key features including Signal Variance ({np.std(signal):.2f}) and Peak Amplitude ({np.max(signal):.1f}). It compared them to its training database to bridge the human intuition gap.")

else:
    st.info("👈 Upload a file to see the AI in action!")