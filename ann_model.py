# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Input
import streamlit as st

# ==============================
# 2. LOAD DATA
# ==============================
df = pd.read_csv("training.csv")

# Drop unwanted column if exists
if "medicine" in df.columns:
    df = df.drop("medicine", axis=1)

# Features and target
X = df.drop("prognosis", axis=1)
y = df["prognosis"]

# ==============================
# 3. LABEL ENCODING
# ==============================
le = LabelEncoder()
y = le.fit_transform(y)

# Save encoder
pickle.dump(le, open("label_encoder.pkl", "wb"))

# ==============================
# 4. TRAIN TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# ==============================
# 5. BUILD MODEL (ANN)
# ==============================
model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(len(set(y)), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ==============================
# 6. TRAIN MODEL
# ==============================
model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# ==============================
# 7. EVALUATE MODEL
# ==============================
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

# ==============================
# 8. SAVE MODEL
# ==============================
model.save("disease_model.h5")

# ==============================
# 9. STREAMLIT APP
# ==============================

# Load model & encoder
model = load_model("disease_model.h5")
le = pickle.load(open("label_encoder.pkl", "rb"))

# Reload dataset for column names
df = pd.read_csv("training.csv")

if "medicine" in df.columns:
    df = df.drop("medicine", axis=1)

X = df.drop("prognosis", axis=1)

# Doctor mapping
doctor_map = {
    'Fungal infection': 'Dermatologist',
    'Allergy': 'Allergist',
    'GERD': 'Gastroenterologist',
    'Chronic cholestasis': 'Hepatologist',
    'Drug Reaction': 'General Physician',
    'Peptic ulcer disease': 'Gastroenterologist',
    'AIDS': 'Infectious Disease Specialist',
    'Diabetes': 'Endocrinologist',
    'Hypertension': 'Cardiologist',
    'Migraine': 'Neurologist',
    'Bronchial Asthma': 'Pulmonologist',
    'Jaundice': 'Hepatologist',
    'Malaria': 'General Physician',
    'Chicken pox': 'General Physician',
    'Dengue': 'General Physician',
    'Typhoid': 'General Physician',
    'Tuberculosis': 'Pulmonologist'
}

# ==============================
# UI
# ==============================
st.title("🩺 Disease Prediction System")

symptoms = st.multiselect(
    "Select Symptoms (Max 3):",
    X.columns,
    max_selections=3
)

if st.button("Predict"):
    
    if len(symptoms) == 0:
        st.warning("Please select at least one symptom")

    else:
        input_data = np.zeros(len(X.columns))

        for symptom in symptoms:
            if symptom in X.columns:
                index = list(X.columns).index(symptom)
                input_data[index] = 1

        input_data = input_data.reshape(1, -1)

        prediction = model.predict(input_data)[0]

        top3_idx = prediction.argsort()[-3:][::-1]

        st.subheader("Prediction Results")

        for i in top3_idx:
            disease = le.inverse_transform([i])[0]
            confidence = prediction[i] * 100

            st.success(f"🦠 Disease: {disease}")
            st.info(f"📊 Confidence: {confidence:.2f}%")
            