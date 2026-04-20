import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("="*60)
print("🏠 HOME SCREENING MODELS TRAINING (Optimized for Accuracy)")
print("="*60)

# ========== 1. HEART DISEASE HOME MODEL ==========
print("\n❤️ Training Heart Disease Home Screening Model...")

heart_df = pd.read_csv('heart.csv')
print(f"✅ Heart dataset loaded: {len(heart_df)} records")

# Easy parameters jo ghar pe pata kar sakte hain:
# age, sex, chest pain (symptoms), resting bp (can check at home), 
# max heart rate (can measure), exercise angina (symptoms)
heart_features = ['age', 'sex', 'cp', 'trestbps', 'thalach', 'exang']
X_heart = heart_df[heart_features]
y_heart = heart_df['target']

X_train, X_test, y_train, y_test = train_test_split(X_heart, y_heart, test_size=0.2, random_state=42)
heart_home_model = RandomForestClassifier(n_estimators=150, random_state=42, max_depth=8)
heart_home_model.fit(X_train, y_train)

heart_acc = accuracy_score(y_test, heart_home_model.predict(X_test))
print(f"✅ Heart Home Model Accuracy: {heart_acc*100:.1f}%")
print(f"📊 Using: {heart_features}")

pickle.dump(heart_home_model, open('heart_home_model.pkl', 'wb'))
print("💾 Saved: heart_home_model.pkl")

# ========== 2. DIABETES HOME MODEL ==========
print("\n🩸 Training Diabetes Home Screening Model...")

diabetes_df = pd.read_csv('diabetes.csv')
print(f"✅ Diabetes dataset loaded: {len(diabetes_df)} records")

# Easy parameters jo ghar pe pata kar sakte hain:
# glucose (meter se), bmi (calculate), age, pregnancies, family history
diabetes_features = ['Glucose', 'BMI', 'Age', 'Pregnancies', 'DiabetesPedigreeFunction']
X_dia = diabetes_df[diabetes_features]
y_dia = diabetes_df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(X_dia, y_dia, test_size=0.2, random_state=42)
diabetes_home_model = RandomForestClassifier(n_estimators=150, random_state=42, max_depth=8)
diabetes_home_model.fit(X_train, y_train)

dia_acc = accuracy_score(y_test, diabetes_home_model.predict(X_test))
print(f"✅ Diabetes Home Model Accuracy: {dia_acc*100:.1f}%")
print(f"📊 Using: {diabetes_features}")

pickle.dump(diabetes_home_model, open('diabetes_home_model.pkl', 'wb'))
print("💾 Saved: diabetes_home_model.pkl")

print("\n" + "="*60)
print(f"📊 SUMMARY:")
print(f"   ❤️ Heart Home Screening: {heart_acc*100:.1f}% accuracy")
print(f"   🩸 Diabetes Home Screening: {dia_acc*100:.1f}% accuracy")
print("="*60)
print("\n🚀 Now run: python app.py")