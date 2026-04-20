import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("="*50)
print("AI DISEASE DIAGNOSIS SYSTEM - MODEL TRAINING")
print("="*50)

# ---------- Heart Disease Model ----------
print("\n📊 Training Heart Disease Model...")
try:
    heart_df = pd.read_csv('heart.csv')
    print(f"✅ Heart dataset loaded: {len(heart_df)} records")
    
    X_heart = heart_df.drop('target', axis=1)
    y_heart = heart_df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X_heart, y_heart, test_size=0.2, random_state=42)
    
    heart_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    heart_model.fit(X_train, y_train)
    
    y_pred = heart_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"✅ Heart Model Accuracy: {accuracy*100:.2f}%")
    print(f"📈 Classification Report:\n{classification_report(y_test, y_pred)}")
    
    pickle.dump(heart_model, open('heart_model.pkl', 'wb'))
    print("💾 Heart model saved as 'heart_model.pkl'")
    
except Exception as e:
    print(f"❌ Error in Heart model: {e}")
    print("Make sure 'heart.csv' file exists in the same folder")

# ---------- Diabetes Model ----------
print("\n📊 Training Diabetes Model...")
try:
    diabetes_df = pd.read_csv('diabetes.csv')
    print(f"✅ Diabetes dataset loaded: {len(diabetes_df)} records")
    
    X_dia = diabetes_df.drop('Outcome', axis=1)
    y_dia = diabetes_df['Outcome']
    
    X_train, X_test, y_train, y_test = train_test_split(X_dia, y_dia, test_size=0.2, random_state=42)
    
    diabetes_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    diabetes_model.fit(X_train, y_train)
    
    y_pred = diabetes_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"✅ Diabetes Model Accuracy: {accuracy*100:.2f}%")
    print(f"📈 Classification Report:\n{classification_report(y_test, y_pred)}")
    
    pickle.dump(diabetes_model, open('diabetes_model.pkl', 'wb'))
    print("💾 Diabetes model saved as 'diabetes_model.pkl'")
    
except Exception as e:
    print(f"❌ Error in Diabetes model: {e}")
    print("Make sure 'diabetes.csv' file exists in the same folder")

print("\n" + "="*50)
print("✅ MODEL TRAINING COMPLETED!")
print("="*50)
print("\n🚀 Now run: python app.py")