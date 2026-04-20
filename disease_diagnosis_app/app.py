from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load models
heart_model = pickle.load(open('heart_model.pkl', 'rb'))
heart_home_model = pickle.load(open('heart_home_model.pkl', 'rb'))
diabetes_model = pickle.load(open('diabetes_model.pkl', 'rb'))
diabetes_home_model = pickle.load(open('diabetes_home_model.pkl', 'rb'))

# Helper function for heart clinical tips
def get_heart_tips(features, risk_percent):
    tips = []
    critical_factors = []
    age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal = features
    
    if trestbps > 140:
        critical_factors.append(f"High BP: {trestbps} (Normal <120)")
        tips.append("🩸 Reduce salt intake and check BP regularly")
    if chol > 200:
        critical_factors.append(f"High Cholesterol: {chol} (Normal <200)")
        tips.append("🥗 Eat less fried food and more fiber")
    if thalach < 150 - age/2:
        critical_factors.append(f"Low Max Heart Rate: {thalach}")
        tips.append("🏃 Start with light cardio exercise")
    if exang == 1:
        critical_factors.append("Exercise-induced chest pain")
        tips.append("⚠️ Consult cardiologist before any physical activity")
    if cp >= 2:
        critical_factors.append("Chest pain type indicates risk")
        tips.append("🩺 Immediate medical checkup advised")
    if oldpeak > 1.5:
        critical_factors.append(f"ST depression: {oldpeak}")
        tips.append("📈 ECG abnormality detected - need doctor review")
    
    if not critical_factors:
        critical_factors.append("No major risk factors detected")
        tips.append("✅ Maintain healthy lifestyle and regular checkups")
    
    if risk_percent > 70:
        tips.insert(0, "🚨 HIGH RISK: Please consult a cardiologist immediately!")
    elif risk_percent > 40:
        tips.insert(0, "⚠️ MODERATE RISK: Lifestyle changes recommended")
    else:
        tips.insert(0, "🎉 LOW RISK: Keep up the good work!")
    
    return critical_factors[:3], tips[:3]

# Helper for heart home screening
def get_heart_home_tips(features, risk_percent):
    tips = []
    critical_factors = []
    age, sex, cp, trestbps, thalach, exang = features
    
    if trestbps > 140:
        critical_factors.append(f"High BP: {trestbps}")
        tips.append("🩸 Monitor BP at home, reduce salt")
    if thalach < 150 - age/2:
        critical_factors.append(f"Low heart rate: {thalach}")
        tips.append("🏃 Start walking 30 mins daily")
    if exang == 1:
        critical_factors.append("Chest pain during exercise")
        tips.append("🩺 Consult doctor before exercising")
    if cp >= 2:
        critical_factors.append("Atypical chest pain")
        tips.append("📞 Schedule a checkup")
    
    if not critical_factors:
        critical_factors.append("No immediate concerns")
        tips.append("✅ Keep healthy habits")
    
    if risk_percent > 70:
        tips.insert(0, "🚨 HIGH RISK: Doctor visit advised")
    elif risk_percent > 40:
        tips.insert(0, "⚠️ MODERATE RISK: Improve lifestyle")
    else:
        tips.insert(0, "🎉 LOW RISK: Maintain healthy lifestyle")
    
    return critical_factors[:3], tips[:3]

# Helper for diabetes clinical
def get_diabetes_tips(features, risk_percent):
    tips = []
    critical_factors = []
    pregnancies, glucose, bp, skin, insulin, bmi, dpf, age = features
    
    if glucose > 140:
        critical_factors.append(f"High Glucose: {glucose} mg/dl")
        tips.append("🍚 Reduce sugar & refined carbs")
    if bmi > 30:
        critical_factors.append(f"Obese BMI: {bmi}")
        tips.append("🏋️ Start weight management program")
    if bp > 130:
        critical_factors.append(f"High BP: {bp}")
        tips.append("🩸 Reduce salt, check BP regularly")
    if dpf > 0.8:
        critical_factors.append(f"Strong family history: {dpf}")
        tips.append("👨‍👩‍👧 Genetic risk - regular screening needed")
    if insulin > 200:
        critical_factors.append(f"High insulin: {insulin}")
        tips.append("💉 Consult endocrinologist")
    if pregnancies > 5:
        critical_factors.append(f"Multiple pregnancies: {pregnancies}")
        tips.append("🤰 Gestational diabetes history? Check glucose")
    
    if not critical_factors:
        critical_factors.append("No major risk indicators")
        tips.append("✅ Balanced diet and exercise")
    
    if risk_percent > 70:
        tips.insert(0, "🚨 HIGH RISK: Visit doctor for HbA1c test")
    elif risk_percent > 40:
        tips.insert(0, "⚠️ MODERATE RISK: Lifestyle changes needed")
    else:
        tips.insert(0, "🎉 LOW RISK: Keep healthy habits")
    
    return critical_factors[:3], tips[:3]

# Helper for diabetes home
def get_diabetes_home_tips(features, risk_percent):
    tips = []
    critical_factors = []
    glucose, bmi, age, pregnancies, family = features
    
    if glucose > 140:
        critical_factors.append(f"High Glucose: {glucose}")
        tips.append("🍬 Limit sweets, test glucose regularly")
    if bmi > 30:
        critical_factors.append(f"High BMI: {bmi}")
        tips.append("🥗 Weight loss through diet & exercise")
    if family > 0.5:
        critical_factors.append("Strong family history")
        tips.append("👨‍👩‍👧 Annual diabetes screening recommended")
    if pregnancies > 4:
        critical_factors.append(f"Multiple pregnancies: {pregnancies}")
        tips.append("🤰 Check for gestational diabetes history")
    if age > 50:
        critical_factors.append(f"Age: {age}")
        tips.append("📅 Regular checkup after 45")
    
    if not critical_factors:
        critical_factors.append("No significant risk factors")
        tips.append("✅ Maintain healthy weight and active lifestyle")
    
    if risk_percent > 70:
        tips.insert(0, "🚨 HIGH RISK: Consult doctor immediately")
    elif risk_percent > 40:
        tips.insert(0, "⚠️ MODERATE RISK: Adopt healthy habits")
    else:
        tips.insert(0, "🎉 LOW RISK: Keep it up!")
    
    return critical_factors[:3], tips[:3]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/heart-options')
def heart_options():
    return render_template('heart_options.html')

@app.route('/diabetes-options')
def diabetes_options():
    return render_template('diabetes_options.html')

# Heart Clinical
@app.route('/heart', methods=['GET', 'POST'])
def heart():
    result_text = None
    risk_percent = 0
    critical_factors = []
    tips = []
    if request.method == 'POST':
        try:
            features = [float(request.form[f]) for f in ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']]
            prediction = heart_model.predict([features])[0]
            prob = heart_model.predict_proba([features])[0]
            risk_percent = prob[1] * 100 if prediction == 1 else (1 - prob[0]) * 100
            result_text = f"⚠️ HIGH RISK - Heart Disease Detected" if prediction == 1 else f"✅ LOW RISK - Healthy Heart"
            critical_factors, tips = get_heart_tips(features, risk_percent)
        except:
            result_text = "❌ Error: Please enter valid numeric values"
    return render_template('heart.html', result=result_text, risk_percent=risk_percent, critical_factors=critical_factors, tips=tips)

# Heart Home
@app.route('/heart-home', methods=['GET', 'POST'])
def heart_home():
    result_text = None
    risk_percent = 0
    critical_factors = []
    tips = []
    if request.method == 'POST':
        try:
            features = [float(request.form['age']), float(request.form['sex']), float(request.form['cp']), float(request.form['trestbps']), float(request.form['thalach']), float(request.form['exang'])]
            prediction = heart_home_model.predict([features])[0]
            prob = heart_home_model.predict_proba([features])[0]
            risk_percent = prob[1] * 100 if prediction == 1 else (1 - prob[0]) * 100
            result_text = f"⚠️ HIGH RISK - Please consult a cardiologist" if prediction == 1 else f"✅ LOW RISK - Maintain healthy lifestyle"
            critical_factors, tips = get_heart_home_tips(features, risk_percent)
        except:
            result_text = "❌ Error: Please enter valid values"
    return render_template('heart_home.html', result=result_text, risk_percent=risk_percent, critical_factors=critical_factors, tips=tips)

# Diabetes Clinical
@app.route('/diabetes', methods=['GET', 'POST'])
def diabetes():
    result_text = None
    risk_percent = 0
    critical_factors = []
    tips = []
    if request.method == 'POST':
        try:
            features = [float(request.form[f]) for f in ['pregnancies', 'glucose', 'bp', 'skinthickness', 'insulin', 'bmi', 'dpf', 'age']]
            prediction = diabetes_model.predict([features])[0]
            prob = diabetes_model.predict_proba([features])[0]
            risk_percent = prob[1] * 100 if prediction == 1 else (1 - prob[0]) * 100
            result_text = f"⚠️ DIABETIC - Please consult a doctor" if prediction == 1 else f"✅ NON-DIABETIC - Keep it up!"
            critical_factors, tips = get_diabetes_tips(features, risk_percent)
        except:
            result_text = "❌ Error: Please enter valid numeric values"
    return render_template('diabetes.html', result=result_text, risk_percent=risk_percent, critical_factors=critical_factors, tips=tips)

# Diabetes Home
@app.route('/diabetes-home', methods=['GET', 'POST'])
def diabetes_home():
    result_text = None
    risk_percent = 0
    critical_factors = []
    tips = []
    if request.method == 'POST':
        try:
            features = [float(request.form['glucose']), float(request.form['bmi']), float(request.form['age']), float(request.form['pregnancies']), float(request.form['family_history'])]
            prediction = diabetes_home_model.predict([features])[0]
            prob = diabetes_home_model.predict_proba([features])[0]
            risk_percent = prob[1] * 100 if prediction == 1 else (1 - prob[0]) * 100
            result_text = f"⚠️ HIGH RISK - Please consult a doctor" if prediction == 1 else f"✅ LOW RISK - Maintain healthy lifestyle"
            critical_factors, tips = get_diabetes_home_tips(features, risk_percent)
        except:
            result_text = "❌ Error: Please enter valid values"
    return render_template('diabetes_home.html', result=result_text, risk_percent=risk_percent, critical_factors=critical_factors, tips=tips)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)