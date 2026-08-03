from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load('stroke_prediction.pkl')

@app.route('/', methods=['GET', 'POST'])
def predict():

    prediction = None

    if request.method == 'POST':

        age = float(request.form['age'])
        hypertension = int(request.form['hypertension'])
        heart_disease = int(request.form['heart_disease'])
        bmi = float(request.form['bmi'])

        features = np.array([[age,
                              hypertension,
                              heart_disease,
                              bmi]])

        result = model.predict(features)

        if result[0] == 1:
            prediction = "⚠️ High Risk of Stroke"
        else:
            prediction = "✅ Low Risk of Stroke"

    return render_template('forms.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)