from flask import Flask, render_template, request
import numpy as np
import joblib
import traceback  # <-- Added for full error trace

app = Flask(__name__)

# Load the model and scaler trained with only 2 features: Age and MMSE
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get Age and MMSE from the form
        age_str = request.form['Age']
        mmse_str = request.form['MMSE']

        # Validate inputs
        try:
            age = float(age_str)
            mmse = float(mmse_str)
        except ValueError:
            return render_template('index.html', prediction_text="Invalid input: Age and MMSE must be numbers.")

        features = [age, mmse]

        # Transform and predict
        final_features = scaler.transform([features])
        prediction = model.predict(final_features)[0]

        output = "Positive" if prediction == 1 else "Negative"
        return render_template('index.html', prediction_text=output)

    except Exception as e:
        print("Error during prediction:")
        traceback.print_exc()  # 🔍 Shows the actual error in terminal
        return render_template('index.html', prediction_text=f"Error during prediction: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
