from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model and encoder
model = joblib.load("linear_regression_model.pkl")
encoder = joblib.load("encoder.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect input values
        area = float(request.form['area'])
        bedrooms = int(request.form['bedrooms'])
        bathrooms = int(request.form['bathrooms'])
        location = request.form['location']
        house_type = request.form['house_type']

        # Prepare input for encoder
        cat_data = pd.DataFrame([[location, house_type]], columns=['Location', 'House_Type'])
        encoded_data = encoder.transform(cat_data)
        
        # Combine numeric and encoded categorical data
        numeric_data = np.array([[area, bedrooms, bathrooms]])
        final_input = np.concatenate((numeric_data, encoded_data), axis=1)

        # Predict
        prediction = model.predict(final_input)[0]

        # ✅ Format prediction to readable form
        if prediction >= 10000000:
            formatted_price = f"{prediction/10000000:.2f} Crore"
        elif prediction >= 100000:
            formatted_price = f"{prediction/100000:.2f} Lakh"
        else:
            formatted_price = f"{prediction:,.0f}"  # comma separated

        return render_template('index.html', prediction_text=f"Predicted House Price: ₹{formatted_price}")
    
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
