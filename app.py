from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("house_price_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    area_sqft = float(request.form['area_sqft'])
    bedrooms = int(request.form['bedrooms'])
    bathrooms = float(request.form['bathrooms'])
    year_built = int(request.form['year_built'])
    location = request.form['location']
    distance_to_city_center = float(request.form['distance'])
    has_garage = int(request.form['garage'])
    has_pool = int(request.form['pool'])
    condition = int(request.form['condition'])
    crime_rate = float(request.form['crime_rate'])
    school_rating = int(request.form['school_rating'])

    new_house = pd.DataFrame({
        'area_sqft':[area_sqft],
        'bedrooms':[bedrooms],
        'bathrooms':[bathrooms],
        'year_built':[year_built],
        'location':[location],
        'distance_to_city_center':[distance_to_city_center],
        'has_garage':[has_garage],
        'has_pool':[has_pool],
        'condition':[condition],
        'crime_rate':[crime_rate],
        'school_rating':[school_rating]
    })

    processed = preprocessor.transform(new_house)
    prediction = model.predict(processed)

    return render_template(
        'index.html',
        prediction_text=f"Estimated House Price: ${prediction[0]:,.2f}"
    )

if __name__ == '__main__':
    app.run(debug=True)