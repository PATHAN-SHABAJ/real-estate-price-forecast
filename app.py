from flask import Flask, render_template, request
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

app = Flask(__name__)

# -----------------------------
# Load and prepare data
# -----------------------------
df = pd.read_csv("dataset/72(A)_dataset.csv")

# Drop unwanted columns
df.drop(columns=["transaction_date", "latitude", "longitude"], inplace=True)

# Handle null values
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].mean())

df['traffic_level'] = df['traffic_level'].fillna(df['traffic_level'].mode()[0])

# Encode categorical column
le = LabelEncoder()
df['traffic_level'] = le.fit_transform(df['traffic_level'])

# Feature engineering
df['accessibility_score'] = (1 / (df['distance_to_mrt'] + 1)) + df['convenience_stores']
df['environment_quality'] = 1 - df['pollution_index']
df['development_potential'] = df['infrastructure_index'] * df['future_development_score']
df['rental_strength'] = df['rental_demand_index'] * df['market_growth_rate']

# Define X and y
X = df.drop('appreciation_percentage', axis=1)
y = df['appreciation_percentage']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model (fresh every run)
model = LinearRegression()
model.fit(X_scaled, y)

# -----------------------------
# Routes
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    current_value = None

    if request.method == "POST":
        if "current_value" in request.form:
            # Calculate new value
            prediction = float(request.form["prediction"])
            current_value = float(request.form["current_value"])
            increase = (prediction / 100) * current_value
            new_value = current_value + increase

            return render_template("results.html", prediction=prediction, current_value=current_value, increase=increase, new_value=new_value)
        else:
            # Make prediction
            user_input = [
                float(request.form["house_age"]),
                float(request.form["distance_to_mrt"]),
                float(request.form["convenience_stores"]),
                float(request.form["pollution_index"]),
                int(request.form["traffic_level"]),
                float(request.form["infrastructure_index"]),
                float(request.form["rental_demand_index"]),
                float(request.form["market_growth_rate"]),
                float(request.form["future_development_score"]),
                float(request.form["price_per_unit_area"]),
            ]

            # Feature engineering on user input
            accessibility_score = (1 / (user_input[1] + 1)) + user_input[2]
            environment_quality = 1 - user_input[3]
            development_potential = user_input[5] * user_input[8]
            rental_strength = user_input[6] * user_input[7]

            final_input = user_input + [
                accessibility_score,
                environment_quality,
                development_potential,
                rental_strength
            ]

            final_input = np.array(final_input).reshape(1, -1)
            final_input_scaled = scaler.transform(final_input)

            prediction = model.predict(final_input_scaled)[0]

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
