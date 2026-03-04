# Property Appreciation Predictor

A machine learning-powered web application that predicts property appreciation percentages over the next 5 years based on various environmental, infrastructural, and market factors. It also calculates the estimated future value of a property.

## Features
- **Predictive Modeling**: Utilizes a trained Multiple Linear Regression model (`scikit-learn`) to forecast property appreciation.
- **Feature Engineering**: Calculates accessibility scores, environmental quality, development potential, and rental strength dynamically from user inputs.
- **Interactive UI**: A modern, responsive user interface built with HTML/CSS and Jinja2 templates, featuring data visualizations and visual summaries.
- **Dynamic Charts**: Interactive Bar and Doughnut charts using `Chart.js` to illustrate current vs. expected future values.
- **Report Generation**: Prints a concise and well-laid-out prediction report.

## Tech Stack
- **Backend Framework**: Python (Flask)
- **Data Processing & ML**: Pandas, NumPy, Scikit-Learn
- **Frontend**: HTML5, Vanilla CSS, FontAwesome, Chart.js

## Project Structure
```
project-2.0/
├── app.py                   # Main Flask application and ML logic
├── dataset/                 
│   └── 72(A)_dataset.csv    # Source data used to train the model
├── static/                  # Static assets (images, css, js)
├── templates/
│   ├── index.html           # Home page with the input form
│   └── results.html         # Results page with predictions and charts
└── README.md                # Project documentation
```

## How It Works
1. **Data Preprocessing**: At app startup, the CSV dataset is loaded. Null values are handled (mean imputation for numericals, mode for categoricals), categorical constraints are encoded, and engineered features are added.
2. **Model Training**: A `StandardScaler` scales the features, and a `LinearRegression` model is trained on the dataset dynamically.
3. **Prediction**: User inputs are taken via a form, scaled, and passed to the model to output the expected `appreciation_percentage`.
4. **Valuation**: Using the user's current property value, the application computes the precise growth amount and the total future value.

## Running Locally

1. **Prerequisites**: Ensure you have Python 3 installed.
2. **Install Dependencies**:
   ```bash
   pip install flask pandas numpy scikit-learn
   ```
3. **Run the App**:
   ```bash
   python app.py
   ```
4. **Access**: Open your web browser and go to `http://127.0.0.1:5000/`.
