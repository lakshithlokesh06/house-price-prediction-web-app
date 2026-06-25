# 🏠 House Price Prediction Web App

A Machine Learning-powered web application that predicts house prices based on property features such as area, number of bedrooms, bathrooms, parking availability, furnishing status, and other amenities. The application uses a trained regression model and provides real-time price predictions through a modern Flask-based web interface.

---

## 📌 Project Overview

The House Price Prediction Web App is designed to help estimate residential property prices using machine learning techniques. Users can enter property details through an intuitive web form, and the system predicts the expected house price instantly.

The project demonstrates the complete machine learning workflow, including data preprocessing, model training, evaluation, model persistence, and deployment through a Flask web application.

---

## 🚀 Features

- Predict house prices based on property attributes
- User-friendly and responsive web interface
- Real-time prediction generation
- Data preprocessing and feature encoding
- Machine Learning model comparison
- Automatic best-model selection
- Input validation and error handling
- Modern UI with professional styling

---

## 🛠️ Tech Stack

### Programming Language
- Python

### Machine Learning
- Scikit-learn
- Linear Regression
- Random Forest Regressor

### Data Processing
- Pandas
- NumPy

### Web Development
- Flask
- HTML5
- CSS3

### Model Storage
- Joblib

### Version Control
- Git
- GitHub

---

## 📂 Project Structure

```text
house-price-prediction-web-app/
│
├── app.py
├── model_training.py
├── requirements.txt
├── README.md
│
├── dataset/
│   └── Housing 2.csv
│
├── model/
│   ├── house_price_model.pkl
│   ├── preprocessor.pkl
│   └── training_metadata.json
│
├── static/
│   └── style.css
│
├── templates/
│   ├── index.html
│   └── result.html
│
└── screenshots/
```

---

## 📊 Dataset Information

The dataset contains housing-related attributes used for predicting property prices.

### Features Used

- Area
- Bedrooms
- Bathrooms
- Stories
- Main Road Access
- Guest Room
- Basement
- Hot Water Heating
- Air Conditioning
- Parking
- Preferred Area
- Furnishing Status

### Target Variable

- Price

---

## 🤖 Machine Learning Workflow

### Data Preprocessing

- Missing value handling
- Categorical feature encoding
- Feature transformation
- Dataset validation

### Model Training

The following regression algorithms were trained and evaluated:

1. Linear Regression
2. Random Forest Regressor

### Evaluation Metrics

- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

### Best Model Selected

**Linear Regression**

---

## 📈 Model Performance

| Model | R² Score | MAE | RMSE |
|---------|---------|---------|---------|
| Linear Regression | 0.6529 | 970,043.40 | 1,324,506.96 |
| Random Forest Regressor | 0.6178 | 1,012,520.00 | 1,389,995.74 |

Selected Model: **Linear Regression**

---

## 💻 Installation

### Clone Repository

```bash
git clone https://github.com/your-username/house-price-prediction-web-app.git
```

### Navigate to Project Folder

```bash
cd house-price-prediction-web-app
```

### Create Virtual Environment

```bash
python3 -m venv .venv
```

### Activate Virtual Environment

#### macOS/Linux

```bash
source .venv/bin/activate
```

#### Windows

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Application

Start the Flask server:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## 🎯 Future Enhancements

- Multiple ML algorithm comparison dashboard
- Data visualization charts
- Prediction history tracking
- User authentication system
- Cloud deployment
- Interactive analytics dashboard
- Location-based price estimation

---

## 📚 Learning Outcomes

- Data preprocessing and feature engineering
- Regression model development
- Model evaluation techniques
- Flask web development
- Machine learning deployment
- Front-end and back-end integration
- Git and GitHub workflow

---

## ⭐ Acknowledgements

- Scikit-learn
- Flask
- Pandas
- NumPy
- Open Source Community
