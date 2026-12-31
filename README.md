# SmogSense Lahore 🌫️

### Predicting Tomorrow's Air Quality Index (AQI) Using Machine Learning

## About the Project

SmogSense Lahore is a Machine Learning project developed to predict the next day's Air Quality Index (AQI) using historical air-quality and environmental data from Lahore, Pakistan.

The objective is to estimate future air quality using previously recorded environmental measurements.

## Problem Statement

Air pollution and smog are serious environmental challenges in Lahore. This project explores Machine Learning regression algorithms to estimate the next day's AQI.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- OpenPyXL
- Joblib
- Visual Studio Code

## Dataset Information

Dataset: `lahore_aqi_daily.xlsx`

- Total records: 1,594
- Total columns: 15
- Input features: 13
- Target column: `aqi_tomorrow`
- Training records: 1,275
- Testing records: 319

## Machine Learning Algorithms

1. K-Nearest Neighbors (KNN) Regression
2. Decision Tree Regression
3. Random Forest Regression

## Model Performance

| Model | MAE | MSE | R² Score |
|---|---:|---:|---:|
| KNN | 14.3238 | 366.2429 | 0.7700 |
| Decision Tree | 15.9958 | 517.2183 | 0.6753 |
| Random Forest | 10.7062 | 217.3221 | 0.8635 |

### Best Model: Random Forest Regressor

- Number of trees: 100
- Random state: 42
- R² Score: 0.8635

## Saved Model

The trained Random Forest model is saved using Joblib:

`best_aqi_model.pkl`

## Sample Prediction

- Predicted AQI: 217.0309
- Actual AQI: 231.583
- Absolute Difference: 14.5521

## Project Files

- `main.py` - Main Python file
- `best_aqi_model.pkl` - Saved Machine Learning model
- `lahore_aqi_daily.xlsx` - Historical AQI dataset
- `SmogSense_Lahore_Project_Report.docx` - Project report
- `README.md` - Project documentation

## How to Run

### 1. Clone Repository

```bash
git clone https://github.com/f2024266265-ship-it/smog-sense-and-AQI-of-Lahore-.git
```

## Project Articles

- **Medium Article:** [Read on Medium](https://medium.com/@f2024266265/i-built-smogsense-lahore-a-machine-learning-project-to-predict-tomorrows-aqi-6bb222b6d202)

- **DEV.to Article:** [Read on DEV.to](https://dev.to/maisam_iftikhar/i-built-smogsense-lahore-predicting-tomorrows-aqi-using-machine-learning-4m6i)