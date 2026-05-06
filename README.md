# youtube-conent-modeeler

Project Overview

This project aims to predict YouTube video ad revenue using machine learning techniques based on video performance metrics such as views, likes, comments, watch time, and audience details.

An interactive Streamlit web application is built to allow users to input video data and get real-time revenue predictions.

 Objectives
Analyze YouTube video performance data
Build and compare multiple machine learning models
Predict ad revenue using regression techniques
Deploy the model using an interactive web app
Dataset Description

The dataset contains video-level information such as:

views – Number of video views
likes – Total likes
comments – Total comments
watch_time_minutes – Total watch time
video_length_minutes – Duration of video
subscribers – Channel subscribers
category – Video category
device – Device used
country – Viewer country
ad_revenue_usd – Target variable (revenue)
 Project Workflow
1️ Data Preprocessing
Handled missing values (median/mode)
Removed duplicates
Treated outliers using IQR method
2️ Feature Engineering
Created engagement_rate
Extracted date features (day, month, year)
Applied one-hot encoding
3️ Model Building

Trained and compared 5 regression models:

Linear Regression
Decision Tree Regressor
Random Forest Regressor
K-Nearest Neighbors Regressor
Gradient Boosting Regressor
4️ Model Evaluation

Used performance metrics:

R² Score
RMSE (Root Mean Squared Error)
MAE (Mean Absolute Error)
5️ Model Selection
Best model selected based on highest R² and lowest errors
6️ Deployment
Built a Streamlit app for real-time prediction
Used model.pkl and columns.pkl for deployment
🚀 Streamlit App Features
User-friendly sidebar input
Real-time revenue prediction
Engagement insights
Interactive charts:
Likes vs Comments
Views vs Revenue trend
Feature importance
 Key Insights
Views are the strongest predictor of revenue
Engagement rate significantly impacts performance
Watch time improves monetization
Audience location (US/UK) yields higher revenue
Tree-based models outperform linear models
 Technologies Used
Python
Pandas, NumPy
Matplotlib
Scikit-learn
Streamlit
Joblib
📁 Project Structure
project/
│
├── notebook.ipynb        # Data analysis & model training
├── app.py                # Streamlit application
├── model.pkl             # Trained model
├── columns.pkl           # Feature columns
├── dataset.csv           # Dataset
└── README.md             # Project documentation
▶️ How to Run the Project
