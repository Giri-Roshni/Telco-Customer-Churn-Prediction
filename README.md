## Telco Customer Churn Prediction
This project predicts whether a telecom customer is likely to stay or leave (churn) based on their demographic, account, and service usage details. Using XGBoost and proper data preprocessing, the model provides both a classification (Leave/Stay) and a probability of churn. The project includes a Streamlit web application for interactive predictions.

## Project Overview
The project demonstrates the full workflow of a data science solution:

Data preprocessing – handling missing values, encoding categorical variables, and scaling numeric features.

Model training and evaluation – training XGBoost, assessing accuracy, ROC-AUC, and other metrics.

Hyperparameter tuning – optimizing model performance using cross-validation.

Deployment – saving the trained model and building a user-friendly web app.

### Prerequisites

You need the following installed on your system:

Python 3.8 or higher

pip (Python package installer)

Required Python libraries (can also be installed via requirements.txt):

pandas

numpy

scikit-learn

xgboost

streamlit

seaborn

matplotlib

joblib

### Features Used
tenure

MonthlyCharges

TotalCharges

gender

SeniorCitizen

Partner

Dependents

PhoneService

MultipleLines

InternetService

OnlineSecurity

OnlineBackup

DeviceProtection

TechSupport

StreamingTV

StreamingMovies

Contract

PaperlessBilling

PaymentMethod

Churn


## Running the App
1. Clone the repository or download the file.
2. Ensure the following files are present in your project folder:
   - app.py
   - xgboost_model.pkl
   - scaler.pkl
3. Open command prompt or terminal and navigate to the project folder.
4. Run the streamlit app: streamlit run app.py
5. A browser window will open where you can input customer details to get churn predictions.

## Screenshots
![alt text](<screenshots/Screenshot 2025-08-21 223810.png>)
![alt text](<screenshots/Screenshot 2025-08-21 223748.png>)

## Author
Roshani

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details.
