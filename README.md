# Customer Intelligence & Churn Prediction

An end-to-end Data Science and Machine Learning project focused on understanding customer behaviour, predicting telecom customer churn, and finding ways to improve customer retention.

## About the Project

Keeping existing customers is important for any business, especially in the telecom industry, where customers can switch service providers if they are not satisfied with their services or pricing.

I chose this project to understand how data science and machine learning can help businesses identify customers who might leave and take steps to improve their experience.

Using the IBM Telco Customer Churn dataset, I explored customer behaviour, looked for patterns related to churn, built machine learning models, and developed an interactive dashboard to present the findings.

The main idea was not just to predict whether a customer might leave, but also to understand the reasons behind those predictions and how businesses could use these insights.

## What I Wanted to Achieve

Through this project, I wanted to:

- Explore the dataset and understand customer behaviour.
- Find patterns that could be related to customer churn.
- Group customers based on their characteristics and spending patterns.
- Build machine learning models to predict customer churn.
- Compare different models and improve their performance.
- Understand important churn-related factors using SHAP.
- Suggest practical ways to improve customer retention.
- Build a dashboard where the results could be explored easily.

## Dataset

**Dataset:** IBM Telco Customer Churn

The dataset contains information about 7,043 telecom customers.

It includes details such as:

- Customer demographics.
- Services and subscriptions.
- Contract types.
- Payment methods.
- Customer tenure.
- Monthly and total charges.
- Whether a customer has churned or stayed.

I used this information to understand how different customer characteristics and service choices relate to churn.

## Tools and Technologies

| Purpose | Tools |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Customer Segmentation | K-Means Clustering |
| Model Explainability | SHAP |
| Dashboard Development | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |

## Project Workflow

I worked through the project in several stages:

1. **Project Setup:** Set up the working environment and organized the dataset and project files.
2. **Data Understanding:** Explored the dataset, checked its structure, and understood the available features.
3. **Exploratory Data Analysis:** Studied customer characteristics and explored patterns between different features and churn.
4. **Data Preprocessing:** Handled missing values, encoded categorical features, and prepared the data for modelling.
5. **Customer Segmentation:** Used K-Means clustering to group customers with similar characteristics.
6. **Model Development:** Trained Logistic Regression, Random Forest, and XGBoost models.
7. **Hyperparameter Tuning:** Used RandomizedSearchCV to find better XGBoost model settings.
8. **Model Evaluation:** Compared the models using different evaluation metrics, including ROC-AUC.
9. **Model Explainability:** Used SHAP to understand which features influenced the model's predictions.
10. **Dashboard Development:** Created an interactive Streamlit dashboard to bring the project's findings together.
11. **Final Documentation:** Organized the results and prepared the project for presentation.

## Machine Learning Results

I experimented with three machine learning algorithms and compared their performance. I also tuned the XGBoost model to see whether its performance could be improved.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% | 0.8413 |
| Random Forest | 76.08% | 53.56% | 74.33% | 62.26% | 0.8369 |
| XGBoost | 76.08% | 53.42% | 77.27% | 63.17% | 0.8413 |
| Tuned XGBoost | 75.37% | 52.38% | 79.41% | 63.12% | 0.8473 |

The tuned XGBoost model achieved the highest ROC-AUC score of **0.8473** among the evaluated models.

I also experimented with different classification thresholds to understand how changing the threshold affects precision and recall. This helped me understand that model performance should be considered in relation to the business problem, rather than looking at accuracy alone.

## Customer Segmentation

I used K-Means clustering to divide customers into four groups based on their tenure, monthly charges, and total charges.

The clustering model achieved a silhouette score of **0.4721**.

One interesting observation was that the customer groups showed different spending patterns and churn rates. For example, the segment with shorter tenure and higher monthly charges had a churn rate of approximately 48.31%.

This helped me understand why looking at customers as a single group may not always provide enough insight.

## Understanding Why Customers Churn

After building the predictive model, I used SHAP to get a better understanding of the features influencing its predictions.

Some of the important factors identified were:

- Month-to-month contracts.
- Shorter customer tenure.
- Lack of online security services.
- Higher monthly charges.
- Fiber optic internet service.
- Lack of technical support.
- Electronic check payment method.

Longer-term contracts were generally associated with lower churn predictions.

This analysis helped connect the machine learning results with customer behaviour. These findings represent associations learned by the model, not proof that any individual factor directly causes churn.

## What Businesses Can Learn From This

Based on the analysis, I identified a few areas where telecom businesses could focus their retention efforts:

- Pay more attention to customers who have recently joined.
- Offer suitable benefits to encourage longer-term contracts.
- Review pricing and make service charges easier to understand.
- Improve awareness of available security and technical support services.
- Provide convenient payment options.
- Use churn predictions to identify customers who may need additional attention.
- Track the results of retention campaigns to understand whether they actually help.

I also explored hypothetical retention scenarios to understand how preventing a portion of historical churn cases could translate into potential business value. These scenarios are estimates, not actual campaign results.

## Interactive Streamlit Dashboard

To make the analysis easier to explore, I developed an interactive dashboard using Streamlit.

The dashboard contains five main sections:

**1. Business Overview**

Provides a quick look at important customer and churn metrics.

**2. Churn Analysis**

Allows users to explore churn patterns across different customer categories.

**3. Model Performance**

Compares the performance of the machine learning models.

**4. Churn Drivers**

Displays important features and SHAP-based insights into the model's predictions.

**5. Churn Prediction**

Allows users to upload customer data, generate churn predictions, view predicted churn probabilities, and download the results as a CSV file.

## Project Structure

```text
Customer_Intelligence_Churn_Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
├── src/
├── models/
│   └── tuned_xgboost_pipeline.pkl
│
├── reports/
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── retention_scenarios.csv
│   └── required_features.json
│
├── dashboard/
│   └── app.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run the Project

If you want to explore the project on your own system, follow these steps.

**1. Clone the repository**

```bash
git clone <your-github-repository-url>
```

**2. Open the project folder**

```bash
cd Customer_Intelligence_Churn_Prediction
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Start the dashboard**

```bash
python -m streamlit run dashboard/app.py
```

The dashboard should open in your default web browser.

## What I Learned

Working on this project helped me understand how different stages of a Data Science project fit together.

Some of the key things I learned were:

- Exploring and understanding a real-world-style dataset.
- Cleaning and preparing data for machine learning.
- Applying clustering techniques for customer segmentation.
- Training, comparing, and tuning classification models.
- Understanding precision, recall, F1-score, and ROC-AUC.
- Using SHAP to interpret machine learning predictions.
- Connecting analytical findings with business recommendations.
- Building an interactive dashboard using Streamlit.

## Future Improvements

There are still opportunities to take this project further. Some improvements I would like to explore include:

- Experimenting with additional machine learning models.
- Improving feature engineering and model performance.
- Connecting the dashboard to updated customer data.
- Developing automated churn-risk monitoring.
- Evaluating retention strategies using actual campaign results.

## Project Status

**Core development and dashboard testing completed.**

This project brought together data analysis, customer segmentation, machine learning, model explainability, and dashboard development in one end-to-end workflow.

---

*This project uses the IBM Telco Customer Churn dataset for educational and analytical purposes. Business retention scenarios are hypothetical estimates and do not represent measured campaign outcomes.*