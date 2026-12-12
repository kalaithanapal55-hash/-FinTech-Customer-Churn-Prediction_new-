# FINTECH CUSTOMER CHURN PREDICTION USING MACHINE LEARNING

## 1. Abstract

Nowadays, many people use digital banking and financial applications for their daily transactions and savings. However, some customers gradually stop using these applications or become inactive. This situation is known as customer churn.

In this project, I developed a Machine Learning-based system to predict customers who may stop using a FinTech savings application within the next 90 days.

For this purpose, I used customer information such as age, income, account balance, transaction history, failed payments and login activity. I used Python libraries to clean and analyse the data and trained different Machine Learning algorithms to predict customer churn.

I also developed an interactive dashboard using Streamlit to display customer information, prediction results and churn risk analysis.

The main aim of this project is to help FinTech companies identify customers who may leave their services and take suitable steps to improve customer retention.

## 2. Introduction

FinTech stands for Financial Technology. It refers to the use of technology to provide financial services through digital platforms.

Today, many people use mobile banking applications for money transfers, savings, payments and other financial activities. For these companies, maintaining customer relationships is very important.

Sometimes, customers reduce their transactions, stop logging into their accounts or completely stop using the application. This is called customer churn.

Identifying these customers manually can be difficult, especially when a company has thousands of customers.

To solve this problem, I developed a Machine Learning model that studies customer behaviour and predicts whether a customer is likely to churn within 90 days.

## 3. Problem Statement

FinTech companies need to maintain regular customer engagement. However, some customers gradually become inactive and eventually stop using their savings accounts or financial applications.

The main problem is that companies may not identify these customers early enough to take action.

In this project, I use customer data and Machine Learning techniques to identify customers who have a higher possibility of churning within the next 90 days.

This prediction can help companies understand customer behaviour and plan suitable customer retention activities.

## 4. Project Objectives

The main objectives of this project are:

- To understand customer behaviour using historical data.
- To collect and analyse customer information.
- To identify and handle missing and incorrect data.
- To perform Exploratory Data Analysis (EDA).
- To find customer groups with higher churn rates.
- To prepare data for Machine Learning.
- To train and compare different classification algorithms.
- To evaluate model performance using different metrics.
- To predict customer churn and identify risk levels.
- To develop an interactive Streamlit dashboard.

## 5. Technologies and Libraries Used

I used the following technologies and Python libraries to complete this project.

| Technology | Purpose |
|---|---|
| Python | Used to develop the complete project |
| Pandas | Used to load, clean and analyse customer data |
| NumPy | Used for numerical calculations |
| Matplotlib | Used to create charts and graphs |
| Seaborn | Used to visualize customer behaviour |
| Scikit-learn | Used to prepare data and train ML models |
| Joblib | Used to save and load model objects |
| Jupyter Notebook | Used for data analysis and model development |
| Streamlit | Used to create the interactive dashboard |
| VS Code | Used as the development environment |

**Database:** SQL integration is planned as a future enhancement and is not included in the current implemented workflow.

## 6. Dataset Description

For this project, I used a dataset named `fintech_savings_dormancy.csv`.

The dataset contains customer details, account information, transaction activities and customer engagement information.

**Dataset details:**

- Total records: 100,000
- Total columns: 17
- Target column: `churn_90d`

### Dataset Features

| Column Name | Description |
|---|---|
| customer_id | Unique ID assigned to each customer |
| age | Age of the customer |
| region | Customer's geographical region |
| employment_type | Employment category |
| annual_income_inr | Customer's annual income |
| account_tenure_months | Number of months the customer has maintained the account |
| app_plan | Plan selected by the customer |
| risk_segment | Customer risk category |
| monthly_transactions | Number of monthly transactions |
| monthly_spend_inr | Monthly spending amount |
| average_balance_inr | Average account balance |
| failed_payments_6m | Failed payments during the last six months |
| support_tickets_6m | Support tickets raised during the last six months |
| days_since_last_login | Number of days since the last login |
| has_savings_goal | Indicates whether the customer has a savings goal |
| auto_save_enabled | Indicates whether automatic savings is enabled |
| churn_90d | Indicates whether the customer churned within 90 days |

### Target Variable

The target column used in this project is `churn_90d`.

- 0 – Customer did not churn.
- 1 – Customer churned.

### Target Distribution

After analysing the dataset, I found the following distribution:

| Customer Category | Records | Percentage |
|---|---:|---:|
| Not Churn | 95,000 | 95% |
| Churn | 5,000 | 5% |
| Total | 100,000 | 100% |

This shows that the dataset is imbalanced because the number of non-churn customers is much higher than the number of churn customers.

## 7. Project Implementation

I divided the project into different stages to complete the work step by step.

### Step 1: Data Collection

First, I loaded the customer dataset using Pandas.

The dataset contains 100,000 customer records with 17 columns. It includes customer details, account information, transaction behaviour and the churn target.

### Step 2: Data Understanding

After loading the dataset, I started understanding the available data.

I checked:

- Number of rows and columns.
- Column names and data types.
- Numerical and categorical columns.
- Missing values in each column.
- Distribution of the target variable.

This step helped me understand the structure and quality of the dataset before cleaning it.

### Step 3: Data Cleaning

The dataset contained some missing values and invalid records. Before building the Machine Learning model, I cleaned the data.

The following activities were performed:

- Filled missing numerical values using the median.
- Filled missing categorical values using the mode.
- Checked duplicate records.
- Identified invalid age values.
- Checked outliers using the IQR method.
- Verified the dataset after cleaning.

After this process, all missing values in the cleaned dataset were handled.

### Step 4: Exploratory Data Analysis (EDA)

After cleaning the dataset, I performed Exploratory Data Analysis to understand customer behaviour.

I used Pandas, Matplotlib and Seaborn to analyse the relationship between customer information and churn.

The analysis included:

- Age group and customer churn.
- Annual income and customer churn.
- Account tenure and customer churn.
- Monthly transactions and customer churn.
- Monthly spending and customer churn.
- Average balance and customer churn.
- Failed payments and customer churn.
- Support tickets and customer churn.
- Last login activity and customer churn.
- Region and customer churn.
- Employment type and customer churn.
- Application plan and customer churn.
- Risk segment and customer churn.

From this analysis, I identified customer groups that had comparatively higher churn rates.

### Step 5: Feature Engineering

After completing EDA, I prepared the dataset for Machine Learning.

In this stage, I performed the following activities:

- Selected the input features and stored them in X.
- Selected the target column and stored it in y.
- Separated numerical and categorical features.
- Used OneHotEncoder to convert categorical values into numerical format.
- Used StandardScaler to scale numerical features where required.
- Used ColumnTransformer to apply different preprocessing methods.
- Used Pipeline to combine preprocessing and model training steps.

I also checked the class imbalance in the target variable.

### Step 6: Train-Test Split

After preprocessing, I divided the dataset into training and testing data.

I used an 80:20 ratio.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training Data | 80,000 | 80% |
| Testing Data | 20,000 | 20% |
| Total | 100,000 | 100% |

I used `train_test_split()` with stratified sampling to maintain the same churn distribution in both datasets.

The training data was used to train the models, while the testing data was used to evaluate their performance.

### Step 7: Machine Learning Model Training

After preparing the data, I trained different classification algorithms to predict customer churn.

I used the following four algorithms:

**1. Logistic Regression**

Logistic Regression is a classification algorithm used to predict the probability of a customer belonging to a particular class.

In this project, it was used to predict whether a customer would churn or not.

**2. Decision Tree Classifier**

A Decision Tree makes predictions using a sequence of decision rules.

It analyses customer information and divides customers into different groups based on feature values.

**3. Random Forest Classifier**

Random Forest is an ensemble learning algorithm that combines multiple decision trees.

It uses the predictions from different trees to make a final classification.

**4. Extra Trees Classifier**

Extra Trees is also an ensemble learning algorithm. It creates multiple randomized decision trees and combines their predictions.

I compared the performance of these algorithms to identify a suitable model for the project.

### Step 8: Model Evaluation

After training the models, I evaluated their performance using different evaluation metrics.

The metrics used were:

- Accuracy – Measures the overall percentage of correct predictions.
- Precision – Measures how many customers predicted as churn actually churned.
- Recall – Measures how many actual churn customers were correctly identified.
- F1-score – Balances Precision and Recall.
- Confusion Matrix – Shows correct and incorrect classification results.
- ROC-AUC – Measures how well the model separates the two classes.
- PR-AUC – Measures the relationship between Precision and Recall, especially useful for an imbalanced dataset.

I used these metrics to compare the four trained models.

### Step 9: Customer Churn Prediction

After evaluating the models, I selected Extra Trees Classifier as the best candidate among the four tested algorithms based on its F1-score and PR-AUC.

The model was used to generate customer churn predictions.

I also analysed predicted churn probabilities and grouped customers into different risk categories:

- High Risk
- Medium Risk
- Low Risk

These risk categories help identify customers who may need additional attention.

### Step 10: Streamlit Dashboard

Finally, I developed an interactive dashboard using Streamlit.

The dashboard helps users understand customer information and explore the churn prediction results.

The dashboard contains the following sections:

1. **Overview:** Displays the overall customer and churn information.
2. **Customer Intelligence:** Helps explore customer-level information.
3. **Risk Analytics:** Displays customer churn risk analysis.
4. **Retention Strategy:** Presents information that can support customer retention activities.

The dashboard makes it easier to understand the project results without directly working with the Python code.

## 8. Machine Learning Model Results

After training and evaluating the four algorithms, I obtained the following results.

| Algorithm | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 69.04% | 9.94% | 64.40% | 17.22% |
| Decision Tree | 69.85% | 10.13% | 63.90% | 17.49% |
| Random Forest | 69.02% | 9.99% | 64.90% | 17.32% |
| Extra Trees | 71.04% | 10.44% | 63.20% | 17.91% |

### Selected Model: Extra Trees Classifier

After comparing the results, Extra Trees Classifier achieved the highest F1-score among the four tested models.

Its additional evaluation results were:

- Accuracy: 71.04%
- Precision: 10.44%
- Recall: 63.20%
- F1-score: 17.91%
- ROC-AUC: 72.65%
- PR-AUC: 13.71%

Based on these results, I selected Extra Trees as the candidate model for my project.

However, the Precision value is relatively low. This means that some customers predicted as high risk may not actually churn. Therefore, the model still has scope for improvement.

## 9. Business Applications

This project can be useful for banks and FinTech companies in several ways.

- It helps identify customers who may stop using their services.
- It helps companies understand customer behaviour.
- It identifies customer groups that may need additional support.
- It supports targeted customer retention campaigns.
- It helps companies make decisions using customer data.
- It provides useful information for improving customer engagement.

For example, if a customer is identified as having a high churn risk, the company can review that customer's account activity and consider suitable engagement or support activities.

## 10. Project Limitations

While developing this project, I identified some limitations:

- The dataset contains an imbalanced target variable.
- The model may not predict every customer correctly.
- The Precision score is relatively low.
- Model performance depends on the quality of the available data.
- Predicted churn risk does not guarantee that a customer will leave.
- The model requires further testing before being used in a real financial environment.

## 11. Future Enhancements

In the future, this project can be improved in the following ways:

- Improve model performance using hyperparameter tuning.
- Experiment with additional Machine Learning algorithms.
- Apply better techniques to handle class imbalance.
- Improve probability calibration and classification threshold selection.
- Integrate a SQL database to store and manage customer information.
- Add real-time customer data processing.
- Monitor model performance using new customer data.

## 12. Conclusion

Through this project, I learned how Machine Learning can be applied to a real-world customer analytics problem in the FinTech domain.

I started by understanding the customer dataset and performing data cleaning. After that, I analysed customer behaviour using EDA and prepared the data for Machine Learning.

I trained four classification algorithms and compared their performance using different evaluation metrics. Among the tested models, Extra Trees achieved the highest F1-score and PR-AUC.

I also developed a Streamlit dashboard to display customer information, churn predictions and risk analysis.

Overall, this project helped me gain practical experience in Python, data preprocessing, data visualization, Machine Learning model development, model evaluation and dashboard development.

## 13. How to Run the Project

### Step 1: Install Required Libraries

Open the project folder in VS Code and activate the virtual environment.

Install the required libraries using:

```bash
pip install -r requirements.txt
```

### Step 2: Run the Streamlit Application

Execute the following command in the VS Code terminal:

```bash
streamlit run app.py
```

The Streamlit application will open in the browser.

Make sure the required dataset and saved model files are available in the locations expected by the application.

## 14. Project Information

**Project Title:** FinTech Savings Account Dormancy and Customer Churn Prediction Using Machine Learning

**Domain:** FinTech – Banking and Customer Analytics

**Programming Language:** Python

**Machine Learning Type:** Supervised Learning

**Problem Type:** Binary Classification

**Algorithms Used:** Logistic Regression, Decision Tree, Random Forest and Extra Trees

**Framework:** Streamlit

**Development Environment:** Visual Studio Code

**Dataset:** 100,000 customer records and 17 columns

## 15. Live Dashboard

The FinTech Customer Churn Prediction project is deployed using Streamlit Community Cloud.

You can access the interactive dashboard using the link below:

**[Open FinTech Customer Churn Dashboard](https://fintech-customer-churn.streamlit.app/)**

The dashboard allows users to explore customer information, churn predictions, risk analysis and retention insights.