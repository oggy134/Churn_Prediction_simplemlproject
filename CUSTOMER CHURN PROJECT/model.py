import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import pickle
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import cross_val_score


df = pd.read_csv(r"D:\CUSTOMER CHURN PROJECT\WA_Fn-UseC_-Telco-Customer-Churn.csv")

#print(db.info())
df = df.drop(["customerID"],axis=1)
#print(df.info())


# Getting unique values for categorical coloums
feature_colums = ["tenure","MonthlyCharges","TotalCharges"]
for col in df.columns:
    if col  not in feature_colums:
        print(col,df[col].unique())
        print("_"*50)


df['TotalCharges'] = df['TotalCharges'].replace({" ":'0.0'})
df["TotalCharges"] = df["TotalCharges"].astype(float)


def plot_hist(df, colum_name):
    plt.figure(figsize=(5,3))
    sns.histplot(df[colum_name], kde=True)
    plt.title(f"Distribution of {colum_name}")
    
    col_mean = df[colum_name].mean()
    col_median = df[colum_name].median()
    #add vertical line in graph for mean and median in graph
    plt.axvline(col_mean, color='red', linestyle='--', label="Mean")
    plt.axvline(col_median, color='yellow', linestyle='--', label="median")
    
    plt.legend()
    plt.show()
#plot_hist(df,"TotalCharges")


def plot_box_plot(df,colum_name):
    plt.figure(figsize=(5,3))
    sns.boxplot(y=df[colum_name])
    plt.title(f"Box plot of {colum_name}")
    plt.ylabel(colum_name)
    plt.show()
#plot_box_plot(df,"TotalCharges")


#corelation matrix- heatmap
def heat_plot(df):
    plt.figure(figsize=(8,4))
    sns.heatmap(df[["tenure","MonthlyCharges","TotalCharges"]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation heatmap")
    plt.show()
#heat_plot(df)


object_cols = df.select_dtypes(include="object").columns.to_list()
object_cols = ["SeniorCitizen"] + object_cols

def count_plot(df,cols):
    for col in object_cols:
        plt.figure(figsize=(5,3))
        sns.countplot(x=df[col])
        plt.title(f"Count Plot of {col}")
        plt.show()
#count_plot(df, object_cols)
#imbalnce in feature is not bigger issue but inbalance in target directly affect model


df["Churn"] = df["Churn"].replace({"Yes":1,"No":0})
df["Churn"] = df["Churn"].astype(int)


object_columns = df.select_dtypes(include="object").columns

encoders = {} #To save the encoders
for col in object_columns:
    label_encoder = LabelEncoder() 
    df[col] = label_encoder.fit_transform(df[col])
    encoders[col] = label_encoder

'''
with open("encoders.pkl",'wb') as f:
    pickle.dump(encoders,f)
    '''

# Train and Test Data Split
X = df.drop(['Churn'],axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)



# Using SMOTE to balanced target columns
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train,y_train)

# Dictionary of models 
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "XGboost": XGBClassifier(random_state=42),
   
}

'''
# Dictionary to store the cross validation result 
cv_score = {}

for model_name, model in models.items():
    print(f"Training {model_name} with default parameters")
    scores = cross_val_score(model, X_train_smote, y_train_smote, cv=5, scoring="accuracy")
    cv_score[model_name] = scores
    print(f"{model_name} Cross-validation accuracy: {np.mean(scores):.2f}")
    print("-"*50)
'''

#using random forest 
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train_smote, y_train_smote)


# Evaluate on test data
y_test_pred = rf.predict(X_test)
def evaluate_model(y_true, y_pred):
    print("Accuracy Score:\n", accuracy_score(y_true, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
    print("Classification Report:\n", classification_report(y_true, y_pred))
    print(y_test.value_counts())

model_data = {"model":rf, "encoders":encoders, "Features_names":X.columns.tolist()}
with open ("Customer_churn_model.pkl","wb") as f:
    pickle.dump(model_data, f)
    
    
    
# Load the trained model and build predective system

with open ("Customer_churn_model.pkl","rb") as f:
    model_data = pickle.load(f)
    
    loaded_model = model_data["model"]
    features_names = model_data["Features_names"]
    
"""
gender	SeniorCitizen	Partner	Dependents	tenure	PhoneService	MultipleLines	InternetService	OnlineSecurity	OnlineBackup	DeviceProtection	TechSupport	StreamingTV	StreamingMovies	Contract	PaperlessBilling	PaymentMethod	MonthlyCharges	TotalCharges
Female	0	Yes	No	1	No	No phone service	DSL	No	Yes	No	No	No	No	Month-to-month	Yes	Electronic check	29.85	29.85
"""
data = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
}


input_data_df = pd.DataFrame([data])

with open ("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)
    

    
for column, encoder in encoders.items():
    if column in input_data_df.columns:
       input_data_df[column] = encoder.transform(input_data_df[column])
    

prediction = loaded_model.predict(input_data_df)
pred_prob = loaded_model.predict_proba(input_data_df)

print(prediction)

# Result
print(f"Prediction: {'Churn' if prediction[0] == 1 else 'No Churn'}")
print(f"prediction probablity: {pred_prob}")
