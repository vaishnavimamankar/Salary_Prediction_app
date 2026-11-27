
# step 1 : - import all necessary libraries
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df=pd.read_csv("Salary_data.csv.csv")
# understand the dataset
print(df.info())
print(df.head())
print(df.tail())
print(df.describe())
print(df.columns)

#  handle the missing values

for i in df.columns:
  if df[i].dtypes=="number":
    Q1 = df[i].quantile(0.25)
    Q3 = df[i].quantile(0.75)
    
    IQR = Q3 - Q1
    
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    count = ((df[i] < lower) | (df[i] > upper)).sum()
 
    if count>0:
        df[i]=df[i].fillna(df[i].median())
    elif count==0:
        df[i]=df[i].fillna(df[i].mean())
    else:
        df[i]=df[i].fillna(df[i].mode()[0])


# step 5 :- Handle the outliers By using capping method to handle outliers
Q1=df["Experience"].quantile(0.25)
Q3=df["Experience"].quantile(0.75)
IQR=Q3-Q1
LL = Q1 - 1.5 * IQR
UL = Q3 + 1.5 * IQR
df["Experience"]=df["Experience"].apply(lambda x:LL if x<LL else UL if x>UL else x)

# step 9 :- splitting of the dataset
from sklearn.model_selection import train_test_split
X=df[["Experience"]]
Y=df[["Salary"]]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

# step :-10 train the model on training data
from sklearn.linear_model import LinearRegression
reg=LinearRegression()
model=reg.fit(X_train,Y_train)
model
import joblib

joblib.dump(model,"Salary_Training_Model.pkl")
print("Model Saved successfully")