import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import warnings

warnings.filterwarnings('ignore')
print("-----------------------------Customer Segmentation and Churn Prediction Using ML------------------------------------")


df=pd.read_csv('chrn.csv')
print(df)

print("*****-Explotary Data Analysis-*****")
#print(df.info())
#print("---Columns---")
#print(df.columns)
#print("---Checking Duplicate Values---")
#print(df.duplicated().sum())
#print("---Checking Null Values---")
#print(df.isnull().sum())
#print("---Statistical Report---")
#print(df.describe())

#Missing Values()
import missingno as mn
mn.bar(df,figsize=(6,5),color='red')
plt.title(" Before Handling Missing Values In The Dataset" )
plt.show()

df.drop(columns=['CustomerID'],axis=1,inplace=True)
#print("---After Dropping Unwanted Columns---")
#print(df)

print("-------------------Unsupervised Learning-------------------------")
print("---Segementation Process---")
customer_seg=df[['Tenure_Months','MonthlyCharges','TotalCharges','CustomerSupportCalls','SatisfactionScore','ContractType','Age']]
print(customer_seg)

#applying data cleaning and preprocess for customer segmentation

print("--- Handling Missing values in All Columns--- ")
#integer values
df['Tenure_Months']=df['Tenure_Months'].fillna(df['Tenure_Months'].median())
df['MonthlyCharges']=df['MonthlyCharges'].fillna(df['MonthlyCharges'].median())
df['TotalCharges']=df['TotalCharges'].fillna(df['TotalCharges'].median())
df['CustomerSupportCalls']=df['CustomerSupportCalls'].fillna(df['CustomerSupportCalls'].median())
df['SatisfactionScore']=df['SatisfactionScore'].fillna(df['SatisfactionScore'].median())
df['Age']=df['Age'].fillna(df['Age'].median())

#categorical values
df['PaymentMethod']=df['PaymentMethod'].fillna(df['PaymentMethod'].mode()[0])
df['InternetService']=df['InternetService'].fillna(df['InternetService'].mode()[0])
df['TechSupport']=df['TechSupport'].fillna(df['TechSupport'].mode()[0])
df['OnlineBackup']=df['OnlineBackup'].fillna(df['OnlineBackup'].mode()[0])

print("---After Handling Missing Values---")

#before applying standard scalar i copying the dataset because it i want a dataset values as in same type not binary type of standard scalar for creating dashboard
df_pbi=df.copy()

#processing using labelencoder and standardscalar

from sklearn.preprocessing import LabelEncoder,StandardScaler
le=LabelEncoder()
ss=StandardScaler()

#changing contracttype string column to int using labelencoder
df['ContractType']=le.fit_transform(df['ContractType'])
print("---After Converting ContractType String to int---")
print(df['ContractType'])


import missingno as mn
mn.bar(df,figsize=(7,5),color='green')
plt.title("After All  values for Customer Segmentation")
plt.show()

#applying standard scalar for all int columns
df['Tenure_Months']=ss.fit_transform(df[['Tenure_Months']])
df['MonthlyCharges']=ss.fit_transform(df[['MonthlyCharges']])
df['TotalCharges']=ss.fit_transform(df[['TotalCharges']])
df['CustomerSupportCalls']=ss.fit_transform(df[['CustomerSupportCalls']])
df['SatisfactionScore']=ss.fit_transform(df[['SatisfactionScore']])
df['Age']=ss.fit_transform(df[['Age']])

print("---After Applying Standard Scaler for int columns---")
#print(df)

#applying clustering
cluster=df[['Tenure_Months',
            'MonthlyCharges',
            'TotalCharges',
            'CustomerSupportCalls',
            'SatisfactionScore',
            'Age']]

#algorithm importing
from sklearn.cluster import KMeans

norm=[]
for i in range(1,11):
    means=KMeans(n_clusters=i,random_state=42)
    means.fit(cluster)
    norm.append(means.inertia_)
plt.plot(range(1,11),norm,marker='s')
plt.xlabel("number of clusters")
plt.title("Elbow method")
plt.show()
    

means=KMeans(n_clusters=3,random_state=42)
df['Customer_segment']=means.fit_predict(cluster)
print(df['Customer_segment'].value_counts())

segmentation_profile=df.groupby('Customer_segment')[cluster.columns].mean()
#print(segmentation_profile)


print("-------------------Supervised Learning-------------------------")
print("---Churn Prediction---")
print("---Handling missing values for churn processs---")


df = pd.get_dummies(
    df,
    columns=['Gender','MaritalStatus','PaymentMethod',
             'InternetService','TechSupport','OnlineBackup'],
    drop_first=True
)
#print(df.head(10))
#print(df.shape)

#input
x=df.drop(columns=['Churn'])
#output
y=df['Churn']

#print(y.value_counts(normalize=True))
print("customer_segemnt in xcolumns:","Customer_segment" in x.columns)
#Model Training

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,shuffle=True,stratify=y)

#import algorithm for supervised learning

from sklearn.linear_model import LogisticRegression


lr=LogisticRegression(max_iter=1000,class_weight='balanced')

lr.fit(x_train,y_train)

"""# ===== SAVE MODEL OBJECTS =====
import pickle

pickle.dump(lr, open('model.pkl', 'wb'))
pickle.dump(ss, open('scaler.pkl', 'wb'))
pickle.dump(x.columns, open('columns.pkl', 'wb'))

print("Model, scaler and columns saved successfully!")"""

print(x_train.shape)
print(y_train.shape)
print(x_test.shape)
print(y_test.shape)


#Model Evalution
print("---Model Evalution---")

print("---Actual_Output---")
print(y_test)

prediction=lr.predict(x_test)
print("---Model_Output---")
print(prediction)

"""plt.figure(figsize=(10,6))
plt.plot(y_test.index,y_test,label="Acutal Output",color="purple")
plt.plot(y_test.index,prediction,label="Model Output",color="black")
plt.title(" Comparing Outputs")
plt.legend()
plt.show()"""

counter=df['Churn'].value_counts()
plt.pie(x=counter,labels=("Not Churn","Churn"),explode=[0,0.5],shadow=True,colors=("Green","Red"),autopct="%0.1f")
plt.title("Churn vs Not Churn")
plt.legend()
plt.tight_layout()
plt.show()

from sklearn.metrics import accuracy_score,precision_score,f1_score,confusion_matrix,recall_score,classification_report

print("---Accuarcy Score---")
print("Accuracy Score is:",accuracy_score(y_test,prediction))

print("---Precision Score---")
print("Precision Score is:",precision_score(y_test,prediction))

print("---F1 Score---")
print("F1 Score is:",f1_score(y_test,prediction))

print("---Confusion Matrix---")
print("Confusion Matrix is:\n",confusion_matrix(y_test,prediction))

print("---Recall Score---")
print("Recall Score is:",recall_score(y_test,prediction))

print("---Classification Report---")
print("Classification_repoe=rt is:\n",classification_report(y_test,prediction))

#exporting dataset for powerbi visuals

#storing all x columns trained datas in new column churn_prediction
df_pbi['Churn_prediction']=lr.predict(x)

#churn probability
df_pbi['Churn_probability']=lr.predict_proba(x)[:,1]

#saving dataset as csv to use it in powerbi

#df_pbi.to_csv("powerbi_customer_insight.csv",index=False)

#print("dataset saved successfully")