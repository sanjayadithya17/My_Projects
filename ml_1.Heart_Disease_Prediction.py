import pandas as pd
import warnings
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

print("----------------------------------Heart_Disease_Prediction-------------------------------------------------")
df=pd.read_csv("hrt_dse.csv")
print("---Reading Dataset---")
print(df)
#visulaizing all columns in the dataset
plt.figure(figsize=(10,5))
plt.bar(df.columns,height=10)
plt.title("All columns in the data set")
plt.show()

from sklearn.preprocessing import LabelEncoder 
le=LabelEncoder()

drop_colums=['Smoking','Alcohol_Intake','Physical_Activity','BMI','Hypertension','Family_History','Previous_Heart_Attack','Hyperlipidemia','Systolic_BP','Diastolic_BP']
df=df.drop(columns=drop_colums)
print("---After Dropping Unwanted Columns---")
print(df)

print("---Checking Null Values--")
print(df.isnull().sum())

print("---Checking Duplicate Values---")
print(df.duplicated())

#visualzing after dropping unwanted columns
plt.figure(figsize=(10,5))
plt.barh(df.columns,width=2,color="green")
plt.title("after dropping unwanted columns")
plt.show()

#data preprossing
#using label encoder
df['Gender']=le.fit_transform(df['Gender'])
df['Diet']=le.fit_transform(df['Diet'])
df['Stress_Level']=le.fit_transform(df['Stress_Level'])
print(df['Gender'])
print(df['Diet'])
print(df['Stress_Level'])


x=df.drop(columns=['Heart_Disease'])#input
y=(df['Heart_Disease'])#output
print("---Input---")
print(x)
print("---Output---")
print("YYY",y)

#visualizing the result of heart disease in the dataset
plt.figure(figsize=(10,5))
#df['Heart_Disease'].value_counts().plot(kind="pie")
poler=df['Heart_Disease'].value_counts()
plt.pie(poler,labels=['no','yes'],colors=('green','red'),shadow=True,counterclock=True,autopct="%0.1f",)
plt.title("Heart Disease Distribution")
plt.legend()
plt.show()

#train_test_and spiliting data set for model traing
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=12,shuffle=True)
print("xtrain",x_train.shape)
print("y_train",y_train.shape)
print("x_test",x_test.shape)
print("Y_test",y_test.shape)

#model Training
from sklearn.naive_bayes import GaussianNB
gn=GaussianNB()
gn.fit(x_train,y_train)

#model evaluation
y_prediction=gn.predict(x_test)
print("---actual output---")
print(y_test)#actual output
print("---Model predicted output---")
print(y_prediction)#model predicted output

#model accuracy,confusionmetrix,classifiaction_report,f1 score,recall
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,f1_score,recall_score
print("The accuracy is :",accuracy_score(y_test,y_prediction))
print("F1Score:",f1_score(y_test,y_prediction))
print("Recall_Score:",recall_score(y_test,y_prediction))
print("Classification Report:",classification_report(y_test,y_prediction))
print("the confusion metric:\n",confusion_matrix(y_test,y_prediction))

#model prediction
"""input=pd.DataFrame([[38,1,85,174,2,1,1,87,152,190]],columns=x.columns)
testpred=gn.predict(input)
if testpred==1:
    print("Patient have heart disease please contact the doctor as soon as possible")
else:
    print("You are completely alright!")"""
    
#taking user inputs for heart disease prediction
columns=['Age','Gender(0-F,1-M)','Weight','Height','Diet_value','Stress_level','Diabetes(0-no,1-yes)','Heart_rate','Blood_sugar_fatsing','Cholesterol']

taker=input("If you want check your heart problem?:")
if taker.lower()=="yes":
        addon=[]
        for i in columns:
                taking_input=int(input(f"Enter your {i}:"))
                addon.append(taking_input)
        user_prediction=gn.predict([addon])
        if user_prediction==0:
                print("you are completely alright")
        else:
                print("you have heart disease please contact doctor")
else:
        print("Done")

    









