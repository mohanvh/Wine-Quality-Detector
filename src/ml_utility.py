import os
from copyreg import pickle
import pickle
from statistics import LinearRegression

import pandas as pd
from pandas import read_excel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score


#get the working directory of the main.py file
working_dir=os.path.dirname(os.path.abspath(__file__))

#get the parent directory of working_dir
parent_dir=os.path.dirname(working_dir)


def read_data(filename):
    file_path=f"{parent_dir}/data/{filename}"
    if file_path.endswith('.csv'):
        df=pd.read_csv(file_path)
        return df
    elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        df=read_excel(file_path)
        return df
def preprocess_data(df):
    x = df.iloc[:, :-1]
    y = df['quality'].apply(lambda y_value: 1 if y_value >= 7 else 0)  # label binarization : instead of having so many quality values we can change them to 0 & 1
    # if the value is 7 or greater then we change it to 1 else to 0 (1: high quality, 0: low quality)
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=6)
    return x_train,x_test,y_train,y_test
def train_model(x_train,x_test,model,model_name):
    model.fit(x_train,x_test)
    with open(f"{parent_dir}/trained_model/{model_name}.pkl",'wb')as file:
        pickle.dump(model,file)
    return model
def evaluate_model(model,x_test,y_test):
    y_pred=model.predict(x_test)
    accuracy=accuracy_score(y_test,y_pred)
    accuracy=round(accuracy,2)
    return accuracy
def train_all_model(x_train,x_test,y_train,y_test):
    logreg_obj=LogisticRegression()
    logreg_obj.fit(x_train, y_train)

    decitree_obj=DecisionTreeClassifier()
    decitree_obj.fit(x_train,y_train)

    random_for_obj=RandomForestClassifier()
    random_for_obj.fit(x_train,y_train)

    xg_boost_obj=XGBClassifier()
    xg_boost_obj.fit(x_train,y_train)

    ypred_logreg=logreg_obj.predict(x_test)
    ypred_decitree=decitree_obj.predict(x_test)
    ypred_randfor=random_for_obj.predict(x_test)
    ypred_xg=xg_boost_obj.predict(x_test)

    log_acc=accuracy_score(y_test,ypred_logreg)
    decitree_acc=accuracy_score(y_test,ypred_decitree)
    randfor_acc=accuracy_score(y_test,ypred_randfor)
    xg_acc=accuracy_score(y_test,ypred_xg)

    return log_acc,decitree_acc,randfor_acc,xg_acc
def user_value_prediction(fa,va,ca,rs,c,fsd,tsd,d,ph,s,a,df):
    x = df.iloc[:, :-1]
    y = df['quality'].apply(lambda
                                y_value: 1 if y_value >= 7 else 0)  # label binarization : instead of having so many quality values we can change them to 0 & 1
    # if the value is 7 or greater then we change it to 1 else to 0 (1: high quality, 0: low quality)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=6)

    xg=XGBClassifier()
    xg.fit(x_train,y_train)
    user_val_predict=xg.predict([[fa,va,ca,rs,c,fsd,tsd,d,ph,s,a]])
    return  user_val_predict


#----------------------------------------------------------------------------------------------------




