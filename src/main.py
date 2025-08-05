import os

import numpy as np
import pandas as pd
import streamlit as st
from requests.packages import target
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import time

#from src.ml_utility import read_data, preprocess_data, train_model, evaluate_model


from ml_utility import (read_data,preprocess_data,train_model,evaluate_model,train_all_model,user_value_prediction)
#from src.ml_utility import train_all_model

#get the working directory of the main.py file
working_dir=os.path.dirname(os.path.abspath(__file__))

#get the parent directory of working_dir
parent_dir=os.path.dirname(working_dir)

st.set_page_config(

    page_title="Wine Quality Detector ",
    page_icon="🍷",
    layout="centered"
)

st.title("Wine Quality Detector 🍷")

dataset_list=os.listdir(f"{parent_dir}/data")
dataset=st.selectbox("Select the dataset",dataset_list,index=None)

df=read_data(dataset)

if df is not None:
    st.dataframe(df.head())

    col1,col2=st.columns(2)

    model_dictionary={
        "Logistic Regression":LogisticRegression(),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest Classifier":RandomForestClassifier(),
        "XGBoost Classifier": XGBClassifier()
    }


    with col1:
        selected_model=st.selectbox("Select a Model",list(model_dictionary.keys()))
    with col2:
        model_name=st.text_input("Model Name")


    if st.button("Train the model"):
        x_train,x_test,y_train,y_test=preprocess_data(df)
        model_to_trained=model_dictionary[selected_model]
        model=train_model(x_train,y_train,model_to_trained,model_name)
        accuracy= evaluate_model(model,x_test,y_test)*100

        st.success("Test Accuracy: "+str(accuracy)+"%")

    if st.button("Train With All Models"):
        x_train, x_test, y_train, y_test = preprocess_data(df)
        log_acc,decitree_acc,randfor_acc,xg_acc=train_all_model(x_train, x_test, y_train, y_test)
        log_acc=round(log_acc,3)
        decitree_acc=round(decitree_acc,3)
        randfor_acc=round(randfor_acc,3)
        xg_acc=round(xg_acc,3)

        #progress bars for accuracy scores for all trained models

        model_accuracies = {
            "Logistic Regression": log_acc,
            "Decision Tree": decitree_acc,
            "Random Forest": randfor_acc,
            "XGBoost": xg_acc
        }



        st.title("Model Accuracy Scores")

        # Loop through the dictionary and display progress bars
        for model, accuracy in model_accuracies.items():
            st.subheader(model)  # Display the model name as a subheader

            # Ensure accuracy is between 0.0 and 1.0
            if 0.0 <= accuracy <= 1.0:
                st.progress(accuracy)  # Update progress bar with accuracy value
                st.text(f"Accuracy: {accuracy * 100:.2f}%")  # Show accuracy as percentage
            else:
                st.error(f"Invalid accuracy value for {model}: {accuracy}")
    import streamlit as st

    # Title
    st.title("Wine Quality Input Form")

    # Define input labels for the 11 features
    input_labels = [
        "Fixed Acidity", "Volatile Acidity", "Citric Acid", "Residual Sugar",
        "Chlorides", "Free Sulfur Dioxide", "Total Sulfur Dioxide", "Density",
        "pH", "Sulphates", "Alcohol"
    ]

    # Define ranges for inputs (optional)
    input_ranges = {
        "Fixed Acidity": (3.0, 16.0),
        "Volatile Acidity": (0.1, 1.5),
        "Citric Acid": (0.0, 1.0),
        "Residual Sugar": (0.5, 15.5),
        "Chlorides": (0.01, 0.6),
        "Free Sulfur Dioxide": (1, 72),
        "Total Sulfur Dioxide": (6, 289),
        "Density": (0.9900, 1.0040),
        "pH": (2.7, 4.0),
        "Sulphates": (0.3, 2.0),
        "Alcohol": (8.0, 15.0)
    }

    # Arrange inputs in a grid
    cols = st.columns(3)  # Split into 3 columns
    user_inputs = {}

    for idx, label in enumerate(input_labels):
        with cols[idx % 3]:  # Cycle through columns
            min_val, max_val = input_ranges[label]
            user_inputs[label] = st.number_input(
                label,
                min_value=float(min_val),
                max_value=float(max_val),
                step=0.1,
                format="%.2f"
            )

if st.button("Submit"):
    # Assign the inputs to their respective variables
    fixed_acidity = user_inputs["Fixed Acidity"]
    volatile_acidity = user_inputs["Volatile Acidity"]
    citric_acid = user_inputs["Citric Acid"]
    residual_sugar = user_inputs["Residual Sugar"]
    chlorides = user_inputs["Chlorides"]
    free_sulfur_dioxide = user_inputs["Free Sulfur Dioxide"]
    total_sulfur_dioxide = user_inputs["Total Sulfur Dioxide"]
    density = user_inputs["Density"]
    ph = user_inputs["pH"]
    sulphates = user_inputs["Sulphates"]
    alcohol = user_inputs["Alcohol"]

    userval_pred=user_value_prediction(fixed_acidity,volatile_acidity,citric_acid,residual_sugar,chlorides,free_sulfur_dioxide,total_sulfur_dioxide,density,ph,sulphates,alcohol,df)


    def red_message(message):
        st.markdown(
            f"""
            <div style="background-color: #e5383b; color: #660708; padding: 10px; border-radius: 5px; border: 1px solid #f5c6cb;">
                {message}
            </div>
            """,
            unsafe_allow_html=True
        )


    if userval_pred[0]==1:
        st.success("Cheers!, These Measurements Will Lead To Good Quality Wine 🍷")
    else:
        red_message('Sorry, These Measurements Will Lead To Bad Quality Wine 😞')

if st.button("Correlation"):
    correlation = df.corr()  # Fixed the reference to the dataframe
    fig, ax = plt.subplots(figsize=(10, 10))
    sns.heatmap(correlation, cbar=True, square=True, fmt='.1f', annot=True, annot_kws={'size': 8}, cmap='Purples',ax=ax)
    st.pyplot(fig)  # Display the heatmap with the figure object

# arr = np.random.normal(1, 1, size=100)
    # fig, ax = plt.subplots()
    # ax.hist(arr, bins=20)
    #
    # st.pyplot(fig)

#------------------------------------------------------------------------



if st.button("Show Comparison Chart"):
    # Prepare and preprocess data
    x_train, x_test, y_train, y_test = preprocess_data(df)

    # Define models and names
    models = {
        "Logistic Regression": LogisticRegression(),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "XGBoost": XGBClassifier()
    }

    # Store accuracy scores for each model
    accuracies = {}

    # Train and evaluate each model
    for model_name, model in models.items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        accuracy = accuracy_score(y_test, y_pred)
        accuracies[model_name] = round(accuracy, 3)

    # Create a bar chart to visualize accuracies
    st.subheader("Comparison of Model Accuracies")
    fig, ax = plt.subplots()
    ax.bar(accuracies.keys(), accuracies.values(), color=['blue', 'green', 'orange', 'red'])
    ax.set_ylabel('Accuracy')
    ax.set_xlabel('Model')
    ax.set_title('Comparison of Model Accuracies')
    ax.set_ylim(0, 1.0)  # Ensure y-axis is in the range of 0 to 1
    for index, value in enumerate(accuracies.values()):
        ax.text(index, value + 0.02, f"{value * 100:.2f}%", ha='center')  # Add percentage labels

    st.pyplot(fig)


#----------------------------------------------------------------------------------------------------------------------------


#Comparison Table and Graph Code


from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, r2_score
import matplotlib.pyplot as plt

if st.button("Generate Comparison Metrics and Line Graph"):
    # Prepare data (ensure you preprocess data before using this section)
    x_train, x_test, y_train, y_test = preprocess_data(df)

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "XGBoost": XGBClassifier()
    }

    # Train and evaluate each model
    metrics = {
        "Model": [],
        "Accuracy": [],
        "F1 Score": [],
        "Precision": [],
        "Recall": [],
        "R² Score": []
    }

    for model_name, model in models.items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        # Calculate metrics
        metrics["Model"].append(model_name)
        metrics["Accuracy"].append(round(accuracy_score(y_test, y_pred), 3))
        metrics["F1 Score"].append(round(f1_score(y_test, y_pred), 3))
        metrics["Precision"].append(round(precision_score(y_test, y_pred), 3))
        metrics["Recall"].append(round(recall_score(y_test, y_pred), 3))

        # R² score requires regression-like predictions; use mean for consistent output
        metrics["R² Score"].append(round(r2_score(y_test, y_pred), 3))

    # Convert metrics to a DataFrame
    metrics_df = pd.DataFrame(metrics)

    # Display the metrics table
    st.subheader("Model Performance Metrics")
    st.dataframe(metrics_df)

    # Save to CSV (optional, for external use)
    metrics_df.to_csv(f"{parent_dir}/data/model_metrics.csv", index=False)

    # Line graph for metrics comparison
    st.subheader("Metrics Comparison ")
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot each metric as a line graph
    for metric in ["Accuracy", "F1 Score", "Precision", "Recall", "R² Score"]:
        ax.plot(metrics["Model"], metrics[metric], marker='o', label=metric)

    ax.set_title("Comparison of Model Metrics")
    ax.set_xlabel("Models")
    ax.set_ylabel("Metrics")
    ax.legend(title="Metrics", loc="lower right")
    ax.grid(True)

    # Display the plot
    st.pyplot(fig)



















