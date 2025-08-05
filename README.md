# Wine Quality Detector

## Overview
Wine Quality Detector is a machine learning project designed to predict the quality of wine based on various physicochemical properties. The project leverages multiple ML models and provides a comparative analysis of their performance. It features a user-friendly interface built with **Streamlit** and visualizations to help users understand the results and model metrics.

## How It Works
1. **Data Loading:**
   - The app, built with Streamlit, allows you to select a wine dataset (red or white) from the `data/` folder.
   - The selected dataset is loaded and displayed for preview.

2. **Preprocessing:**
   - The data is preprocessed, including feature selection and label binarization (quality scores are converted to binary: high or low quality).
   - The dataset is split into training and testing sets.

3. **Model Selection & Training:**
   - You can choose from several machine learning models (Logistic Regression, Decision Tree, Random Forest, XGBoost).
   - The selected model is trained on the training data.
   - Optionally, you can train all models at once for comparison.

4. **Evaluation:**
   - The trained model(s) are evaluated on the test set.
   - Accuracy and other metrics are calculated and displayed.

5. **Visualization:**
   - The app provides visualizations such as correlation matrices and comparison charts to help interpret the results.
   - Screenshots in the `screenshots/` folder illustrate the interface and outputs.

6. **Custom Prediction:**
   - Users can input custom wine parameters to predict quality using the trained models.

7. **Model Saving:**
   - Trained models are saved in the `trained_model/` directory for future use.

## Features
- Predict wine quality using multiple machine learning models
- Compare model accuracies and metrics
- Visualize correlations and model performance
- Custom input for wine parameters
- Screenshots for easy reference

## Project Structure
```
├── data/                # Datasets and model metrics
├── screenshots/         # Visualizations and UI screenshots
├── src/                 # Source code
├── trained_model/       # Saved ML models
```

## Screenshots
| Home Page | Correlation Matrix | Model Comparison |
|-----------|-------------------|------------------|
| ![Home](screenshots/home_page.png) | ![Correlation](screenshots/correlation_matrix.png) | ![Comparison](screenshots/comparison_chart.png) |

| Custom Input | Metric Comparison | Train Models |
|--------------|------------------|--------------|
| ![Custom Input](screenshots/custom_input_wine_parameters.png) | ![Metric Comparison](screenshots/metric_comparison.png) | ![Train Models](screenshots/train_with_multiple_models.png) |

## Getting Started

## How to Run the Project
Follow these steps to set up and run the Wine Quality Detector:

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mohanvh/Wine-Quality-Detector.git
   ```

2. **Navigate to the project directory:**
   ```bash
   cd Wine-Quality-Detector
   ```

3. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the application:**
   ```bash
   python src/main.py
   ```

The application will launch and you can interact with the Wine Quality Detector through the provided interface.

## Data
- `data/new_winequality-red.csv` and `data/new_winequality-white.csv`: Wine datasets (already included in the `data/` folder)
- `data/model_accuracies.csv` and `data/model_metrics.csv`: Model performance metrics

## Models
Trained models are stored in the `trained_model/` directory and loaded for predictions.

### Machine Learning Models Used
- **Logistic Regression**
- **Decision Tree Classifier**
- **Random Forest Classifier**
- **Support Vector Machine (SVM)**
- **XGBoost Classifier**

These models are trained and evaluated to predict wine quality, and their performance is compared within the application.
## Requirements
All required Python packages are listed in `requirements.txt`.



## License
This project is licensed under the MIT License.

## Author
- [mohanvh](https://github.com/mohanvh)
