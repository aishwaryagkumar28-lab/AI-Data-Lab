from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

import pandas as pd
import shutil
import os

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from data_handler import (
    load_data,
    preprocess,
    dataset_profile
)

app = FastAPI()

# =========================================
# CORS
# =========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_PATH = "uploads/data.csv"
vector_db = None

cached_df = None

# =========================================
# HOME
# =========================================

@app.get("/")
async def home():

    return {
        "message": "AI Data Lab Running Successfully"
    }

# =========================================
# UPLOAD DATASET
# =========================================

@app.post("/upload")
async def upload(file: UploadFile = File(...)):

    global cached_df

    os.makedirs("uploads", exist_ok=True)

    with open(UPLOAD_PATH, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    cached_df = load_data(UPLOAD_PATH)

    cached_df = preprocess(cached_df)

    profile = dataset_profile(cached_df)

    return {

        "message":
            "Dataset uploaded successfully",

        "profile":
            profile
    }

@app.get("/columns")
async def get_columns():

    global cached_df

    if cached_df is None:

        return {
            "error":"Upload dataset first"
        }

    return {

        "all_columns":
            list(cached_df.columns),

        "numeric_columns":
            list(
                cached_df
                .select_dtypes(include='number')
                .columns
            )
    }
# =========================================
# ANALYZE
# =========================================

@app.post("/analyze")
async def analyze(mode: str, query: str):

    global cached_df

    if cached_df is None:

        return {
            "error": "Please upload dataset first"
        }

    df = cached_df

    # =====================================
    # LLM MODE
    # =====================================

    if mode == "llm":

        rows, cols = df.shape

        numeric = df.select_dtypes(include=['number'])

        summary = f"""
AI DATA LAB - DATASET SUMMARY

Dataset Overview
----------------------------
Total Rows      : {rows}
Total Columns   : {cols}

Column Names
----------------------------
{', '.join(df.columns)}

Dataset Insights
----------------------------
• The dataset has been cleaned successfully.
• Missing values and duplicate rows were removed.
• Numeric columns were analyzed for statistics.
• The dataset is ready for AI and ML analysis.

Statistical Summary
----------------------------
{numeric.describe().to_string()}

Top 5 Records
----------------------------
{df.head(5).to_string(index=False)}
"""

        # QUERY BASED INSIGHTS

        q = query.lower()

        if "summary" in q:

            return {
                "result": summary
            }

        elif "insight" in q:

            insights = f"""
DATA INSIGHTS

• Total Records: {rows}

• Number of Features: {cols}

• Numeric Features:
{', '.join(numeric.columns)}

• Average Values:
{numeric.mean().to_string()}

• Maximum Values:
{numeric.max().to_string()}

• Minimum Values:
{numeric.min().to_string()}

The dataset appears structured and suitable for analysis.
"""

            return {
                "result": insights
            }

        else:

            return {
                "result": summary
            }

    # =====================================
    # ML MODE
    # =====================================

    elif mode == "ml":

        q = query.lower()

        numeric = df.select_dtypes(include=['number'])

        if len(numeric.columns) < 2:

            return {
                "error": "Dataset must contain minimum 2 numeric columns"
            }

        X = numeric.iloc[:, :-1]
        y = numeric.iloc[:, -1]

        # =================================
        # LINEAR REGRESSION
        # =================================

        if "linear" in q:

            model = LinearRegression()

            model.fit(X, y)

            return {

                "result": f"""
LINEAR REGRESSION ANALYSIS

The Linear Regression model was trained successfully.

Target Column:
{numeric.columns[-1]}

Input Features:
{', '.join(X.columns)}

Model Coefficients:
{model.coef_.tolist()}

The model identifies relationships between features and predicts continuous values.
"""
            }

        # =================================
        # LOGISTIC REGRESSION
        # =================================

        elif "logistic" in q:

            y = y.astype(int)

            model = LogisticRegression(max_iter=1000)

            model.fit(X, y)

            return {

                "result": f"""
LOGISTIC REGRESSION ANALYSIS

The Logistic Regression model was executed successfully.

Classes Found:
{model.classes_.tolist()}

This algorithm is used for classification problems.
"""
            }

        # =================================
        # DECISION TREE
        # =================================

        elif "decision tree" in q:

            y = y.astype(int)

            model = DecisionTreeClassifier()

            model.fit(X, y)

            predictions = model.predict(X[:10])

            return {

                "result": f"""
DECISION TREE ANALYSIS
olumns()
The Decision Tree model classified the dataset successfully.

Sample Predictions:
{predictions.tolist()}

Decision Trees are useful for rule-based classification.
"""
            }

        # =================================
        # RANDOM FOREST
        # =================================

        elif "random forest" in q:

            y = y.astype(int)

            model = RandomForestClassifier()

            model.fit(X, y)

            predictions = model.predict(X[:10])

            return {

                "result": f"""
RANDOM FOREST ANALYSIS

Random Forest algorithm executed successfully.

Sample Predictions:
{predictions.tolist()}

Random Forest improves prediction accuracy using multiple trees.
"""
            }

        # =================================
        # KNN
        # =================================

        elif "knn" in q:

            y = y.astype(int)

            model = KNeighborsClassifier()

            model.fit(X, y)

            predictions = model.predict(X[:10])

            return {

                "result": f"""
KNN ANALYSIS

K-Nearest Neighbors algorithm executed successfully.

Sample Predictions:
{predictions.tolist()}

KNN classifies records based on nearest neighboring points.
"""
            }

        # =================================
        # SVM
        # =================================

        elif "svm" in q:

            y = y.astype(int)

            model = SVC()

            model.fit(X, y)

            predictions = model.predict(X[:10])

            return {

                "result": f"""
SVM ANALYSIS

Support Vector Machine executed successfully.

Sample Predictions:
{predictions.tolist()}

SVM is effective for classification and pattern recognition.
"""
            }

        # =================================
        # PCA
        # =================================

        elif "pca" in q:

            pca = PCA(n_components=2)

            transformed = pca.fit_transform(numeric)

            return {

                "result": f"""
PCA ANALYSIS

Principal Component Analysis completed successfully.

Variance Ratio:
{pca.explained_variance_ratio_.tolist()}

PCA reduces dimensionality while preserving important information.
"""
            }

        # =================================
        # DEFAULT KMEANS
        # =================================

        else:

            model = KMeans(n_clusters=3)

            labels = model.fit_predict(numeric)

            return {

                "result": f"""
KMEANS CLUSTERING ANALYSIS

The dataset was grouped into 3 clusters successfully.

Cluster Labels:
{labels[:30].tolist()}

KMeans groups similar records into clusters.
"""
            }

    # =====================================
    # RAG MODE
    # =====================================

    elif mode == "rag":

        text = df.head(15).to_string(index=False)

        return {

            "result": f"""
RAG CONTEXT SEARCH

Relevant Dataset Context:

{text}

The above information was retrieved from the uploaded dataset.
"""
        }

    return {
        "error": "Invalid mode selected"
    }

# =========================================
# VISUALIZATION
# =========================================

@app.get("/visualize")
async def visualize(

    chart: str,

    x_col: str = None,

    y_col: str = None
):

    global cached_df

    if cached_df is None:

        return {
            "error":
                "Upload dataset first"
        }

    df = cached_df

    numeric = df.select_dtypes(include='number')

    if numeric.empty:

        return {
            "error":
                "No numeric columns"
        }

    if x_col is None:

        x_col = df.columns[0]

    if y_col is None:

        y_col = numeric.columns[0]

    return {

        "labels":
            df[x_col]
            .astype(str)
            .head(20)
            .tolist(),

        "datasets":[

            {

                "label": y_col,

                "data":
                    df[y_col]
                    .head(20)
                    .tolist()
            }
        ]
    }