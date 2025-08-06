# NutriClass: Classification + Visualization App
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from scipy.stats import zscore

# Streamlit setup
st.set_page_config(page_title="NutriClass Classifier", layout="wide")
st.title("🥗 NutriClass: Food Classification Using Nutritional Data")

# ------------------------ Data Load ------------------------
file_path = r"C:\\Users\\Ravi\\Desktop\\Desktop\\synthetic_food_dataset_imbalanced.csv"
df = pd.read_csv(file_path)

st.subheader("📄 Raw Dataset Preview")
st.dataframe(df.head())

# ---------------------- Preprocessing ----------------------
df.drop_duplicates(inplace=True)
df.drop(columns=["Food_Name"], errors='ignore', inplace=True)

df.fillna(df.mean(numeric_only=True), inplace=True)
df.fillna(df.mode().iloc[0], inplace=True)

# Outlier removal
z_scores = np.abs(zscore(df.select_dtypes(include=[np.number])))
df = df[(z_scores < 3).all(axis=1)]

# Target and features
target_col = "Meal_Type"
X = df.drop(columns=[target_col])
y = df[target_col]

#Label encoding
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

numeric_features = X.select_dtypes(include=["float64", "int64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

# Feature selection pipeline
NUM_TOP_FEATURES = 8
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("selectk", SelectKBest(score_func=f_classif, k=NUM_TOP_FEATURES)),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, stratify=y_encoded, test_size=0.2, random_state=42
)

# PCA if too many features
#if X_train.shape[1] > 300:
#    st.warning(f"High feature count ({X_train.shape[1]}). Applying PCA → 100 comps")
#    pca = PCA(n_components=100)
#    X_train = pca.fit_transform(X_train)
#    X_test = pca.transform(X_test)
#    st.info(f"PCA retained {np.sum(pca.explained_variance_ratio_):.2%} variance")

# ---------------------- Model Selection ----------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss'),
    "Gradient Boosting": GradientBoostingClassifier()
}

model_name = st.sidebar.selectbox("Select Classification Model", list(models.keys()))
model = models[model_name]

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

# ---------------------- Evaluation ----------------------
st.subheader(f"📊 Evaluation for: {model_name}")
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)
cm = confusion_matrix(y_test, y_pred)

precision = report['weighted avg']['precision']
recall = report['weighted avg']['recall']
f1 = report['weighted avg']['f1-score']

# Metrics
st.metric("Accuracy", f"{acc:.4f}")
st.metric("Weighted Precision", f"{precision:.4f}")
st.metric("Weighted Recall", f"{recall:.4f}")
st.metric("Weighted F1-Score", f"{f1:.4f}")

# Classification report
st.subheader("📋 Classification Report")
report_df = pd.DataFrame(report).transpose()
st.dataframe(report_df.style.highlight_max(axis=0))

# Confusion matrix
st.subheader("🔢 Confusion Matrix")
fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
ax_cm.set_title(f"Confusion Matrix - {model_name}")
ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("Actual")
st.pyplot(fig_cm)

# ---------------------- Visualizations ----------------------
st.subheader("📈 Exploratory Data Analysis (EDA)")

# Boxplot
st.markdown("### 📦 Boxplot of Numerical Features")
selected_box_col = st.selectbox("Select Feature for Boxplot", numeric_features)
fig_box, ax_box = plt.subplots()
sns.boxplot(data=df, y=selected_box_col, x="Meal_Type", ax=ax_box)
ax_box.set_title(f"Boxplot of {selected_box_col} by Meal Type")
st.pyplot(fig_box)

# Scatter plot
st.markdown("### 🔘 Scatter Plot")
x_scatter = st.selectbox("X-axis Feature", numeric_features, key='x')
y_scatter = st.selectbox("Y-axis Feature", numeric_features, key='y')
fig_scatter, ax_scatter = plt.subplots()
sns.scatterplot(data=df, x=x_scatter, y=y_scatter, hue="Meal_Type", ax=ax_scatter)
ax_scatter.set_title(f"Scatter Plot: {x_scatter} vs {y_scatter}")
st.pyplot(fig_scatter)

# Correlation heatmap
#st.markdown("### 🔥 Correlation Heatmap")

# User selects a numeric column to compare
#selected_target = st.selectbox("Select Target Numeric Column for Correlation", numeric_features)
#corr = df[numeric_features].corr()
# Target column
#target_column = "Meal_Type"
# Filter correlations
#filtered_corr = corr[[selected_target]].sort_values(by=selected_target, ascending=False)

# Convert to top features list (excluding self)
#top_features = filtered_corr.drop(index=selected_target).head(5).index.tolist()

# Add target back in for heatmap
#top_features.append(selected_target.head(5))
# Select correlations only with "Calories"
#target_column = "Meal_Type"
#filtered_corr = corr[[target_column]].sort_values(by=target_column, ascending=False)
#fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
#sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax_corr)
#ax_corr.set_title("Correlation Heatmap of Numeric Features")
#st.pyplot(fig_corr)

# Correlation heatmap
st.markdown("### 🔥 Correlation Heatmap (Top 5 Features)")

# Let user choose a target numeric column
selected_target = st.selectbox("Select Target Numeric Column for Correlation", numeric_features)

# Compute full correlation matrix
corr = df[numeric_features].corr()

# Get top 5 features most correlated with selected target (excluding itself)
filtered_corr = corr[[selected_target]].drop(index=selected_target).abs().sort_values(by=selected_target, ascending=False)
top_features = filtered_corr.head(2).index.tolist()
top_features.append(selected_target)  # Add the target column back

# Plot heatmap only for selected features
fig_corr, ax_corr = plt.subplots(figsize=(8, 6))
sns.heatmap(df[top_features].corr(), annot=True, cmap="coolwarm", ax=ax_corr)
ax_corr.set_title(f"Top 5 Features Correlated with '{selected_target}'")
st.pyplot(fig_corr)

# ---------------------- Model Comparison ----------------------
st.subheader("🏁 Model Comparison Summary (Weighted F1-Score)")
results = {}
for name, model_temp in models.items():
    temp_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model_temp)
    ])
    temp_pipe.fit(X_train, y_train)
    y_pred_temp = temp_pipe.predict(X_test)
    f1_temp = classification_report(y_test, y_pred_temp, output_dict=True)['weighted avg']['f1-score']
    results[name] = f1_temp

summary_df = pd.DataFrame.from_dict(results, orient="index", columns=["Weighted F1-Score"])
summary_df = summary_df.sort_values("Weighted F1-Score", ascending=False)
st.dataframe(summary_df.style.highlight_max(axis=0))
