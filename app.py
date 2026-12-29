
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "final_model_pipeline.joblib"
SHAP_PATH = BASE_DIR / "models" / "shap_reference.joblib"
METADATA_PATH = BASE_DIR / "models" / "final_model_metadata.json"
DATA_PATH = BASE_DIR / "data" / "heart_disease_cleaned.csv"

st.set_page_config(
    page_title="CardioXAI - Cardiovascular Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_shap_reference():
    return joblib.load(SHAP_PATH)

@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r") as file:
        return json.load(file)

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)

try:
    model = load_model()
    shap_reference = load_shap_reference()
    metadata = load_metadata()
    df = load_dataset()
except Exception as e:
    st.error(f"Error loading project files: {e}")
    st.stop()

numerical_features = metadata["numerical_features"]
categorical_features = metadata["categorical_features"]
target_column = metadata["target_column"]
all_features = numerical_features + categorical_features

missing_columns = [col for col in all_features if col not in df.columns]

if missing_columns:
    st.error(f"Dataset is missing these columns: {missing_columns}")
    st.stop()

st.title("❤️ CardioXAI")
st.subheader("Explainable AI for Cardiovascular Disease Prediction")
st.write(
    "An interactive machine learning application that predicts cardiovascular "
    "disease risk and provides explanations using SHAP."
)

st.warning(
    "Educational and research demonstration only. This application is not a "
    "medical diagnostic tool and should not replace professional medical advice."
)

st.divider()

st.header("1. Model Performance")

metrics = metadata["selected_test_metrics"]

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
c2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
c3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
c4.metric("F1 Score", f"{metrics['f1_score'] * 100:.2f}%")
c5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

st.caption(
    f"Selected model: {metadata['selected_model_name']} | "
    f"Cross-validation ROC-AUC: {metrics['cv_roc_auc']}"
)

st.divider()

st.header("2. Model Comparison")

comparison = pd.DataFrame(metadata["all_models_test_comparison"])

st.dataframe(comparison, use_container_width=True, hide_index=True)

chart_data = comparison.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
]

st.bar_chart(chart_data)

st.divider()

st.header("3. Cardiovascular Disease Prediction")

st.write("Enter the patient's health parameters below.")

with st.form("prediction_form"):

    st.subheader("Numerical Parameters")

    numerical_inputs = {}

    columns = st.columns(2)

    for i, feature in enumerate(numerical_features):
        values = pd.to_numeric(df[feature], errors="coerce").dropna()

        if values.empty:
            default_value = 0.0
            min_value = -100000.0
            max_value = 100000.0
        else:
            default_value = float(values.median())
            min_value = float(values.min())
            max_value = float(values.max())

        with columns[i % 2]:
            numerical_inputs[feature] = st.number_input(
                feature.replace("_", " ").title(),
                min_value=min_value,
                max_value=max_value,
                value=default_value,
                step=1.0
            )

    st.subheader("Categorical Parameters")

    categorical_inputs = {}

    columns = st.columns(2)

    for i, feature in enumerate(categorical_features):
        categories = df[feature].dropna().unique().tolist()

        if not categories:
            st.error(f"No valid categories found for {feature}.")
            st.stop()

        categories = sorted(categories, key=lambda x: str(x))

        with columns[i % 2]:
            categorical_inputs[feature] = st.selectbox(
                feature.replace("_", " ").title(),
                options=categories
            )

    submitted = st.form_submit_button(
        "Predict Cardiovascular Disease Risk",
        use_container_width=True
    )

if submitted:

    input_data = {}

    input_data.update(numerical_inputs)
    input_data.update(categorical_inputs)

    input_df = pd.DataFrame([input_data], columns=all_features)

    try:
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        classes = list(model.named_steps["classifier"].classes_)
        positive_index = classes.index(1) if 1 in classes else len(classes) - 1
        positive_probability = float(probabilities[positive_index])

        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            if prediction == 1:
                st.error("The model predicts a positive cardiovascular disease result.")
            else:
                st.success("The model predicts a negative cardiovascular disease result.")

        with result_col2:
            st.metric(
                "Predicted probability for class 1",
                f"{positive_probability * 100:.2f}%"
            )

        st.caption(
            "The probability is the model's estimated probability for class 1, "
            "not a clinically validated measure of an individual's disease risk."
        )

        st.divider()

        st.header("4. SHAP Explainability")

        try:
            import shap

            classifier = model.named_steps["classifier"]

            transformed_input = model.named_steps["preprocessor"].transform(input_df)

            feature_names = shap_reference.get("feature_names")

            if feature_names is None:
                feature_names = model.named_steps[
                    "preprocessor"
                ].get_feature_names_out()

            feature_names = list(feature_names)

            transformed_df = pd.DataFrame(
                transformed_input,
                columns=feature_names
            )

            background = shap_reference["X_train_transformed_df"]

            if isinstance(background, pd.DataFrame):
                background = background.reindex(
                    columns=feature_names,
                    fill_value=0
                )

            explainer = shap.TreeExplainer(
                classifier,
                data=background,
                feature_perturbation="interventional"
            )

            shap_values = explainer.shap_values(
                transformed_df,
                check_additivity=False
            )

            if isinstance(shap_values, list):
                class_index = (
                    classes.index(1) if 1 in classes else len(shap_values) - 1
                )
                contribution_values = np.asarray(
                    shap_values[class_index]
                )[0]

            else:
                shap_array = np.asarray(shap_values)

                if shap_array.ndim == 3:
                    class_index = (
                        classes.index(1) if 1 in classes else shap_array.shape[2] - 1
                    )
                    contribution_values = shap_array[0, :, class_index]

                elif shap_array.ndim == 2:
                    contribution_values = shap_array[0]

                else:
                    raise ValueError("Unexpected SHAP output dimensions.")

            explanation_df = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Value": contribution_values
            })

            explanation_df["Absolute Importance"] = (
                explanation_df["SHAP Value"].abs()
            )

            explanation_df = explanation_df.sort_values(
                "Absolute Importance",
                ascending=False
            )

            st.write(
                "The chart shows which transformed input features contributed "
                "most to this individual prediction."
            )

            fig, ax = plt.subplots(figsize=(10, 6))

            plot_data = explanation_df.head(15).sort_values(
                "SHAP Value"
            )

            ax.barh(
                plot_data["Feature"],
                plot_data["SHAP Value"]
            )

            ax.axvline(0, linewidth=0.8)
            ax.set_xlabel("SHAP Value")
            ax.set_ylabel("Features")
            ax.set_title("SHAP Explanation for Individual Prediction")

            st.pyplot(fig)
            plt.close(fig)

            st.dataframe(
                explanation_df[
                    ["Feature", "SHAP Value"]
                ].head(15),
                use_container_width=True,
                hide_index=True
            )

        except Exception as e:
            st.warning(f"SHAP explanation could not be generated: {e}")

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()

st.header("5. Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric("Input Features", len(all_features))
col3.metric("Missing Values", int(df[all_features].isnull().sum().sum()))

with st.expander("View Dataset"):
    st.dataframe(df, use_container_width=True)

with st.expander("View Dataset Statistics"):
    st.dataframe(
        df[all_features].describe(include="all").transpose(),
        use_container_width=True
    )

st.divider()

st.caption(
    "CardioXAI | MSc Mathematics and Data Science Minor Project"
)
