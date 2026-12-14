
from pathlib import Path
from io import StringIO
import math

import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)


# -----------------------------
# Page settings
# -----------------------------

st.set_page_config(
    page_title="EquipmentAlert AI",
    page_icon="🏥",
    layout="wide"
)


# -----------------------------
# Custom dashboard colors
# -----------------------------

st.markdown("""
<style>

    .stApp {
        background-color: #101B30;
        color: #F1F5F9;
    }

    [data-testid="stSidebar"] {
        background-color: #17263D;
    }

    h1, h2, h3 {
        color: #F1F5F9 !important;
    }

    p, label, .stMarkdown {
        color: #D5E1EF;
    }

    [data-testid="stMetric"] {
        background-color: #1C2B43;
        border: 1px solid #344762;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: #55D6D0;
    }

    [data-testid="stMetricLabel"] {
        color: #B8C9DC;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background-color: #168EAD;
        color: white;
        border: none;
        border-radius: 9px;
        font-weight: bold;
        padding: 10px;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background-color: #20B8C5;
        color: white;
    }

    div[data-testid="stForm"],
    div[data-testid="stExpander"] {
        background-color: #17263D;
        border: 1px solid #344762;
        border-radius: 12px;
    }

    hr {
        border-color: #344762;
    }

</style>
""", unsafe_allow_html=True)


# -----------------------------
# Main heading
# -----------------------------

st.title("🏥 EquipmentAlert AI")

st.markdown(
    "### Medical Equipment Maintenance Predictor"
)

st.markdown(
    "An educational AI system that analyzes equipment "
    "information and identifies patterns associated "
    "with possible maintenance needs."
)

st.info(
    "CLASSROOM PROTOTYPE | Uses 24 fictional equipment "
    "records. Not intended for real medical equipment decisions."
)


# -----------------------------
# Dataset settings
# -----------------------------

CSV_PATH = Path(__file__).resolve().parent / "data.csv"

EXPECTED_COLUMNS = [
    "equipment_id",
    "equipment_type",
    "equipment_age_years",
    "hours_since_service",
    "days_since_service",
    "average_daily_use",
    "temperature_c",
    "vibration_mm_s",
    "error_events_30d",
    "downtime_hours_30d",
    "maintenance_soon"
]

NUMERIC_COLUMNS = [
    "equipment_age_years",
    "hours_since_service",
    "days_since_service",
    "average_daily_use",
    "temperature_c",
    "vibration_mm_s",
    "error_events_30d",
    "downtime_hours_30d"
]

CATEGORICAL_COLUMNS = [
    "equipment_type"
]

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

TARGET_COLUMN = "maintenance_soon"


# -----------------------------
# Load and train the AI model
# -----------------------------

@st.cache_data(show_spinner="Training EquipmentAlert AI...")

def train_model(csv_contents):

    # Read the saved CSV
    df = pd.read_csv(StringIO(csv_contents))

    # Check required columns
    missing = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    df = df[EXPECTED_COLUMNS].copy()

    if df.empty:
        raise ValueError("Your dataset is empty.")

    # Check missing values
    if df.isna().any().any():
        raise ValueError(
            "Your dataset contains missing values."
        )

    # Check equipment IDs
    df["equipment_id"] = (
        df["equipment_id"].astype(str).str.strip()
    )

    if (
        df["equipment_id"].eq("").any()
        or df["equipment_id"].duplicated().any()
    ):
        raise ValueError(
            "Equipment IDs must be unique and non-empty."
        )

    # Validate text columns
    for column in CATEGORICAL_COLUMNS + [TARGET_COLUMN]:

        df[column] = (
            df[column].astype(str).str.strip()
        )

        if df[column].eq("").any():
            raise ValueError(
                f"{column} contains an empty value."
            )

    # Check target labels
    if not set(df[TARGET_COLUMN]).issubset({"Yes", "No"}):
        raise ValueError(
            "Maintenance labels must be Yes or No."
        )

    # Validate numeric columns
    for column in NUMERIC_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if df[column].isna().any():
            raise ValueError(
                f"{column} contains invalid numbers."
            )

        if not df[column].map(math.isfinite).all():
            raise ValueError(
                f"{column} contains infinite values."
            )

        if (df[column] < 0).any():
            raise ValueError(
                f"{column} cannot contain negative values."
            )

    if (df["average_daily_use"] > 24).any():
        raise ValueError(
            "Average daily use cannot exceed 24 hours."
        )

    if (df["downtime_hours_30d"] > 720).any():
        raise ValueError(
            "Monthly downtime cannot exceed 720 hours."
        )

    # Check dataset size
    if len(df) < 8:
        raise ValueError(
            "At least 8 records are needed."
        )

    if df[TARGET_COLUMN].value_counts().min() < 2:
        raise ValueError(
            "Both categories need at least two records."
        )

    # Separate inputs and answers
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Split before preprocessing and training
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # Prepare numerical and categorical information
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numbers",
                StandardScaler(),
                NUMERIC_COLUMNS
            ),
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS
            )
        ]
    )

    # Create the AI model
    model = Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    # Train using training records
    model.fit(X_train, y_train)

    # Test on unseen records
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    report = classification_report(
        y_test,
        predictions,
        labels=["No", "Yes"],
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["No", "Yes"]
    )

    # Train final model using all saved records
    final_model = Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    final_model.fit(X, y)

    # Calculate group medians for explanations
    yes_records = df[df[TARGET_COLUMN] == "Yes"]
    no_records = df[df[TARGET_COLUMN] == "No"]

    yes_medians = yes_records[NUMERIC_COLUMNS].median()
    no_medians = no_records[NUMERIC_COLUMNS].median()

    feature_ranges = (
        df[NUMERIC_COLUMNS].max()
        - df[NUMERIC_COLUMNS].min()
    ).replace(0, 1)

    return {
        "model": final_model,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "report": report,
        "matrix": matrix,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "total_rows": len(df),
        "equipment_types": sorted(
            df["equipment_type"].unique().tolist()
        ),
        "class_counts": df[TARGET_COLUMN].value_counts().to_dict(),
        "yes_medians": yes_medians,
        "no_medians": no_medians,
        "feature_ranges": feature_ranges
    }

# -----------------------------
# Load the saved dataset
# -----------------------------

if not CSV_PATH.exists():

    st.error(
        "Cannot find data.csv. Please save it in the "
        "same folder as app.py."
    )

    st.stop()

try:

    csv_contents = CSV_PATH.read_text(encoding="utf-8")

    results = train_model(csv_contents)

except Exception as error:

    st.error(f"Dataset or training error: {error}")

    st.stop()


# -----------------------------
# Equipment dashboard
# -----------------------------

st.divider()

st.header("📊 Equipment Overview")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Total Records",
        results["total_rows"]
    )

with col2:

    st.metric(
        "Maintenance Yes",
        results["class_counts"].get("Yes", 0)
    )

with col3:

    st.metric(
        "Maintenance No",
        results["class_counts"].get("No", 0)
    )

st.caption(
    "All records shown are fictional classroom practice data."
)


# -----------------------------
# AI model evaluation
# -----------------------------

st.divider()

st.header("🧠 AI Model Performance")

st.write(
    "These results show how the AI performed when tested "
    "on equipment records it did not use during training."
)

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Test Accuracy",
        f"{results['accuracy'] * 100:.1f}%"
    )

with col2:

    st.metric(
        "Balanced Accuracy",
        f"{results['balanced_accuracy'] * 100:.1f}%"
    )

st.caption(
    f"Training records: {results['train_size']} | "
    f"Testing records: {results['test_size']}"
)


# -----------------------------
# Confusion matrix
# -----------------------------

st.subheader("Confusion Matrix")

confusion_df = pd.DataFrame(
    results["matrix"],
    index=["Actual No", "Actual Yes"],
    columns=["Predicted No", "Predicted Yes"]
)

st.dataframe(
    confusion_df,
    use_container_width=True
)


# -----------------------------
# Classification report
# -----------------------------

st.subheader("Classification Report")

report = results["report"]

report_df = pd.DataFrame({
    "Category": ["No", "Yes"],

    "Precision": [
        report["No"]["precision"],
        report["Yes"]["precision"]
    ],

    "Recall": [
        report["No"]["recall"],
        report["Yes"]["recall"]
    ],

    "F1 Score": [
        report["No"]["f1-score"],
        report["Yes"]["f1-score"]
    ]
})

st.dataframe(
    report_df.round(2),
    hide_index=True,
    use_container_width=True
)


# -----------------------------
# Equipment input section
# -----------------------------

st.divider()

st.header("🔧 Check Equipment")

st.write(
    "Enter equipment information below. The AI will "
    "analyze the readings and predict whether the "
    "equipment may need maintenance."
)

st.caption(
    "Example values are provided to help you try the application. "
    "You can change them to test different situations."
)

with st.form("equipment_form"):

    st.subheader("Equipment Information")

    equipment_type = st.selectbox(
        "Equipment type",
        options=results["equipment_types"]
    )

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Equipment age (years)",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=1.0
        )

        hours = st.number_input(
            "Hours since last service",
            min_value=0.0,
            max_value=100000.0,
            value=760.0,
            step=10.0
        )

        days = st.number_input(
            "Days since last service",
            min_value=0,
            max_value=36500,
            value=130,
            step=1
        )

        daily_use = st.number_input(
            "Average daily use (hours)",
            min_value=0.0,
            max_value=24.0,
            value=12.0,
            step=0.5
        )

    with col2:

        temperature = st.number_input(
            "Operating temperature (°C)",
            min_value=0.0,
            max_value=100.0,
            value=42.0,
            step=0.1
        )

        vibration = st.number_input(
            "Vibration (mm/s)",
            min_value=0.0,
            max_value=20.0,
            value=3.5,
            step=0.1
        )

        errors = st.number_input(
            "Error events in last 30 days",
            min_value=0,
            max_value=1000,
            value=3,
            step=1
        )

        downtime = st.number_input(
            "Downtime in last 30 days (hours)",
            min_value=0.0,
            max_value=720.0,
            value=4.0,
            step=0.5
        )

    submitted = st.form_submit_button(
        "🔍 Analyze Equipment",
        use_container_width=True
    )


# -----------------------------
# Make an AI prediction
# -----------------------------

if submitted:

    try:

        # Create equipment record
        new_equipment = pd.DataFrame([{
            "equipment_type": equipment_type,
            "equipment_age_years": age,
            "hours_since_service": hours,
            "days_since_service": days,
            "average_daily_use": daily_use,
            "temperature_c": temperature,
            "vibration_mm_s": vibration,
            "error_events_30d": errors,
            "downtime_hours_30d": downtime
        }])

        # Predict maintenance need
        prediction = results["model"].predict(
            new_equipment[FEATURE_COLUMNS]
        )[0]

        st.divider()

        st.header("🎯 AI Prediction")

        if prediction == "Yes":

            st.warning(
                "⚠️ Possible maintenance attention needed"
            )

            st.subheader("Prediction: YES")

            st.write(
                "The AI found patterns similar to equipment "
                "records labeled as needing maintenance."
            )

        else:

            st.success(
                "✅ No maintenance need predicted by the model"
            )

            st.subheader("Prediction: NO")

            st.write(
                "The AI found patterns similar to equipment "
                "records labeled as not needing maintenance."
            )

        # -----------------------------
        # Simple equipment explanation
        # -----------------------------

        st.subheader("🔎 Why might maintenance be needed?")

        st.write(
            "Here are some equipment readings worth checking. "
            "These explanations describe possible concerns, "
            "not confirmed problems."
        )

        concerns = []

        # Compare readings with the dataset patterns
        for column in NUMERIC_COLUMNS:

            entered = float(new_equipment.iloc[0][column])

            yes_median = float(
                results["yes_medians"][column]
            )

            no_median = float(
                results["no_medians"][column]
            )

            scale = float(
                results["feature_ranges"][column]
            )

            yes_distance = abs(
                entered - yes_median
            ) / scale

            no_distance = abs(
                entered - no_median
            ) / scale

            if yes_distance < no_distance:
                concerns.append(column)

        # Simple explanations for readings
        explanations = {
            "temperature_c": (
                "High temperature",
                "A higher temperature may indicate overheating "
                "or a cooling issue. The equipment temperature "
                "should be checked."
            ),

            "vibration_mm_s": (
                "High vibration",
                "Unusual vibration can sometimes be associated "
                "with loose parts, imbalance, or mechanical wear. "
                "The equipment should be inspected."
            ),

            "error_events_30d": (
                "Repeated error events",
                "Repeated errors may indicate a problem with "
                "the equipment or its sensors. Review the error "
                "history to find out what is happening."
            ),

            "downtime_hours_30d": (
                "Frequent downtime",
                "Frequent downtime may mean the equipment has "
                "been experiencing interruptions. Check the "
                "maintenance and service history."
            ),

            "hours_since_service": (
                "Long time since last service",
                "The equipment has accumulated operating hours "
                "since its last service. Review its recommended "
                "maintenance schedule."
            ),

            "days_since_service": (
                "Long time since last service",
                "A long period has passed since the last service. "
                "Check whether scheduled maintenance is due."
            ),

            "equipment_age_years": (
                "Older equipment",
                "Older equipment may experience more wear over "
                "time. Review its condition and maintenance history."
            ),

            "average_daily_use": (
                "Heavy daily use",
                "Frequent use can increase wear over time. "
                "Review the equipment's usage and service schedule."
            )
        }

        if prediction == "Yes":

            shown = 0

            for column in concerns:

                if column in explanations:

                    title, explanation = explanations[column]

                    value = new_equipment.iloc[0][column]

                    st.markdown(
                        f"""
                        <div style="
                            background-color:#1C2B43;
                            border-left:4px solid #E8A64C;
                            padding:15px;
                            border-radius:9px;
                            margin-bottom:12px;
                        ">
                            <h4 style="color:#FFFFFF; margin:0;">
                                ⚠️ {title}
                            </h4>
                            <p style="color:#55D6D0; margin:6px 0;">
                                Your reading: {value}
                            </p>
                            <p style="color:#D5E1EF; margin:0;">
                                {explanation}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    shown += 1

            if shown == 0:

                st.write(
                    "The model predicted Yes, but none of the "
                    "individual numeric readings was closer to "
                    "the Yes-group median. The model considers "
                    "all the inputs together, including equipment type."
                )

            st.subheader("🔧 What should happen next?")

            st.write(
                "A qualified technician should inspect the "
                "equipment, review its error history, and check "
                "whether maintenance is due."
            )

        else:

            st.success(
                "The AI did not identify a pattern associated "
                "with maintenance in its training records."
            )

            st.write(
                "The readings are more similar overall to "
                "equipment records labeled No."
            )

            st.subheader("🔧 What should happen next?")

            st.write(
                "Continue following the manufacturer's "
                "maintenance schedule and check the equipment "
                "regularly. A No prediction does not guarantee "
                "that the equipment is safe."
            )

        st.info(
            "Important: These explanations are based on "
            "comparisons with your classroom dataset. They "
            "suggest what to investigate, not what is definitely "
            "broken."
        )

    except Exception as error:

        st.error(f"Prediction error: {error}")


# -----------------------------
# How it works
# -----------------------------

st.divider()

with st.expander("💡 How EquipmentAlert AI Works"):

    st.write("""
    1. The application loads your saved equipment dataset.
    2. Pandas organizes the equipment information.
    3. Logistic Regression learns patterns from the records.
    4. You enter information about a piece of equipment.
    5. The AI predicts whether maintenance may be needed.
    6. The application compares your readings with previous
       records and explains possible maintenance concerns.
    7. It suggests what a technician should check next.
    """)

    st.write(
        "Python runs the program, pandas organizes the data, "
        "scikit-learn trains the AI, and Streamlit creates "
        "the dashboard."
    )


# -----------------------------
# Limitations
# -----------------------------

with st.expander("⚠️ Limitations"):

    st.write("""
    - The dataset contains only 24 synthetic records.
    - The equipment measurements are fictional.
    - The dataset is not verified medical equipment data.
    - Only 6 records are used for held-out testing.
    - The model has a limited number of examples.
    - The explanations suggest possible concerns, not
      confirmed mechanical faults.
    - The model cannot guarantee equipment safety.
    - This application is not approved for real hospital use.
    """)

    st.write(
        "Equipment information entered into this prototype "
        "is processed locally. The application does not send "
        "user inputs to external AI services."
    )


# -----------------------------
# Footer
# -----------------------------

st.divider()

st.caption(
    "EquipmentAlert AI | Medical Technology AI Portfolio | "
    "Synthetic Classroom Dataset"
)
