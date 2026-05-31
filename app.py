import streamlit as st
import numpy as np
import joblib

# ----------------------------------
# Page Config
# ----------------------------------
st.set_page_config(
    page_title="Life Expectancy Predictor",
    page_icon="🌍",
    layout="wide"
)

# ----------------------------------
# Load Model
# ----------------------------------
model = joblib.load("final_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# ----------------------------------
# Custom Styling
# ----------------------------------
st.markdown("""
<style>
.main {
    background-color: #f8f9fa;
}

.title {
    text-align:center;
    font-size:40px;
    font-weight:bold;
    color:#1f77b4;
}

.subtitle {
    text-align:center;
    font-size:18px;
    color:gray;
}

.prediction-box {
    padding:20px;
    border-radius:15px;
    background-color:#e8f4ff;
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------
# Header
# ----------------------------------
st.markdown('<p class="title">🌍 Life Expectancy Prediction App</p>',
            unsafe_allow_html=True)

st.markdown(
    '<p class="subtitle">Predict Life Expectancy using Machine Learning (Random Forest)</p>',
    unsafe_allow_html=True
)

st.divider()

# ----------------------------------
# Sidebar
# ----------------------------------
st.sidebar.header("Enter Health & Economic Indicators")

year = st.sidebar.slider("Year", 2000, 2025, 2015)

status = st.sidebar.selectbox(
    "Status",
    ["Developed", "Developing"]
)

status_encoded = label_encoder.transform([status])[0]

adult_mortality = st.sidebar.number_input(
    "Adult Mortality",
    value=200.0
)

infant_deaths = st.sidebar.number_input(
    "Infant Deaths",
    value=50.0
)

alcohol = st.sidebar.number_input(
    "Alcohol Consumption",
    value=5.0
)

percentage_expenditure = st.sidebar.number_input(
    "Percentage Expenditure",
    value=100.0
)

hepatitis_b = st.sidebar.number_input(
    "Hepatitis B",
    value=80.0
)

measles = st.sidebar.number_input(
    "Measles Cases",
    value=100.0
)

bmi = st.sidebar.number_input(
    "BMI",
    value=25.0
)

under_five_deaths = st.sidebar.number_input(
    "Under-Five Deaths",
    value=50.0
)

polio = st.sidebar.number_input(
    "Polio Immunization",
    value=80.0
)

total_expenditure = st.sidebar.number_input(
    "Total Expenditure",
    value=5.0
)

diphtheria = st.sidebar.number_input(
    "Diphtheria Immunization",
    value=80.0
)

hiv_aids = st.sidebar.number_input(
    "HIV/AIDS",
    value=1.0
)

gdp = st.sidebar.number_input(
    "GDP",
    value=5000.0
)

population = st.sidebar.number_input(
    "Population",
    value=1000000.0
)

thinness_1_19 = st.sidebar.number_input(
    "Thinness 1-19 Years",
    value=5.0
)

thinness_5_9 = st.sidebar.number_input(
    "Thinness 5-9 Years",
    value=5.0
)

income_comp = st.sidebar.number_input(
    "Income Composition of Resources",
    min_value=0.0,
    max_value=1.0,
    value=0.5
)

schooling = st.sidebar.number_input(
    "Schooling",
    value=12.0
)

# ----------------------------------
# Feature Array
# ----------------------------------
features = np.array([[
    year,
    status_encoded,
    adult_mortality,
    infant_deaths,
    alcohol,
    percentage_expenditure,
    hepatitis_b,
    measles,
    bmi,
    under_five_deaths,
    polio,
    total_expenditure,
    diphtheria,
    hiv_aids,
    gdp,
    population,
    thinness_1_19,
    thinness_5_9,
    income_comp,
    schooling
]])

# ----------------------------------
# Prediction
# ----------------------------------
if st.button("🔮 Predict Life Expectancy", use_container_width=True):

    prediction = model.predict(features)[0]

    st.success("Prediction Completed!")

    st.metric(
        label="Predicted Life Expectancy",
        value=f"{prediction:.2f} Years"
    )

    if prediction < 55:
        st.error("Low Life Expectancy")
    elif prediction < 70:
        st.warning("Average Life Expectancy")
    else:
        st.success("High Life Expectancy")

    st.info(
        f"Estimated life expectancy is approximately "
        f"{prediction:.2f} years."
    )

# ----------------------------------
# Footer
# ----------------------------------
st.divider()

st.caption(
    "Built using Streamlit, Scikit-Learn and Random Forest Regression"
)

