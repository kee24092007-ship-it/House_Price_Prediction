import streamlit as st
import pandas as pd
import joblib


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load("house_price_model.pkl")


model = load_model()


# ============================================================
# HEADER
# ============================================================

st.title("🏠 House Price Prediction System")

st.write(
    "Predict the estimated price of a house "
    "using Machine Learning and Linear Regression."
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("🏡 Enter House Details")


# Bedrooms

bedrooms = st.sidebar.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=10,
    value=3,
    step=1
)


# Bathrooms

bathrooms = st.sidebar.number_input(
    "Number of Bathrooms",
    min_value=0.5,
    max_value=10.0,
    value=2.0,
    step=0.5
)


# Living Area

sqft_living = st.sidebar.number_input(
    "Living Area (sqft)",
    min_value=300,
    max_value=15000,
    value=1800,
    step=50
)


# Lot Area

sqft_lot = st.sidebar.number_input(
    "Lot Area (sqft)",
    min_value=500,
    max_value=200000,
    value=5000,
    step=100
)


# Floors

floors = st.sidebar.number_input(
    "Number of Floors",
    min_value=1.0,
    max_value=4.0,
    value=1.0,
    step=0.5
)


# Waterfront

waterfront = st.sidebar.selectbox(
    "Waterfront Property",
    options=[0, 1],
    format_func=lambda x:
        "Yes" if x == 1 else "No"
)


# View

view = st.sidebar.slider(
    "View Rating",
    min_value=0,
    max_value=4,
    value=0
)


# Condition

condition = st.sidebar.slider(
    "House Condition",
    min_value=1,
    max_value=5,
    value=3
)


# Above Ground Area

sqft_above = st.sidebar.number_input(
    "Above Ground Area (sqft)",
    min_value=300,
    max_value=12000,
    value=1800,
    step=50
)


# Basement

sqft_basement = st.sidebar.number_input(
    "Basement Area (sqft)",
    min_value=0,
    max_value=5000,
    value=0,
    step=50
)


# Year Built

yr_built = st.sidebar.number_input(
    "Year Built",
    min_value=1800,
    max_value=2026,
    value=2000,
    step=1
)


# Year Renovated

yr_renovated = st.sidebar.number_input(
    "Year Renovated",
    min_value=0,
    max_value=2026,
    value=0,
    step=1
)


# City

city = st.sidebar.text_input(
    "City",
    value="Seattle"
)


# State ZIP

statezip = st.sidebar.text_input(
    "State / ZIP",
    value="WA 98101"
)


# ============================================================
# INPUT DATAFRAME
# ============================================================

input_data = pd.DataFrame({

    "bedrooms": [bedrooms],

    "bathrooms": [bathrooms],

    "sqft_living": [sqft_living],

    "sqft_lot": [sqft_lot],

    "floors": [floors],

    "waterfront": [waterfront],

    "view": [view],

    "condition": [condition],

    "sqft_above": [sqft_above],

    "sqft_basement": [sqft_basement],

    "yr_built": [yr_built],

    "yr_renovated": [yr_renovated],

    "city": [city],

    "statezip": [statezip]
})


# ============================================================
# MAIN CONTENT
# ============================================================

col1, col2 = st.columns(2)


with col1:

    st.subheader("🏡 Property Information")

    st.dataframe(
        input_data,
        use_container_width=True
    )


with col2:

    st.subheader("🤖 Prediction")

    if st.button(
        "🔮 Predict House Price",
        use_container_width=True
    ):

        try:

            prediction = model.predict(
                input_data
            )[0]

            st.success(
                "Prediction Successful!"
            )

            st.metric(
                "Estimated House Price",
                f"${prediction:,.2f}"
            )

        except Exception as e:

            st.error(
                f"Prediction Error: {e}"
            )


# ============================================================
# INFORMATION SECTION
# ============================================================

st.divider()

st.subheader("📊 About This Project")

col1, col2, col3 = st.columns(3)


with col1:

    st.info(
        "**Algorithm**\n\n"
        "Linear Regression"
    )


with col2:

    st.info(
        "**Problem Type**\n\n"
        "Regression"
    )


with col3:

    st.info(
        "**Target**\n\n"
        "House Price"
    )


# ============================================================
# MODEL EXPLANATION
# ============================================================

with st.expander("🤖 How does the model work?"):

    st.write(
        """
        The Linear Regression model learns the relationship
        between house characteristics and their prices.

        The model uses features such as:

        • Number of bedrooms
        • Number of bathrooms
        • Living area
        • Lot area
        • Floors
        • Waterfront
        • View
        • Condition
        • Basement area
        • Year built
        • Renovation year
        • City
        • State/ZIP

        After learning from historical house data, the model
        predicts the price of a new house based on the values
        entered by the user.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "House Price Prediction System | "
    "Machine Learning Project | "
    "Linear Regression"
)
