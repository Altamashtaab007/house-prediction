import streamlit as st
import pandas as pd
import joblib

# ------------------ Page Config ------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# ------------------ Load Model (Pipeline) ------------------
@st.cache_resource
def load_model():
    return joblib.load("lr (1).pkl")   # <-- use the pipeline model saved from notebook

model = load_model()

# ------------------ Title ------------------
st.title("🏠 House Price Prediction")
st.write("Fill the house details below to predict the price")
st.markdown("---")

# ------------------ Input Fields ------------------
area = st.number_input("Area (in sq.ft)", min_value=500, max_value=10000, value=3000)

bedrooms = st.selectbox("Number of Bedrooms", [1, 2, 3, 4, 5])
bathrooms = st.selectbox("Number of Bathrooms", [1, 2, 3, 4])
stories = st.selectbox("Number of Stories", [1, 2, 3, 4])

mainroad = st.selectbox("Main Road Access", ["yes", "no"])
guestroom = st.selectbox("Guest Room Available", ["yes", "no"])
basement = st.selectbox("Basement Available", ["yes", "no"])
hotwaterheating = st.selectbox("Hot Water Heating", ["yes", "no"])
airconditioning = st.selectbox("Air Conditioning", ["yes", "no"])

parking = st.selectbox("Parking Spaces", [0, 1, 2, 3])
prefarea = st.selectbox("Preferred Area", ["yes", "no"])

furnishingstatus = st.selectbox(
    "Furnishing Status",
    ["furnished", "semi-furnished", "unfurnished"]
)

st.markdown("---")

# ------------------ Prediction Button ------------------
if st.button("🔮 Predict House Price"):

    # ✅ IMPORTANT: Input must match dataset columns exactly
    input_data = pd.DataFrame([{
        "area": float(area),
        "bedrooms": int(bedrooms),
        "bathrooms": int(bathrooms),
        "stories": int(stories),
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "parking": int(parking),
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus
    }])

    try:
        prediction = model.predict(input_data)[0]
        st.success(f"💰 Estimated House Price: ₹ {prediction:,.2f}")
        st.balloons()

    except Exception as e:
        st.error("❌ Prediction failed due to column/type mismatch.")
        st.write("### Debug Info:")
        st.write(input_data)
        st.write(input_data.dtypes)
        st.error(e)

# ------------------ Footer ------------------
st.markdown("---")
st.caption("✅ House Price Prediction using sklearn Pipeline | Streamlit App")
