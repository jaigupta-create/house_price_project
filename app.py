import streamlit as st
import pandas as pd
import joblib

# Load the saved model pipeline
# This pipeline already contains the 'preprocessor' and 'regressor'
model = joblib.load('house_model.pkl')

st.set_page_config(page_title="House Price Predictor", page_icon="🏡")

st.title("🏡 House Price Prediction App")
st.markdown("Enter the property details to get an estimated market price.")

# We create two columns for a cleaner layout
col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 5)
    gr_liv_area = st.number_input("Living Area (sqft)", value=1500)
    year_built = st.number_input("Year Built", 1872, 2010, 2000)

with col2:
    garage_cars = st.selectbox("Garage Car Capacity", [0, 1, 2, 3, 4])
    
    neighborhood_options = ['CollgCr', 'Veenker', 'Crawfor', 'NoRidge', 'Mitchel', 'Somerst', 'NWAmes', 'OldTown', 'BrkSide', 'Sawyer', 'NridgHt', 'NAmes', 'SawyerW', 'IDOTRR', 'MeadowV', 'Edwards', 'Timber', 'Gilbert', 'StoneBr', 'ClearCr', 'NPkVill', 'Blmngtn', 'BrDale', 'SWISU', 'Blueste', 'Other']
    
    neighborhood = st.selectbox("Neighborhood", neighborhood_options)
    lot_area = st.number_input("Lot Area (sqft)", value=5000)

# Create a dictionary with the inputs
user_inputs = {
    'OverallQual': [overall_qual],
    'GrLivArea': [gr_liv_area],
    'YearBuilt': [year_built],
    'GarageCars': [garage_cars],
    'Neighborhood': [neighborhood],
    'LotArea': [lot_area]
}

# Create a DataFrame
input_df = pd.DataFrame(user_inputs)

# Use the features the model was trained on
all_features = model.feature_names_in_

# Add missing columns with default values
for col in all_features:
    if col not in input_df.columns:
        # Fill with 0 if numerical, 'None' if categorical
        input_df[col] = 0 if col not in ['Neighborhood', 'MSZoning', 'Exterior1st'] else 'None'

# Ensure the columns are in the exact same order as training
input_df = input_df[all_features]

if st.button("Calculate Estimated Price"):
    # Perform the prediction
    prediction = model.predict(input_df)
    
    # Show result
    st.success(f"### Estimated Sale Price: ${prediction[0]:,.2f}")
    
    st.info("This prediction is based on the Random Forest model trained for your college project.")