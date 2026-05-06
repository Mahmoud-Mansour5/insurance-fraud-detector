import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings

warnings.filterwarnings('ignore')

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Insurance Fraud Detection", layout="wide", initial_sidebar_state="expanded")

# --- LOAD MODEL ASSETS ---
@st.cache_resource
def load_assets():
    # Load the trained Random Forest model
    model = joblib.load('fraud_model.pkl')
    # Load the dictionary of LabelEncoders for categorical features
    encoders = joblib.load('label_encoders.pkl')
    # Load the list of features selected during training
    features = joblib.load('selected_features.pkl')
    return model, encoders, features

try:
    rf_model, le_dict, selected_features = load_assets()
    assets_loaded = True
except Exception as e:
    st.error(f"Error loading model files: {e}")
    assets_loaded = False

# --- CUSTOM CSS STYLING ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.5em;
        color: #FF6B6B;
        text-align: center;
        font-weight: bold;
        margin-bottom: 1em;
    }
    .sub-header {
        font-size: 1.5em;
        color: #4ECDC4;
        margin-top: 1em;
        margin-bottom: 0.5em;
    }
    .prediction-box {
        padding: 25px;
        border-radius: 10px;
        margin: 20px 0;
        text-align: center;
    }
    .fraud-box {
        background-color: #FFE5E5;
        border: 2px solid #FF6B6B;
        color: #941B1B;
    }
    .safe-box {
        background-color: #E5F9F7;
        border: 2px solid #4ECDC4;
        color: #1B7A73;
    }
</style>
""", unsafe_allow_html=True)

# --- APP TITLE ---
st.markdown('<div class="main-header">🔍 Insurance Fraud Detection System</div>', unsafe_allow_html=True)

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("Navigation")
option = st.sidebar.radio("Go to:", ["Manual Entry Prediction", "Dataset Exploration"])

# --- OPTION 1: MANUAL ENTRY ---
if option == "Manual Entry Prediction":
    st.markdown('<div class="sub-header">📝 Enter Claim Details for Real-time Prediction</div>', unsafe_allow_html=True)
    
    # Form layout with 3 columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        month = st.selectbox("Accident Month", ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        week_of_month = st.slider("Week of Month", 1, 5, 1)
        day_of_week = st.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        make = st.selectbox("Vehicle Make", ["Honda", "Toyota", "Ford", "Mazda", "Chevrolet", "Pontiac", "Accura", "BMW", "Mercedes"])
        accident_area = st.selectbox("Accident Area", ["Urban", "Rural"])
        sex = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Widowed", "Divorced"])

    with col2:
        month_claimed = st.selectbox("Claim Month", ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        week_of_month_claimed = st.slider("Week of Month Claimed", 1, 5, 1)
        day_of_week_claimed = st.selectbox("Day of Week Claimed", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        fault = st.selectbox("Who is at Fault?", ["Policy Holder", "Third Party"])
        policy_type = st.selectbox("Policy Type", ["Sport - Liability", "Sport - Collision", "Sedan - Liability", "Sedan - Collision", "Utility - All Perils", "Sedan - All Perils"])
        vehicle_category = st.selectbox("Vehicle Category", ["Sport", "Sedan", "Utility"])
        vehicle_price = st.selectbox("Vehicle Price", ["20000 to 29000", "30000 to 39000", "40000 to 59000", "60000 to 69000", "more than 69000", "less than 20000"])

    with col3:
        age = st.number_input("Driver Age", 0, 100, 30)
        deductible = st.selectbox("Deductible Amount", [300, 400, 500, 700])
        driver_rating = st.slider("Driver Rating", 1, 4, 1)
        days_policy_accident = st.selectbox("Days: Policy to Accident", ["none", "1 to 7", "8 to 15", "15 to 30", "more than 30"])
        days_policy_claim = st.selectbox("Days: Policy to Claim", ["8 to 15", "15 to 30", "more than 30"])
        past_num_claims = st.selectbox("Past Number of Claims", ["none", "1", "2 to 4", "more than 4"])
        age_of_vehicle = st.selectbox("Vehicle Age", ["new", "2 years", "3 years", "4 years", "5 years", "6 years", "7 years", "more than 7"])

    # Additional row of inputs
    col4, col5, col6 = st.columns(3)
    with col4:
        age_holder = st.selectbox("Age of Policy Holder", ["16 to 17", "18 to 21", "21 to 25", "26 to 30", "31 to 35", "36 to 40", "41 to 50", "51 to 65", "over 65"])
        police_filed = st.selectbox("Police Report Filed?", ["Yes", "No"])
    with col5:
        witness = st.selectbox("Witness Present?", ["Yes", "No"])
        agent = st.selectbox("Agent Type", ["External", "Internal"])
    with col6:
        suppliments = st.selectbox("Number of Suppliments", ["none", "1 to 2", "3 to 5", "more than 5"])
        address_change = st.selectbox("Address Change History", ["no change", "1 year", "2 to 3 years", "4 to 8 years", "under 6 months"])
        num_cars = st.selectbox("Number of Cars Involved", ["1 vehicle", "2 vehicles", "3 to 4", "5 to 8", "more than 8"])
        year = st.number_input("Year of Incident", 1990, 2024, 1994)
        base_policy = st.selectbox("Base Policy", ["Liability", "Collision", "All Perils"])

    # Prediction Logic
    if st.button("🔮 Run Fraud Analysis", use_container_width=True):
        if assets_loaded:
            # Create a dictionary for the input data
            input_dict = {
                'Month': month, 'WeekOfMonth': week_of_month, 'DayOfWeek': day_of_week, 'Make': make,
                'AccidentArea': accident_area, 'DayOfWeekClaimed': day_of_week_claimed, 'MonthClaimed': month_claimed,
                'WeekOfMonthClaimed': week_of_month_claimed, 'Sex': sex, 'MaritalStatus': marital_status,
                'Age': age, 'Fault': fault, 'PolicyType': policy_type, 'VehicleCategory': vehicle_category,
                'VehiclePrice': vehicle_price, 'Deductible': deductible, 'DriverRating': driver_rating,
                'Days_Policy_Accident': days_policy_accident, 'Days_Policy_Claim': days_policy_claim,
                'PastNumberOfClaims': past_num_claims, 'AgeOfVehicle': age_of_vehicle, 'AgeOfPolicyHolder': age_holder,
                'PoliceReportFiled': police_filed, 'WitnessPresent': witness, 'AgentType': agent,
                'NumberOfSuppliments': suppliments, 'AddressChange_Claim': address_change, 'NumberOfCars': num_cars,
                'Year': year, 'BasePolicy': base_policy,'PolicyNumber': 0, 'RepNumber': 0     
            }
            
            # Convert to DataFrame
            input_df = pd.DataFrame([input_dict])
            
            # Apply LabelEncoding to categorical inputs
            for col, le in le_dict.items():
                if col in input_df.columns:
                    try:
                        input_df[col] = le.transform(input_df[col].astype(str))
                    except ValueError:
                        # Handle unseen categories by using the first class as a fallback
                        input_df[col] = 0

            # Filter only selected features used in training
            input_final = input_df[selected_features]
            
            # Prediction with custom threshold (0.3)
            fraud_probability = rf_model.predict_proba(input_final)[0, 1]
            threshold = 0.3
            is_fraud = fraud_probability >= threshold
            
            # Display results
            st.markdown("---")
            if is_fraud:
                st.markdown(f"""
                <div class="prediction-box fraud-box">
                    <h2>🚨 ALERT: POTENTIAL FRAUD</h2>
                    <p>Confidence Level: <b>{fraud_probability*100:.1f}%</b></p>
                    <p>Decision: Action Required - This claim exceeds the 30% risk threshold.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-box safe-box">
                    <h2>✅ NORMAL CLAIM</h2>
                    <p>Fraud Probability: <b>{fraud_probability*100:.1f}%</b></p>
                    <p>Decision: Low risk detected. Claim can proceed for standard processing.</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.error("Model assets not available. Prediction failed.")

# --- OPTION 2: DATASET EXPLORATION ---
elif option == "Dataset Exploration":
    st.markdown('<div class="sub-header">📊 Batch Testing from fraud_oracle.csv</div>', unsafe_allow_html=True)
    
    try:
        data = pd.read_csv('fraud_oracle.csv')
        
        # Display dataset statistics
        st.write(f"**Loaded Records:** {len(data)} rows")
        
        # Filter records by type
        filter_type = st.radio("Select cases to view:", ["Show All", "Fraud Cases Only", "Legitimate Cases Only"])
        
        if filter_type == "Fraud Cases Only":
            display_df = data[data['FraudFound_P'] == 1]
        elif filter_type == "Legitimate Cases Only":
            display_df = data[data['FraudFound_P'] == 0]
        else:
            display_df = data
            
        st.dataframe(display_df.head(50))
        
        st.markdown("---")
        st.markdown("#### 🎲 Random Test from Dataset")
        
        if st.button("Select Random Record & Predict"):
            # Select a random sample from the filtered dataframe
            sample = display_df.sample(1)
            actual_label = "FRAUD" if sample['FraudFound_P'].values[0] == 1 else "NORMAL"
            
            # Show original values
            st.write("**Record Details (Raw Data):**")
            st.write(sample)
            
            # Preprocess the sample for the model
            sample_proc = sample.copy()
            for col, le in le_dict.items():
                if col in sample_proc.columns:
                    sample_proc[col] = le.transform(sample_proc[col].astype(str))
            
            # Predict
            prob = rf_model.predict_proba(sample_proc[selected_features])[0, 1]
            pred_label = "FRAUD" if prob >= 0.3 else "NORMAL"
            
            # Show prediction vs reality
            c1, c2 = st.columns(2)
            c1.metric("Actual Label", actual_label)
            c2.metric("Model Prediction", f"{pred_label} ({prob*100:.1f}%)")
            
            if pred_label == actual_label:
                st.success("🎯 Correct Prediction!")
            else:
                st.warning("⚠️ Prediction Mismatch.")
                
    except FileNotFoundError:
        st.error("File 'fraud_oracle.csv' not found. Please place it in the application directory.")

# --- FOOTER ---
st.markdown("---")
st.markdown("<p style='text-align: center; color: #888;'>Insurance Fraud Detection App • Created with Streamlit & Random Forest</p>", unsafe_allow_html=True)