import json
import joblib
import pandas as pd
import streamlit as st
import sklearn.compose._column_transformer as _ct

# Compatibility patch for loading models saved with a different scikit-learn version
if not hasattr(_ct, '_RemainderColsList'):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

st.set_page_config(page_title='High-Income Customer Predictor', layout='centered')

# Columns to hide from the UI (IDs, personal info, and extra columns)
HIDDEN_COLS = {
    'Transaction_ID', 'Customer_ID', 'Phone', 'Zipcode',
    'Name', 'Email', 'Address',
    'Year', 'Month', 'Day', 'DayOfWeek', 'IsWeekend', 'Time',
    'City', 'State', 'Product_Brand', 'Product_Type', 'products',
    'Feedback', 'Order_Status', 'Shipping_Method', 'Ratings', 'Amount'
}

INT_COLS = {'Age', 'Total_Purchases'}

@st.cache_resource
def load_artifacts():
    model = joblib.load('high_income_pipeline.joblib')
    with open('feature_schema.json', encoding='utf-8') as f:
        schema = json.load(f)
    return model, schema

try:
    model, schema = load_artifacts()
except Exception as e:
    st.error(f'Could not load model files: {e}')
    st.stop()

st.title('E-commerce High-Income Customer Predictor')
st.caption(f"Model: {schema['model_name']} | Target: {schema['target']}")

user_input = {}
with st.form('prediction_form'):
    st.subheader('Customer and Transaction Details')
    left, right = st.columns(2)
    with left:
        st.markdown('**Numerical Features**')
        for feature in schema['input_numerical_features']:
            if feature in HIDDEN_COLS:
                user_input[feature] = 0.0
            elif feature in INT_COLS:
                user_input[feature] = st.number_input(feature, value=0, step=1)
            else:
                user_input[feature] = st.number_input(feature, value=0.0, step=1.0)
    with right:
        st.markdown('**Categorical Features**')
        for feature, options in schema['input_categorical_features'].items():
            if feature in HIDDEN_COLS:
                user_input[feature] = options[0] if options else 'Unknown'
            else:
                user_input[feature] = st.selectbox(feature, options if options else ['Unknown'])
    if schema['date_enabled']:
        user_date = st.date_input('Transaction Date')
    else:
        user_date = None
    submitted = st.form_submit_button('Predict Income Category')

if submitted:
    try:
        input_df = pd.DataFrame([user_input])
        if schema['date_enabled']:
            date_value = pd.to_datetime(user_date)
            input_df['Order_Year'] = date_value.year
            input_df['Order_Month'] = date_value.month
            input_df['Order_DayOfWeek'] = date_value.dayofweek
            input_df['Is_Weekend'] = int(date_value.dayofweek >= 5)
        if {'Total_Amount', 'Total_Purchases'}.issubset(input_df.columns):
            purchases = input_df['Total_Purchases'].replace(0, float('nan'))
            input_df['Amount_Per_Purchase'] = input_df['Total_Amount'] / purchases
        if {'Total_Amount', 'Age'}.issubset(input_df.columns):
            age = input_df['Age'].replace(0, float('nan'))
            input_df['Spend_Per_Age'] = input_df['Total_Amount'] / age

        probability = float(model.predict_proba(input_df)[0, 1])
        threshold = float(schema['threshold'])
        prediction = int(probability >= threshold)

        st.divider()
        st.metric('High-Income Probability', f'{probability * 100:.2f}%')
        st.caption(f'Classification threshold: {threshold:.3f}')
        if prediction == 1:
            st.success('Prediction: High Income')
        else:
            st.info('Prediction: Low / Medium Income')
        st.progress(probability)
    except Exception as e:
        st.error(f'Prediction error: {e}')
