import string
from sklearn import cluster
import streamlit as st
import pandas as pd
import numpy as np
import joblib 

#Loading model
model= joblib.load('AGENCY_PERFORMANCE (3).pkl')

#Page set up
st.set_page_config(
      page_title='Agents Performance Prediction',
      page_icon='📊',
      layout='centered',
      initial_sidebar_state='auto'
)
#Streamlit App
st.title('Agents Performance Prediction')

st.write('Please enter the agent details below:')
with st.form("prediction_form"):
      st.subheader("Agency Information")
      AGENCY_ID = st.selectbox('Agency ID', options=[3,11,12,14,16,32,36,37,46,61,84,87,93,96,99,102])
      STAT_PROFILE_DATE_YEAR = st.slider("Profile Year", 2005, 2015, 2010)
      RETENTION_RATIO = st.slider("Retention Ratio", -1.0, 1.0, 0.65)
      LOSS_RATIO = st.slider("Loss Ratio", -1.0, 1.0, 0.40)
      LOSS_RATIO_3YR = st.slider("3-Year Loss Ratio", -1.0, 1.0, 0.30)
      GROWTH_RATE_3YR = st.slider("3-Year Growth Rate", -1.0, 1.5, 0.10)
            
      
      submitted = st.form_submit_button("Predict Performance")

if submitted:
      input_df = pd.DataFrame({
            "AGENCY_ID": [int(AGENCY_ID)],
            "STAT_PROFILE_DATE_YEAR": [int(STAT_PROFILE_DATE_YEAR)],
            "RETENTION_RATIO": [float(RETENTION_RATIO)],
            "LOSS_RATIO": [float(LOSS_RATIO)],
            "LOSS_RATIO_3YR": [float(LOSS_RATIO_3YR)],
            "GROWTH_RATE_3YR": [float(GROWTH_RATE_3YR)]
      })
      input_df=input_df.apply(pd.to_numeric, errors = 'raise')
try:
      prediction = model.predict(input_df)[0]
      probability = model.predict_proba(input_df).max() if hasattr(model, "predict_proba") else None

      st.subheader('Prediction Result')
      if isinstance(prediction, str):
            label = prediction.strip().lower()    
            if label in ["high", "high performer"]:
                  st.success(f"The agent is a High Performer ✅"+ (f" (Confidence: {probability:.2%})" if probability else "")
                )

            elif label in ["medium", "average", "medium performer"]:
                  st.warning(f"The agent is a Medium Performer ⚠️"+ (f" (Confidence: {probability:.2%})" if probability else "")
                )
            
            else:
                  st.error(f"The agent is a Low Performer ❌"+ (f" (Confidence: {probability:.2%})" if probability else "")
                )
      else:
            prediction = float(prediction)
            
            if prediction >= 0.7:
                  st.success(f"The agent is a High Performer ✅ ({prediction:.2f})")
            elif 0.5 <= prediction < 0.7:
                  st.warning(f"The agent is a Medium Performer ⚠️ ({prediction:.2f})")
            else:
                  st.error(f"The agent is a Low Performer ❌ ({prediction:.2f})")
         
except Exception as e:
      st.error("Prediction failed. Please check model compatibility.")
      st.exception(e)
