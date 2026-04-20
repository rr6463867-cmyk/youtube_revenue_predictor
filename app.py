import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.title("YouTube Revenue Predictor")
st.write("Enter video details:")

# Inputs
views = st.number_input("Views", min_value=0)
likes = st.number_input("Likes", min_value=0)
comments = st.number_input("Comments", min_value=0)
watch_time = st.number_input("Watch Time (minutes)", min_value=0)
video_length = st.number_input("Video Length (minutes)", min_value=0)
subscribers = st.number_input("Subscribers", min_value=0)

# Feature engineering
watch_time_ratio = watch_time / video_length if video_length != 0 else 0

if st.button("Predict Revenue"):
    
    # Create full 20-feature input
    input_data = np.zeros(20)

    # Fill known features (based on your column order)
    input_data[0] = views
    input_data[1] = likes
    input_data[2] = comments
    input_data[3] = watch_time
    input_data[4] = video_length
    input_data[5] = subscribers
    input_data[6] = watch_time_ratio

    # Convert to 2D
    input_data = input_data.reshape(1, -1)

    prediction = model.predict(input_data)

    st.success(f"Estimated Revenue: ${prediction[0]:.2f}")