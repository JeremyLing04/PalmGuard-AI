import streamlit as st
import airsim
import cv2
import numpy as np
from ultralytics import YOLO
import time
from PIL import Image, ImageDraw
import time
import random
import panda as pd

client = airsim.MultirotorClient()
client.confirmConnection()
client.enableApiControl(True)
client.armDisarm(True)

if 'table_data' not in st.sessioon_state:
    st.session_state.table_data = []

model = YOLO(r"C:\Users\User\Oil Palm Disease Detection\runs\detect\oilpalm-model-m-rd-b-8-e-3003-finetuned-unfrozen3\weights\best.pt")

def get_image_and_gps():
    try:
        raw_image = client.simGetImage("0", airsim.ImageType.Scene)
        if raw_image is None:
            return None, None

        img1d = np.frombuffer(raw_image, dtype=np.uint8)
        img = cv2.imdecode(img1d, cv2.IMREAD_COLOR)

        gps = client.getGpsData().gnss.geo_point
        gps_info={
            "lat": gps.latitude,
            "lon": gps.longitude,
            "alt": gps.altitude
        }

        return img, gps_info
    except:
        return None, None

def detect(img):
    results = model.predict(source=img, conf=0.25, save=False, stream=False)
    boxes=results[0].boxes
    annotated_img = results[0].plot()
    return annotated_img, boxes

def save_to_csv(data):
    df=pd.DataFrame(data, columns=['ID', 'Latitude', 'Longtitude', 'Confidence', 'Timestamp'])
    df.to_csv("infected_plants.csv", index=False)
        
# Title of the apllication
st.set_page_config(layout="wide")
st.title("🌴 Oil Palm Ganoderma Disease Detection System")


# Left column (for Infection Rate and Image)
col1, col2 = st.columns([2, 1])

with col1:
     # Display Infection Rate
    st.subheader("Infection Rate:")
    st.markdown("<h2 style='color:red;'>XX%</h2>", unsafe_allow_html=True)

    # Add the image placeholder
    st.image('https://via.placeholder.com/300x300', caption="Infected Tree Image")

with col2:
    # Display number of suspected infected trees
    st.subheader("Suspected Infected Trees:")
    st.markdown("<h2 style='color:blue;'>XX</h2>", unsafe_allow_html=True)

    # Display current drone position
    st.subheader("Current Drone Position:")
    st.write("X°XX'XX.X\"N X°XX'XX.X\"E")

# Button to record tree data
if st.button('Export'):
    save_to_csv(tabel_data)
    st.write("CSV Saved Successfully!")

# Table of suspected trees with Latitude, Longitude, Infection Score, and Timestamp
st.subheader("Suspected Infected Trees Data")

# Sample data for the table
data = [
    ['1', 'X°XX XX.X\"N', 'X°XX XX.X\"E', 'XX%', 'XXXX-XX-XX XX:XX:XX'],
    ['2', 'X°XX XX.X\"N', 'X°XX XX.X\"E', 'XX%', 'XXXX-XX-XX XX:XX:XX']
]

# Display the data in a table format
st.table(data)

# Centered Export button using custom CSS
st.markdown("""
    <style>
        .center-button {
            display: flex;
            justify-content: center;
            margin-top: 20px;
        }
    </style>
    <div class="center-button">
        <button class="stButton" type="button">Export</button>
    </div>
""", unsafe_allow_html=True)