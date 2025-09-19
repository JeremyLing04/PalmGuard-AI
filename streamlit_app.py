import streamlit as st

# Title of the apllication
st.title("🌴 Ganoderma Disease Detection (Plam_Oil)")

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
if st.button('Record Selected Tree'):
    st.write("Tree Recorded Successfully!")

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
