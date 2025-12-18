import streamlit as st
import pandas as pd
from pathlib import Path
import shutil
import os
from train_model import predict

# --- CONFIGURATION ---
st.set_page_config(
    page_title="NT Kainos Prognozavimas",
    layout="centered"
)

BASE_DIR = Path(os.getcwd())
TEMP_IMG_DIR = BASE_DIR / "temp_upload_images"

# --- HELPER FUNCTIONS ---
@st.cache_data
def load_options():
    """
    Loads valid locations from the CSV.
    """
    csv_path = BASE_DIR / "properties.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, header=None)
        locations = sorted(df[1].unique().astype(str)) 
        return locations
    return []

def save_uploaded_images(uploaded_files):
    if TEMP_IMG_DIR.exists():
        shutil.rmtree(TEMP_IMG_DIR)
    TEMP_IMG_DIR.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    for uploaded_file in uploaded_files:
        file_path = TEMP_IMG_DIR / uploaded_file.name
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        saved_paths.append(file_path)
    return TEMP_IMG_DIR

# --- MAIN UI ---
st.title("Nekilnojamojo Turto Kainos Prognozavimas")
st.markdown("Įveskite turto informaciją ir įkelkite nuotraukas, kad gautumėte prognozuojamą kainą.")

# Load locations
locations_list = load_options()
if not locations_list:
    locations_list = ['Marbella, Costa del Sol', 'Estepona, Costa del Sol', 'Málaga, Costa del Sol']

# --- INPUT FORM ---
with st.form("property_form"):
    col1, col2 = st.columns(2)

    with col1:
        location = st.selectbox("Vieta", options=locations_list)
        
        property_types = ["Villa", "Apartment", "Townhouse", "Penthouse", "Plot"]
        property_type = st.selectbox("NT Tipas", options=property_types)
        
        bedrooms = st.number_input("Miegamieji", min_value=0, value=3, step=1)
        bathrooms = st.number_input("Vonios kambariai", min_value=0, value=2, step=1)

    with col2:
        indoor_surface = st.number_input("Vidaus plotas (kv. m)", min_value=10, value=150)
        outdoor_surface = st.number_input("Lauko plotas (kv. m)", min_value=0, value=50)
        
        available_features = [
            "Pool", "Sea View", "Garage", "Garden", "Terrace", 
            "Air Conditioning", "Fitted Wardrobes", "Lift", 
            "Private Terrace", "Satellite TV", "Gym", "Sauna"
        ]
        selected_features = st.multiselect("Ypatybės", options=available_features)

    st.subheader("Turto Nuotraukos")
    uploaded_files = st.file_uploader(
        "Įkelti nuotraukas (JPG, PNG)", 
        type=['jpg', 'jpeg', 'png', 'webp'], 
        accept_multiple_files=True
    )

    submit_button = st.form_submit_button("Prognozuoti kainą", type="primary")

# --- PREDICTION LOGIC ---
if submit_button:
    feature_string = "|".join(selected_features)
    
    input_data = {
        'location': location,
        'property_type': property_type,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'indoor_surface_sqm': indoor_surface,
        'outdoor_surface_sqm': outdoor_surface,
        'feature_list': feature_string
    }

    image_folder_path = None
    if uploaded_files:
        with st.spinner("Apdorojamos nuotraukos..."):
            image_folder_path = save_uploaded_images(uploaded_files)
            st.image(uploaded_files[:3], width=150, caption=[f"Nuotrauka {i+1}" for i in range(len(uploaded_files[:3]))])
    
    try:
        with st.spinner("DI skaičiuoja kainą..."):
            prediction = predict(input_data, image_folder=image_folder_path)
            price = prediction[0]

        st.success("Prognozė atlikta sėkmingai!")
        st.metric(label="Prognozuojama kaina", value=f"€{price:,.2f}")
        
        with st.expander("Peržiūrėti naudotus duomenis"):
            st.write("Modeliui perduoti duomenys:")
            st.json(input_data)
            if image_folder_path:
                st.write(f"Analizuota nuotraukų: {len(uploaded_files)}")

    except Exception as e:
        st.error(f"Įvyko klaida atliekant prognozę: {str(e)}")
        print(f"Error: {e}")