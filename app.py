import json, sqlite3
import base64
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from gtts import gTTS
from PIL import Image

st.set_page_config(page_title="KrishiNetra", page_icon="🌿")

@st.cache_resource
def load_all():
    model = tf.keras.models.load_model("krishinetra.keras")
    names = json.load(open("classes.json"))
    return model, names

model, class_names = load_all()

db = sqlite3.connect("scans.db", check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS scans "
           "(time TEXT, disease TEXT, confidence REAL, district TEXT)")

ADVICE = [
    ("healthy", {
        "en": "The leaf looks healthy. Continue regular care and keep monitoring.",
        "ta": "இலை ஆரோக்கியமாக உள்ளது. வழக்கமான பராமரிப்பைத் தொடருங்கள்.",
        "hi": "पत्ती स्वस्थ है। नियमित देखभाल जारी रखें।"}),
    ("blight", {
        "en": "Remove infected leaves, avoid watering from above, and consult your agri officer for the right fungicide.",
        "ta": "நோயுற்ற இலைகளை அகற்றுங்கள், மேலிருந்து நீர் பாய்ச்சுவதைத் தவிர்க்கவும், சரியான பூஞ்சைக்கொல்லிக்கு வேளாண் அலுவலரை அணுகவும்.",
        "hi": "संक्रमित पत्तियां हटाएं, ऊपर से पानी देने से बचें और सही फफूंदनाशक के लिए कृषि अधिकारी से सलाह लें।"}),
    ("bacterial", {
        "en": "Remove affected leaves, avoid working in wet fields, use disease-free seeds, and consult your agri officer.",
        "ta": "பாதிக்கப்பட்ட இலைகளை அகற்றுங்கள், ஈரமான வயலில் வேலை செய்வதைத் தவிர்க்கவும், நோயற்ற விதைகளைப் பயன்படுத்தவும், வேளாண் அலுவலரை அணுகவும்.",
        "hi": "प्रभावित पत्तियां हटाएं, गीले खेत में काम करने से बचें, रोगमुक्त बीज उपयोग करें और कृषि अधिकारी से सलाह लें।"}),
    ("virus", {
        "en": "Viral diseases have no cure. Remove and destroy infected plants, control insects like whiteflies, and consult your agri officer.",
        "ta": "வைரஸ் நோய்க்கு மருந்து இல்லை. பாதிக்கப்பட்ட செடிகளை அகற்றி அழிக்கவும், வெள்ளை ஈ போன்ற பூச்சிகளைக் கட்டுப்படுத்தவும், வேளாண் அலுவலரை அணுகவும்.",
        "hi": "वायरस रोग का इलाज नहीं है। संक्रमित पौधे हटाकर नष्ट करें, सफेद मक्खी जैसे कीटों को नियंत्रित करें और कृषि अधिकारी से सलाह लें।"}),
]
DEFAULT = {
    "en": "Disease detected. Isolate affected plants, remove badly infected leaves, and consult your local agri officer for treatment.",
    "ta": "நோய் கண்டறியப்பட்டது. பாதிக்கப்பட்ட செடிகளைத் தனிமைப்படுத்தி, மிகவும் பாதிக்கப்பட்ட இலைகளை அகற்றி, சிகிச்சைக்கு வேளாண் அலுவலரை அணுகவும்.",
    "hi": "रोग पाया गया है। प्रभावित पौधों को अलग करें, ज्यादा संक्रमित पत्तियां हटाएं और उपचार के लिए कृषि अधिकारी से सलाह लें।"}

def get_advice(name, lang):
    low = name.lower()
    for key, texts in ADVICE:
        if key in low:
            return texts[lang]
    return DEFAULT[lang]

st.title("🌿 KrishiNetra")
st.caption("AI crop doctor for small farmers")

tab1, tab2 = st.tabs(["Scan a leaf", "Outbreak dashboard"])
DISTRICTS = [
    "Ariyalur", "Chengalpattu", "Chennai", "Coimbatore", "Cuddalore",
    "Dharmapuri", "Dindigul", "Erode", "Kallakurichi", "Kanchipuram",
    "Kanyakumari", "Karur", "Krishnagiri", "Madurai", "Mayiladuthurai",
    "Nagapattinam", "Namakkal", "Nilgiris", "Perambalur", "Puducherry",
    "Pudukkottai", "Ramanathapuram", "Ranipet", "Salem", "Sivaganga",
    "Tenkasi", "Thanjavur", "Theni", "Thoothukudi", "Tiruchirappalli",
    "Tirunelveli", "Tirupathur", "Tiruppur", "Tiruvallur", "Tiruvannamalai",
    "Tiruvarur", "Vellore", "Viluppuram", "Virudhunagar", "Other",
]
with tab1:
    lang_label = st.radio("Language", ["English", "தமிழ்", "हिन्दी"], horizontal=True)
    lang = {"English": "en", "தமிழ்": "ta", "हिन्दी": "hi"}[lang_label]
    district = st.selectbox("District", DISTRICTS, index=DISTRICTS.index("Chennai"))
    input_mode = st.radio("Photo source", ["Upload photo", "Use camera"], horizontal=True)
    if input_mode == "Use camera":
        file = st.camera_input("Take a clear photo of one leaf")
    else:
        file = st.file_uploader("Upload a clear photo of one leaf", type=["jpg", "jpeg", "png", "webp"])

    if file:
        img = Image.open(file).convert("RGB")
        img_fp = BytesIO()
        img.save(img_fp, format="JPEG")
        img_b64 = base64.b64encode(img_fp.getvalue()).decode()
        st.markdown(
            f'<img src="data:image/jpeg;base64,{img_b64}" style="width:300px; border-radius:8px;">',
            unsafe_allow_html=True,
        )

        x = np.expand_dims(np.array(img.resize((128, 128)), dtype="float32"), 0)
        probs = model.predict(x, verbose=0)[0]
        i = int(probs.argmax())
        conf = float(probs[i])
        name = class_names[i].replace("_", " ")

        if conf < 0.70:
            st.warning(f"Not sure ({conf:.0%}). Please retake a clearer photo "
                       "or consult your agri officer.")
        else:
            st.success(f"{name}  ({conf:.0%} confident)")
            advice_text = get_advice(name, lang)
            st.info(advice_text)

            try:
                tts = gTTS(text=advice_text, lang=lang)
                audio_fp = BytesIO()
                tts.write_to_fp(audio_fp)
                audio_bytes = audio_fp.getvalue()
                if audio_bytes:
                    b64 = base64.b64encode(audio_bytes).decode()
                    st.markdown(
                        f'<audio controls style="width:100%;">'
                        f'<source src="data:audio/mp3;base64,{b64}" type="audio/mp3">'
                        f'</audio>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning("Audio was empty. Please try again.")
            except Exception as e:
                st.warning(f"Audio error: {e}")

            key = (file.name, file.size, district)
            if st.session_state.get("last") != key:
                db.execute("INSERT INTO scans VALUES (?,?,?,?)",
                           (datetime.now().isoformat(), name, conf, district))
                db.commit()
                st.session_state["last"] = key
with tab2:
    df = pd.read_sql("SELECT * FROM scans WHERE disease NOT LIKE '%healthy%'", db)
    if df.empty:
        st.write("No disease scans yet. Scan a leaf first.")
    else:
        selected_district = st.selectbox("Filter by district", ["All districts"] + DISTRICTS)

        if selected_district == "All districts":
            filtered_df = df
        else:
            filtered_df = df[df["district"] == selected_district]

        if filtered_df.empty:
            st.info(f"No disease cases reported in **{selected_district}** yet.")
        else:
            disease_counts = filtered_df["disease"].value_counts().reset_index()
            disease_counts.columns = ["Disease", "Count"]

            district_counts = filtered_df["district"].value_counts().reset_index()
            district_counts.columns = ["District", "Count"]

            top_disease = disease_counts.iloc[0]["Disease"]
            top_district = district_counts.iloc[0]["District"]

            c1, c2, c3 = st.columns(3)
            with c1:
                st.caption("Total Cases")
                st.markdown(f"<h3 style='margin-top:-10px;'>{len(filtered_df)}</h3>", unsafe_allow_html=True)
            with c2:
                st.caption("Top Disease")
                st.markdown(f"<h3 style='margin-top:-10px;'>{top_disease}</h3>", unsafe_allow_html=True)
            with c3:
                st.caption("Top District")
                st.markdown(f"<h3 style='margin-top:-10px;'>{top_district}</h3>", unsafe_allow_html=True)

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Diseases detected")
                st.dataframe(disease_counts, use_container_width=True, hide_index=True)
            with col2:
                st.subheader("Cases by district")
                st.dataframe(district_counts, use_container_width=True, hide_index=True)

            st.subheader("Recent scans")
            log_df = filtered_df.sort_values("time", ascending=False).copy()
            ist_times = pd.to_datetime(log_df["time"], errors="coerce") + pd.Timedelta(hours=5, minutes=30)
            log_df["time"] = ist_times.dt.strftime("%d %b %Y, %I:%M %p").fillna(log_df["time"])
            log_df["confidence"] = (log_df["confidence"] * 100).round(0).astype(int).astype(str) + "%"
            log_df.columns = ["Time (IST)", "Disease", "Confidence", "District"]
            st.dataframe(log_df, use_container_width=True, hide_index=True)

            csv = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download CSV report",
                data=csv,
                file_name="krishinetra_outbreak_report.csv",
                mime="text/csv",
            )
