import base64
import json
import sqlite3
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from gtts import gTTS
from PIL import Image
from google import genai


st.set_page_config(page_title="KrishiNetra", page_icon="🌿", layout="centered")

@st.cache_resource
def load_all():
    model = tf.keras.models.load_model("krishinetra.keras")
    with open("classes.json", encoding="utf-8") as f:
        names = json.load(f)
    return model, names

model, class_names = load_all()

db = sqlite3.connect("scans.db", check_same_thread=False)
db.execute(
    "CREATE TABLE IF NOT EXISTS scans "
    "(time TEXT, disease TEXT, confidence REAL, district TEXT)"
)
if "my_scans" not in st.session_state:
    st.session_state["my_scans"] = []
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

DISTRICT_COORDS = {
    "Ariyalur": (11.14, 79.08), "Chengalpattu": (12.69, 79.98), "Chennai": (13.08, 80.27),
    "Coimbatore": (11.02, 76.96), "Cuddalore": (11.75, 79.77), "Dharmapuri": (12.13, 78.16),
    "Dindigul": (10.36, 77.98), "Erode": (11.34, 77.72), "Kallakurichi": (11.74, 78.96),
    "Kanchipuram": (12.83, 79.70), "Kanyakumari": (8.09, 77.54), "Karur": (10.96, 78.08),
    "Krishnagiri": (12.52, 78.21), "Madurai": (9.93, 78.12), "Mayiladuthurai": (11.10, 79.65),
    "Nagapattinam": (10.77, 79.84), "Namakkal": (11.22, 78.17), "Nilgiris": (11.41, 76.69),
    "Perambalur": (11.23, 78.88), "Puducherry": (11.94, 79.81), "Pudukkottai": (10.38, 78.82),
    "Ramanathapuram": (9.37, 78.83), "Ranipet": (12.93, 79.33), "Salem": (11.66, 78.15),
    "Sivaganga": (9.84, 78.48), "Tenkasi": (8.96, 77.32), "Thanjavur": (10.79, 79.14),
    "Theni": (10.01, 77.48), "Thoothukudi": (8.76, 78.13), "Tiruchirappalli": (10.79, 78.70),
    "Tirunelveli": (8.71, 77.76), "Tirupathur": (12.50, 78.57), "Tiruppur": (11.11, 77.34),
    "Tiruvallur": (13.14, 79.91), "Tiruvannamalai": (12.23, 79.07), "Tiruvarur": (10.77, 79.64),
    "Vellore": (12.92, 79.13), "Viluppuram": (11.94, 79.49), "Virudhunagar": (9.57, 77.96),
}

UI = {
    "en": {
        "subtitle": "AI crop doctor for small farmers",
        "tab1": "Scan a leaf", "tab2": "Outbreak dashboard",
        "district": "District", "source": "Photo source",
        "upload_opt": "Upload photo", "cam_opt": "Use camera",
        "upload_lbl": "Upload a clear photo of one leaf",
        "cam_lbl": "Take a clear photo of one leaf",
        "orig": "Original leaf", "heat": "AI focus (Grad-CAM)",
        "top3": "Top 3 predictions", "treatment": "Recommended treatment",
        "low_conf": "Not sure ({conf:.0%}). Please retake a clearer photo or consult your agri officer.",
        "low_conf_advice": "The model is not fully sure about this leaf. Based on common visible symptoms: (1) If you see holes or chewed edges, inspect the underside for caterpillars/beetles and spray neem oil (3–5 ml/L water) in the evening. (2) If you see brown/grey dead patches like blight or scorch, remove infected leaves, avoid wetting the foliage at night, and apply a copper-based fungicide. Consult your local agri officer for exact confirmation.",
        "conf": "confident", "no_scans": "No disease scans yet. Scan a leaf first.",
        "filter": "Filter by district", "all_d": "All districts",
        "no_case_d": "No disease cases reported in **{d}** yet.",
        "total": "Total Cases", "top_dis": "Top Disease", "top_dist": "Top District",
        "dis_tbl": "Diseases detected", "dist_tbl": "Cases by district",
        "map_hdr": "Outbreak map (Tamil Nadu & Puducherry)",
        "recent": "Recent scans", "download": "Download CSV report",
    },
    "ta": {
        "subtitle": "சிறு விவசாயிகளுக்கான AI பயிர் மருத்துவர்",
        "tab1": "இலையை ஸ்கேன் செய்", "tab2": "நோய் பரவல் டாஷ்போர்டு",
        "district": "மாவட்டம்", "source": "புகைப்பட மூலம்",
        "upload_opt": "படம் பதிவேற்று", "cam_opt": "கேமரா பயன்படுத்து",
        "upload_lbl": "ஒரு இலையின் தெளிவான படத்தைப் பதிவேற்றவும்",
        "cam_lbl": "ஒரு இலையின் தெளிவான படத்தை எடுக்கவும்",
        "orig": "அசல் இலை", "heat": "AI கவனம் (Grad-CAM)",
        "top3": "முதல் 3 கணிப்புகள்", "treatment": "பரிந்துரைக்கப்படும் சிகிச்சை",
        "low_conf": "உறுதியில்லை ({conf:.0%}). தெளிவான படம் எடுக்கவும் அல்லது வேளாண் அலுவலரை அணுகவும்.",
        "low_conf_advice": "இந்த இலையை மாதிரியால் உறுதியாகக் கண்டறிய முடியவில்லை. பொதுவான அறிகுறிகளின்படி: (1) இலைகளில் துளைகள் இருந்தால் அடியில் புழுக்கள்/வண்டுகளைப் பரிசோதித்து, மாலையில் வேப்ப எண்ணெய் (3–5 மி.லி/லிட்டர்) தெளிக்கவும். (2) பழுப்பு அல்லது கருகிய திட்டுகள் இருந்தால் பாதிக்கப்பட்ட இலைகளை அகற்றி, இரவில் இலைகளில் நீர் படாமல் பார்த்து, காப்பர் பூஞ்சாணக் கொல்லி பயன்படுத்தவும். உறுதிப்படுத்த உள்ளூர் வேளாண் அலுவலரை அணுகவும்.",
        "conf": "நம்பிக்கை", "no_scans": "இன்னும் நோய் ஸ்கேன்கள் இல்லை. முதலில் இலையை ஸ்கேன் செய்யவும்.",
        "filter": "மாவட்டம் வாரியாக வடிகட்டு", "all_d": "அனைத்து மாவட்டங்கள்",
        "no_case_d": "**{d}** மாவட்டத்தில் இன்னும் நோய் வழக்குகள் பதிவாகவில்லை.",
        "total": "மொத்த வழக்குகள்", "top_dis": "முக்கிய நோய்", "top_dist": "அதிகம் பாதிக்கப்பட்ட மாவட்டம்",
        "dis_tbl": "கண்டறியப்பட்ட நோய்கள்", "dist_tbl": "மாவட்ட வாரியான வழக்குகள்",
        "map_hdr": "நோய் பரவல் வரைபடம் (தமிழ்நாடு & புதுச்சேரி)",
        "recent": "சமீபத்திய ஸ்கேன்கள்", "download": "CSV அறிக்கையைப் பதிவிறக்கு",
    },
    "hi": {
        "subtitle": "छोटे किसानों के लिए AI फसल डॉक्टर",
        "tab1": "पत्ती स्कैन करें", "tab2": "रोग प्रसार डैशबोर्ड",
        "district": "ज़िला", "source": "फोटो स्रोत",
        "upload_opt": "फोटो अपलोड करें", "cam_opt": "कैमरा उपयोग करें",
        "upload_lbl": "एक पत्ती की साफ फोटो अपलोड करें",
        "cam_lbl": "एक पत्ती की साफ फोटो लें",
        "orig": "मूल पत्ती", "heat": "AI फ़ोकस (Grad-CAM)",
        "top3": "शीर्ष 3 अनुमान", "treatment": "अनुशंसित उपचार",
        "low_conf": "पक्का नहीं ({conf:.0%})। कृपया साफ फोटो लें या कृषि अधिकारी से संपर्क करें।",
        "low_conf_advice": "मॉडल इस पत्ती को लेकर पक्का नहीं है। सामान्य लक्षणों के अनुसार: (1) यदि छेद या कटे किनारे हैं, तो निचली सतह पर कीड़ों/इल्लियों की जांच करें और शाम को नीम तेल (3–5 मिली/लीटर पानी) छिड़कें। (2) यदि भूरे या झुलसे धब्बे हैं, तो संक्रमित पत्तियां हटाएं, रात में पत्तियां गीली न रखें और कॉपर फफूंदनाशक का उपयोग करें। पक्की जांच के लिए कृषि अधिकारी से मिलें।",
        "conf": "विश्वास", "no_scans": "अभी तक कोई रोग स्कैन नहीं है। पहले पत्ती स्कैन करें।",
        "filter": "ज़िले के अनुसार फ़िल्टर करें", "all_d": "सभी ज़िले",
        "no_case_d": "**{d}** में अभी तक कोई रोग मामला दर्ज नहीं हुआ है।",
        "total": "कुल मामले", "top_dis": "प्रमुख रोग", "top_dist": "प्रभावित ज़िला",
        "dis_tbl": "पहचाने गए रोग", "dist_tbl": "ज़िले के अनुसार मामले",
        "map_hdr": "रोग प्रसार मानचित्र (तमिलनाडु और पुडुचेरी)",
        "recent": "हाल के स्कैन", "download": "CSV रिपोर्ट डाउनलोड करें",
    },
}

ADVICE = [
    ("healthy", {
        "en": "The leaf looks healthy. Continue regular watering, balanced nutrients, and weekly monitoring.",
        "ta": "இலை ஆரோக்கியமாக உள்ளது. வழக்கமான நீர்ப்பாசனம், சமச்சீர் உரம் மற்றும் வாராந்திர கண்காணிப்பைத் தொடருங்கள்.",
        "hi": "पत्ती स्वस्थ है। नियमित सिंचाई, संतुलित पोषण और साप्ताहिक निगरानी जारी रखें।",
    }),
    ("leaf scorch", {
        "en": "Leaf scorch detected. Remove dried infected leaves, avoid overhead watering, improve air flow, and apply a copper fungicide or consult your agri officer.",
        "ta": "இலை கருகல் நோய் கண்டறியப்பட்டது. காய்ந்த இலைகளை அகற்றுங்கள், மேலிருந்து நீர் பாய்ச்சுவதைத் தவிருங்கள், காற்றோட்டத்தை மேம்படுத்துங்கள், மற்றும் காப்பர் பூஞ்சாணக் கொல்லி தெளிக்க வேளாண் அலுவலரை அணுகவும்.",
        "hi": "पत्ती झुलसा रोग पाया गया। सूखी संक्रमित पत्तियां हटाएं, ऊपर से पानी देने से बचें, हवा का प्रवाह बढ़ाएं और कॉपर फफूंदनाशक के लिए कृषि अधिकारी से मिलें।",
    }),
    ("late blight", {
        "en": "Late blight spreads fast in cool, wet weather. Remove and destroy infected plants immediately, keep leaves dry, and consult your agri officer for preventive fungicide spray.",
        "ta": "பின் தாமத கருகல் நோய் குளிர், ஈரப்பதத்தில் வேகமாகப் பரவும். பாதிக்கப்பட்ட செடிகளை உடனே அகற்றி அழிக்கவும், இலைகளை உலர்வாக வைத்திருக்கவும், பூஞ்சாணக் கொல்லி தெளிக்க வேளாண் அலுவலரை அணுகவும்.",
        "hi": "लेट ब्लाइट ठंडे और नम मौसम में तेज़ी से फैलता है। संक्रमित पौधों को तुरंत हटाकर नष्ट करें, पत्तियां सूखी रखें और सही फफूंदनाशक छिड़काव के लिए कृषि अधिकारी से सलाह लें।",
    }),
    ("early blight", {
        "en": "Early blight detected. Prune lower spotted leaves, mulch soil to stop splashes, rotate crops next season, and apply neem oil or recommended fungicide.",
        "ta": "ஆரம்ப கருகல் நோய் கண்டறியப்பட்டது. கீழ் இலைகளை வெட்டி அகற்றவும், மண் தெறிப்பைத் தடுக்க மூடாக்கு இடவும், பயிர் சுழற்சி செய்யவும், வேப்ப எண்ணெய் அல்லது பரிந்துரைக்கப்பட்ட பூஞ்சாணக் கொல்லி பயன்படுத்தவும்.",
        "hi": "अर्ली ब्लाइट पाया गया। निचली धब्बेदार पत्तियां हटाएं, मिट्टी की मल्चिंग करें, फसल चक्र अपनाएं और नीम तेल या अनुशंसित फफूंदनाशक का उपयोग करें।",
    }),
    ("bacterial", {
        "en": "Remove affected leaves, avoid working in wet fields, use disease-free seeds, and ask your agri officer about copper-based sprays.",
        "ta": "பாதிக்கப்பட்ட இலைகளை அகற்றுங்கள், ஈரமான வயலில் வேலை செய்வதைத் தவிருங்கள், நோயற்ற விதைகளைப் பயன்படுத்துங்கள், மற்றும் காப்பர் தெளிப்புகள் குறித்து வேளாண் அலுவலரை அணுகவும்.",
        "hi": "प्रभावित पत्तियां हटाएं, गीले खेत में काम करने से बचें, रोगमुक्त बीज उपयोग करें और कॉपर आधारित छिड़काव के लिए कृषि अधिकारी से पूछें।",
    }),
    ("virus", {
        "en": "Viral diseases have no direct cure. Remove and destroy infected plants, control whiteflies and aphids using neem oil or traps, and use resistant varieties.",
        "ta": "வைரஸ் நோய்க்கு நேரடி மருந்து இல்லை. பாதிக்கப்பட்ட செடிகளை அகற்றி அழிக்கவும், வெள்ளை ஈ மற்றும் அசுவினியைக் கட்டுப்படுத்தவும், எதிர்ப்புத் திறன் கொண்ட ரகங்களைப் பயன்படுத்தவும்.",
        "hi": "वायरस रोग का सीधा इलाज नहीं है। संक्रमित पौधे हटाकर नष्ट करें, सफेद मक्खी और माहू को नियंत्रित करें और रोगरोधी किस्में लगाएं।",
    }),
    ("mosaic", {
        "en": "Mosaic virus detected. Remove infected plants, wash hands and tools before touching healthy crops, and control sap-sucking insects.",
        "ta": "மொசைக் வைரஸ் கண்டறியப்பட்டது. பாதிக்கப்பட்ட செடிகளை அகற்றவும், கருவிகளைச் சுத்தம் செய்யவும், சாறு உறிஞ்சும் பூச்சிகளைக் கட்டுப்படுத்தவும்.",
        "hi": "मोज़ेक वायरस पाया गया। संक्रमित पौधे हटाएं, औज़ारों को साफ रखें और रस चूसने वाले कीटों को नियंत्रित करें।",
    }),
    ("powdery mildew", {
        "en": "Powdery mildew detected. Trim crowded leaves for sunlight, avoid excess nitrogen fertilizer, and spray sulfur-based fungicide or neem oil in the evening.",
        "ta": "சாம்பல் நோய் கண்டறியப்பட்டது. சூரிய ஒளி படும்படி இலைகளைக் கவாத்து செய்யுங்கள், அதிக நைட்ரஜன் உரத்தைத் தவிருங்கள், மாலையில் கந்தக பூஞ்சாணக் கொல்லி அல்லது வேப்ப எண்ணெய் தெளிக்கவும்.",
        "hi": "पाउडरी मिल्ड्यू पाया गया। धूप के लिए घनी पत्तियां छांटें, अधिक नाइट्रोजन खाद से बचें और शाम को सल्फर फफूंदनाशक या नीम तेल छिड़कें।",
    }),
    ("rust", {
        "en": "Rust disease detected. Remove heavily infected leaves, water at the soil base instead of leaves, and ask your agri officer about sulfur or triazole sprays.",
        "ta": "துரு நோய் கண்டறியப்பட்டது. அதிகமாகப் பாதிக்கப்பட்ட இலைகளை அகற்றுங்கள், வேர்ப்பகுதியில் மட்டுமே நீர் ஊற்றுங்கள், தகுந்த பூஞ்சாணக் கொல்லிக்கு வேளாண் அலுவலரை அணுகவும்.",
        "hi": "रस्ट रोग पाया गया। ज़्यादा संक्रमित पत्तियां हटाएं, पत्तियों के बजाय जड़ में पानी दें और फफूंदनाशक के लिए कृषि अधिकारी से मिलें।",
    }),
    ("scab", {
        "en": "Scab detected. Clear fallen leaves around the plant, prune for airflow, and spray recommended fungicide early in the season.",
        "ta": "சிரங்கு நோய் கண்டறியப்பட்டது. கீழே விழுந்த இலைகளை அகற்றவும், காற்றோட்டத்திற்கு கவாத்து செய்யவும், பருவ ஆரம்பத்தில் பரிந்துரைக்கப்பட்ட பூஞ்சாணக் கொல்லி தெளிக்கவும்.",
        "hi": "स्कैब रोग पाया गया। गिरी हुई पत्तियां साफ करें, हवा के लिए छंटाई करें और समय पर अनुशंसित फफूंदनाशक का छिड़काव करें।",
    }),
]

DEFAULT_ADVICE = {
    "en": "Disease detected. Isolate affected plants, remove badly infected leaves, avoid wet foliage overnight, and consult your local agri officer for exact treatment.",
    "ta": "நோய் கண்டறியப்பட்டது. பாதிக்கப்பட்ட செடிகளைத் தனிமைப்படுத்தி, மோசமாகப் பாதிக்கப்பட்ட இலைகளை அகற்றி, சரியான சிகிச்சைக்கு உள்ளூர் வேளாண் அலுவலரை அணுகவும்.",
    "hi": "रोग पाया गया है। प्रभावित पौधों को अलग करें, ज़्यादा संक्रमित पत्तियां हटाएं और सही उपचार के लिए स्थानीय कृषि अधिकारी से सलाह लें।",
}

def get_advice(name, lang):
    low = name.lower()
    for key, texts in ADVICE:
        if key in low:
            return texts[lang]
    return DEFAULT_ADVICE[lang]

def img_to_b64(img_pil):
    fp = BytesIO()
    img_pil.save(fp, format="JPEG")
    return base64.b64encode(fp.getvalue()).decode()

def make_gradcam_overlay(img_pil, model, x, class_idx):
    try:
        last_conv = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv = layer
                break
        if last_conv is None:
            return None
        grad_model = tf.keras.models.Model(model.inputs, [last_conv.output, model.output])
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(x)
            loss = preds[:, class_idx]
        grads = tape.gradient(loss, conv_out)
        if grads is None:
            return None
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.reduce_sum(conv_out[0] * pooled, axis=-1).numpy()
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(img_pil.size, Image.BILINEAR)
        cam_arr = np.array(cam_img, dtype="float32") / 255.0
        r = np.clip(1.5 - np.abs(4 * cam_arr - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * cam_arr - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * cam_arr - 1), 0, 1)
        heat = np.stack([r, g, b], axis=-1) * 255.0
        base = np.array(img_pil, dtype="float32")
        return Image.fromarray(np.clip(0.55 * base + 0.45 * heat, 0, 255).astype(np.uint8))
    except Exception:
        return None

lang_label = st.radio("Language / மொழி", ["English", "தமிழ்"], horizontal=True)
lang = {"English": "en", "தமிழ்": "ta"}[lang_label]
T = UI[lang]

st.title("🌿 KrishiNetra")
st.caption(T["subtitle"])

tab1, tab2 = st.tabs([T["tab1"], T["tab2"]])

with tab1:
    district = st.selectbox(T["district"], DISTRICTS, index=DISTRICTS.index("Chennai"))

    input_mode = st.radio(T["source"], [T["upload_opt"], T["cam_opt"]], horizontal=True)
    if input_mode == T["cam_opt"]:
        file = st.camera_input(T["cam_lbl"])
    else:
        file = st.file_uploader(T["upload_lbl"], type=["jpg", "jpeg", "png", "webp"])

    if file:
        img = Image.open(file).convert("RGB")
        x = np.expand_dims(np.array(img.resize((128, 128)), dtype="float32") / 255.0, 0)
        probs = model.predict(x, verbose=0)[0]
        top_idx = np.argsort(probs)[::-1][:3]
        i = int(top_idx[0])
        name = class_names[i].replace("_", " ")

        overlay = make_gradcam_overlay(img, model, x, i)
        if overlay is not None:
            ic1, ic2 = st.columns(2)
            with ic1:
                st.caption(T["orig"])
                st.markdown(
                    f'<img src="data:image/jpeg;base64,{img_to_b64(img)}" style="width:100%; border-radius:8px;">',
                    unsafe_allow_html=True,
                )
            with ic2:
                st.caption(T["heat"])
                st.markdown(
                    f'<img src="data:image/jpeg;base64,{img_to_b64(overlay)}" style="width:100%; border-radius:8px;">',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                f'<img src="data:image/jpeg;base64,{img_to_b64(img)}" style="width:300px; border-radius:8px;">',
                unsafe_allow_html=True,
            )
        sorted_probs = np.sort(probs)[::-1]
        conf = float(sorted_probs[0])
        margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else conf
        eps = 1e-12
        entropy = float(-np.sum(probs * np.log(probs + eps)))
        is_uncertain = (conf < 0.70) or (margin < 0.20) or (entropy > 0.8)

        if is_uncertain:
            st.warning(T["low_conf"].format(conf=conf))
        else:
            st.success(f"{name}  ({conf:.0%} {T['conf']})")

        st.subheader(T["top3"])
        for idx in top_idx:
            cls_name = class_names[int(idx)].replace("_", " ")
            p = float(probs[int(idx)])
            st.write(f"{cls_name} — **{p:.1%}**")
            st.progress(min(max(p, 0.0), 1.0))

        st.subheader(T["treatment"])
        if is_uncertain:
             st.subheader(T["treatment"])
             api_key = st.secrets.get("GEMINI_API_KEY", "")
             if api_key:
                 try:
                     client = genai.Client(api_key=api_key)
                     lang_name = {"en": "English", "ta": "Tamil", "hi": "Hindi"}[lang]
                     prompt = (
                         f"Look at this plant leaf photo. Respond briefly in {lang_name} with 3 short bullet points:\n"
                        "1. Likely plant / leaf name\n"
                        "2. Visible disease or pest damage (or if it looks healthy)\n"
                        "3. Practical treatment for a small farmer"
                     )
                     with st.spinner("Identifying leaf..."):
                         resp = client.models.generate_content(
                             model="gemini-2.5-flash",
                             contents=[prompt, img],
                         )
                  
                    advice_text = resp.text
                    st.info(advice_text)
             except Exception as e:
                    st.warning(f"AI vision fallback failed: {e}")
                    advice_text = T.get("low_conf_advice", DEFAULT_ADVICE[lang])
                    st.info(advice_text)
         else:
             advice_text = T.get("low_conf_advice", DEFAULT_ADVICE[lang])
             st.info(advice_text)
     else:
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
        except Exception as e:
            st.warning(f"Audio error: {e}")

        if not is_uncertain:
            key = (file.name, file.size, district)
            if st.session_state.get("last") != key:
                now_utc = datetime.utcnow()
                db.execute(
                    "INSERT INTO scans VALUES (?,?,?,?)",
                    (now_utc.isoformat(), name, conf, district),
                )
                db.commit()
                st.session_state["last"] = key
                st.session_state["my_scans"].append({
                    "Time (IST)": (now_utc + pd.Timedelta(hours=5, minutes=30)).strftime("%d %b %Y, %I:%M %p"),
                    "Disease": name,
                    "Confidence": f"{conf:.0%}",
                    "District": district,
                })


      
with tab2:
    my_scans = st.session_state.get("my_scans", [])
    st.subheader("எனது ஸ்கேன்கள் (இந்த சாதனம்)" if lang == "ta" else "My Scans (this device)")
    st.metric("நீங்கள் ஸ்கேன் செய்த இலைகள்" if lang == "ta" else "Leaves you scanned", len(my_scans))
    if my_scans:
        st.dataframe(pd.DataFrame(my_scans), use_container_width=True, hide_index=True)
    else:
        st.caption("இந்த அமர்வில் நீங்கள் இன்னும் இலைகளை ஸ்கேன் செய்யவில்லை." if lang == "ta" else "You haven't scanned any leaves yet in this session.")

    st.divider()
    st.subheader("அனைத்து பயனர்கள் — நோய் பரவல் டாஷ்போர்டு" if lang == "ta" else "All Users — Outbreak Dashboard")

    df = pd.read_sql("SELECT * FROM scans WHERE disease NOT LIKE '%healthy%'", db)
    if df.empty:
        st.write(T["no_scans"])
    else:
        selected_district = st.selectbox(T["filter"], [T["all_d"]] + DISTRICTS)
        filtered_df = df if selected_district == T["all_d"] else df[df["district"] == selected_district]

        if filtered_df.empty:
            st.info(T["no_case_d"].format(d=selected_district))
        else:
            disease_counts = filtered_df["disease"].value_counts().reset_index()
            disease_counts.columns = ["Disease", "Count"]

            district_counts = filtered_df["district"].value_counts().reset_index()
            district_counts.columns = ["District", "Count"]

            top_disease = disease_counts.iloc[0]["Disease"]
            top_district = district_counts.iloc[0]["District"]

            c1, c2, c3 = st.columns(3)
            with c1:
                st.caption(T["total"])
                st.markdown(f"<h3 style='margin-top:-10px;'>{len(filtered_df)}</h3>", unsafe_allow_html=True)
            with c2:
                st.caption(T["top_dis"])
                st.markdown(f"<h3 style='margin-top:-10px;'>{top_disease}</h3>", unsafe_allow_html=True)
            with c3:
                st.caption(T["top_dist"])
                st.markdown(f"<h3 style='margin-top:-10px;'>{top_district}</h3>", unsafe_allow_html=True)

            col1, col2 = st.columns(2)
            with col1:
                st.subheader(T["dis_tbl"])
                st.dataframe(disease_counts, use_container_width=True, hide_index=True)
            with col2:
                st.subheader(T["dist_tbl"])
                st.dataframe(district_counts, use_container_width=True, hide_index=True)

            st.subheader(T["recent"])
            log_df = filtered_df.sort_values("time", ascending=False).copy()
            ist_times = pd.to_datetime(log_df["time"], errors="coerce") + pd.Timedelta(hours=5, minutes=30)
            log_df["time"] = ist_times.dt.strftime("%d %b %Y, %I:%M %p").fillna(log_df["time"])
            log_df["confidence"] = (log_df["confidence"] * 100).round(0).astype(int).astype(str) + "%"
            log_df.columns = ["Time (IST)", "Disease", "Confidence", "District"]
            st.dataframe(log_df, use_container_width=True, hide_index=True)

            csv = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                T["download"],
                data=csv,
                file_name="krishinetra_outbreak_report.csv",
                mime="text/csv",
            )

st.divider()
st.caption("Built by SANJAY · KrishiNetra")
               
