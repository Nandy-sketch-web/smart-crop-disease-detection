import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import sqlite3
import json
import io
import matplotlib
import matplotlib.cm as cm

from pathlib import Path
from datetime import datetime
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


# ==========================================================
# 1. PAGE SETTINGS
# ==========================================================

st.set_page_config(
    page_title="My Plant Doctor",
    page_icon="🌱",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_crop_disease_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"
DB_PATH = BASE_DIR / "plant_history.db"


# ==========================================================
# 2. ENGLISH AND TAMIL TRANSLATIONS
# ==========================================================

TEXT = {
    "English": {
        "app": "My Plant Doctor",
        "tagline": "Let's keep your plants healthy!",
        "language": "Choose your language",
        "home": "Home",
        "check": "Check My Plant",
        "reports": "My Reports",
        "dashboard": "My Dashboard",
        "weather": "Plant Care Check",
        "help": "Help",
        "welcome": "Welcome to My Plant Doctor",
        "intro": "You do not need computer knowledge to use this application.",
        "home_info": "Take a clear photo of a plant leaf and upload it to check for possible disease signs.",
        "what": "What would you like to do?",
        "check_desc": "Upload a leaf photo and check its health.",
        "reports_desc": "See your previous plant check results.",
        "dashboard_desc": "See a summary of your plant checks.",
        "weather_desc": "Check general conditions that may favour plant diseases.",
        "upload_title": "Upload a plant photo",
        "upload_help": "Choose a clear photo of one plant leaf.",
        "upload": "Choose plant photo",
        "photo_tip": "Tip: Take the photo in good light. Keep the leaf clearly visible.",
        "detect": "Check My Plant",
        "checking": "Checking your plant...",
        "result": "Your plant check result",
        "healthy": "The AI did not identify disease signs in this photo.",
        "possible_disease": "Possible disease signs were identified.",
        "disease": "Possible result",
        "confidence": "AI match score",
        "score_note": "This score shows how strongly the model matched the photo to a category. It is not a guarantee.",
        "low_title": "Uncertain result",
        "low": "The AI is not confident about this result. Please take another clear photo.",
        "medium_title": "Possible match",
        "medium": "The AI found a possible match. Please inspect your plant carefully.",
        "high_title": "Strong match",
        "high": "The AI found a strong match. This is still not a confirmed diagnosis.",
        "top": "Other possible matches",
        "meaning": "What does this mean?",
        "care": "What can I do?",
        "prevention": "How can I protect my plant?",
        "grad": "AI Image Explanation - Grad-CAM",
        "grad_info": "The coloured area shows which parts of the leaf image influenced the AI prediction.",
        "original": "Original plant photo",
        "heatmap": "AI attention heatmap",
        "overlay": "Original photo with AI attention",
        "grad_note": "The highlighted area is an explanation aid. It is not a confirmed map of the disease.",
        "grad_error": "The image explanation could not be generated for this image.",
        "pdf": "Download report",
        "download_pdf": "Download PDF report",
        "reports_intro": "Here are your saved plant check results.",
        "no_reports": "You do not have any saved reports yet. Check a plant first.",
        "date": "Date and time",
        "image": "Image file",
        "download_csv": "Download report history (CSV)",
        "total": "Total checks",
        "healthy_count": "Healthy results",
        "disease_count": "Possible disease results",
        "average": "Average AI match score",
        "summary": "Most common results",
        "empty_dashboard": "Your dashboard will appear after you check your first plant.",
        "temperature": "Temperature (°C)",
        "humidity": "Humidity (%)",
        "weather_button": "Check conditions",
        "weather_result": "General plant disease-favouring condition indicator",
        "weather_low": "The entered conditions show a lower general risk indicator.",
        "weather_medium": "The entered conditions show a moderate general risk indicator.",
        "weather_high": "The entered conditions show a higher general risk indicator.",
        "weather_note": "This is a simple educational indicator, not a live weather report or a disease prediction.",
        "help_title": "How to use this application",
        "help_steps": [
            "1. Open 'Check My Plant'.",
            "2. Choose a clear photo of a plant leaf.",
            "3. Press 'Check My Plant'.",
            "4. Read the possible result and care suggestions.",
            "5. Download the report if you need it."
        ],
        "photo_title": "Tips for taking a good photo",
        "photo_tips": [
            "Use good lighting.",
            "Keep the leaf in focus.",
            "Avoid blurry photos.",
            "Show as much of the leaf as possible.",
            "Try to keep other objects out of the photo."
        ],
        "disclaimer": "Important: This application provides an AI-based suggestion for learning and early checking. It cannot confirm a plant disease. Ask an agricultural officer or plant expert before treating your crop.",
        "footer": "Made to help people understand possible plant health problems.",
        "error_model": "Could not load the trained model. Check that both model files exist.",
        "error_predict": "Could not check this image. Please try another photo.",
        "pdf_note": "PDF reports are generated in English.",
        "guest": "Guest",
        "image_size": "Image size",
        "saved": "Your result has been saved.",
        "no_image": "Please upload a plant photo first."
    },

    "Tamil": {
        "app": "என் தாவர மருத்துவர்",
        "tagline": "உங்கள் செடிகளை ஆரோக்கியமாக வைத்துக்கொள்வோம்!",
        "language": "மொழியைத் தேர்வு செய்யவும்",
        "home": "முகப்பு",
        "check": "என் செடியைப் பரிசோதிக்கவும்",
        "reports": "எனது அறிக்கைகள்",
        "dashboard": "எனது விவரங்கள்",
        "weather": "செடி பராமரிப்பு சரிபார்ப்பு",
        "help": "உதவி",
        "welcome": "என் தாவர மருத்துவருக்கு வரவேற்கிறோம்",
        "intro": "இந்த செயலியைப் பயன்படுத்த கணினி அறிவு தேவையில்லை.",
        "home_info": "ஒரு செடியின் இலையைத் தெளிவாகப் படம் எடுத்து இங்கே பதிவேற்றவும். நோய் அறிகுறிகள் உள்ளதா என AI சரிபார்க்கும்.",
        "what": "நீங்கள் என்ன செய்ய விரும்புகிறீர்கள்?",
        "check_desc": "இலையின் படத்தைப் பதிவேற்றி அதன் நிலையைச் சரிபார்க்கவும்.",
        "reports_desc": "முன்பு செய்த செடி பரிசோதனை முடிவுகளைப் பார்க்கவும்.",
        "dashboard_desc": "உங்கள் செடி பரிசோதனைகளின் சுருக்கத்தைப் பார்க்கவும்.",
        "weather_desc": "நோய் ஏற்பட உதவக்கூடிய பொதுவான சூழ்நிலைகளைச் சரிபார்க்கவும்.",
        "upload_title": "செடியின் படத்தைப் பதிவேற்றவும்",
        "upload_help": "ஒரு இலையின் தெளிவான படத்தைத் தேர்ந்தெடுக்கவும்.",
        "upload": "செடியின் படத்தைத் தேர்ந்தெடுக்கவும்",
        "photo_tip": "குறிப்பு: நல்ல வெளிச்சத்தில் படம் எடுக்கவும். இலையைத் தெளிவாகக் காட்டவும்.",
        "detect": "என் செடியைப் பரிசோதிக்கவும்",
        "checking": "உங்கள் செடியைப் பரிசோதிக்கிறது...",
        "result": "உங்கள் செடியின் பரிசோதனை முடிவு",
        "healthy": "இந்தப் படத்தில் நோய் அறிகுறிகள் கண்டறியப்படவில்லை.",
        "possible_disease": "நோய் அறிகுறிகள் இருக்கக்கூடும்.",
        "disease": "கண்டறியப்பட்டிருக்கக்கூடிய வகை",
        "confidence": "AI பொருத்த மதிப்பெண்",
        "score_note": "இந்த மதிப்பெண் படம் எந்த வகையுடன் பொருந்துகிறது என்பதைக் காட்டுகிறது. இது உறுதியான நோய் கண்டறிதல் அல்ல.",
        "low_title": "தெளிவற்ற முடிவு",
        "low": "இந்த முடிவைப் பற்றி AI-க்கு போதுமான நம்பிக்கை இல்லை. வேறு ஒரு தெளிவான படத்தை எடுக்கவும்.",
        "medium_title": "சாத்தியமான பொருத்தம்",
        "medium": "AI ஒரு சாத்தியமான பொருத்தத்தைக் கண்டறிந்துள்ளது. உங்கள் செடியை கவனமாகப் பரிசோதிக்கவும்.",
        "high_title": "அதிக பொருத்தம்",
        "high": "AI அதிக பொருத்தத்தைக் கண்டறிந்துள்ளது. இருந்தாலும் இது உறுதியான நோய் கண்டறிதல் அல்ல.",
        "top": "மற்ற சாத்தியமான முடிவுகள்",
        "meaning": "இதன் பொருள் என்ன?",
        "care": "நான் என்ன செய்யலாம்?",
        "prevention": "எனது செடியை எப்படிப் பாதுகாப்பது?",
        "grad": "AI பட விளக்கம் - Grad-CAM",
        "grad_info": "வண்ணப் பகுதி, AI முடிவெடுக்கும்போது படத்தின் எந்தப் பகுதிகளைக் கவனித்தது என்பதைக் காட்டுகிறது.",
        "original": "அசல் செடியின் படம்",
        "heatmap": "AI கவனித்த பகுதி",
        "overlay": "AI கவனித்த பகுதியுடன் அசல் படம்",
        "grad_note": "வண்ணப் பகுதி ஒரு விளக்கத்திற்காக மட்டுமே. அது நோய் உள்ள பகுதியை உறுதியாகக் காட்டாது.",
        "grad_error": "இந்தப் படத்திற்கு விளக்கப் படத்தை உருவாக்க முடியவில்லை.",
        "pdf": "அறிக்கையைப் பதிவிறக்கவும்",
        "download_pdf": "PDF அறிக்கையைப் பதிவிறக்கவும்",
        "reports_intro": "நீங்கள் முன்பு சேமித்த செடி பரிசோதனை முடிவுகள் இங்கே உள்ளன.",
        "no_reports": "இதுவரை அறிக்கைகள் இல்லை. முதலில் ஒரு செடியைப் பரிசோதிக்கவும்.",
        "date": "தேதி மற்றும் நேரம்",
        "image": "படக் கோப்பு",
        "download_csv": "அறிக்கை வரலாற்றைப் பதிவிறக்கவும் (CSV)",
        "total": "மொத்த பரிசோதனைகள்",
        "healthy_count": "ஆரோக்கியமான முடிவுகள்",
        "disease_count": "நோய் இருக்கக்கூடிய முடிவுகள்",
        "average": "சராசரி AI பொருத்த மதிப்பெண்",
        "summary": "அதிகமாக வந்த முடிவுகள்",
        "empty_dashboard": "முதல் செடி பரிசோதனைக்குப் பிறகு இந்த விவரங்கள் தோன்றும்.",
        "temperature": "வெப்பநிலை (°C)",
        "humidity": "ஈரப்பதம் (%)",
        "weather_button": "சூழ்நிலையைச் சரிபார்க்கவும்",
        "weather_result": "பொதுவான நோய் சாதகச் சூழ்நிலை மதிப்பீடு",
        "weather_low": "நீங்கள் கொடுத்த சூழ்நிலையில் பொதுவான ஆபத்து மதிப்பீடு குறைவாக உள்ளது.",
        "weather_medium": "நீங்கள் கொடுத்த சூழ்நிலையில் பொதுவான ஆபத்து மதிப்பீடு நடுத்தரமாக உள்ளது.",
        "weather_high": "நீங்கள் கொடுத்த சூழ்நிலையில் பொதுவான ஆபத்து மதிப்பீடு அதிகமாக உள்ளது.",
        "weather_note": "இது கற்றலுக்கான எளிய மதிப்பீடு மட்டுமே. இது நேரடி வானிலை அறிக்கையோ நோய் கணிப்போ அல்ல.",
        "help_title": "இந்த செயலியை எப்படிப் பயன்படுத்துவது?",
        "help_steps": [
            "1. 'என் செடியைப் பரிசோதிக்கவும்' என்பதைத் திறக்கவும்.",
            "2. இலையின் தெளிவான படத்தைத் தேர்ந்தெடுக்கவும்.",
            "3. 'என் செடியைப் பரிசோதிக்கவும்' பொத்தானை அழுத்தவும்.",
            "4. முடிவையும் பராமரிப்பு ஆலோசனைகளையும் படிக்கவும்.",
            "5. தேவைப்பட்டால் அறிக்கையைப் பதிவிறக்கவும்."
        ],
        "photo_title": "நல்ல படம் எடுப்பதற்கான குறிப்புகள்",
        "photo_tips": [
            "நல்ல வெளிச்சம் இருக்க வேண்டும்.",
            "இலை தெளிவாக இருக்க வேண்டும்.",
            "மங்கலான படங்களைத் தவிர்க்கவும்.",
            "முழு இலையையும் காட்ட முயற்சிக்கவும்.",
            "மற்ற பொருட்கள் படத்தில் வராமல் பார்த்துக்கொள்ளவும்."
        ],
        "disclaimer": "முக்கியம்: இந்த செயலி AI மூலம் ஒரு ஆரம்பகட்ட ஆலோசனையை வழங்குகிறது. இது நோயை உறுதிப்படுத்தாது. பயிருக்கு மருந்து பயன்படுத்துவதற்கு முன் வேளாண் அலுவலர் அல்லது தாவர நிபுணரிடம் ஆலோசனை பெறவும்.",
        "footer": "தாவரங்களின் உடல்நலப் பிரச்சினைகளை எளிதாகப் புரிந்துகொள்ள உதவும் செயலி.",
        "error_model": "பயிற்சி பெற்ற மாடலை ஏற்ற முடியவில்லை. இரண்டு மாடல் கோப்புகளும் உள்ளனவா எனச் சரிபார்க்கவும்.",
        "error_predict": "இந்தப் படத்தைப் பரிசோதிக்க முடியவில்லை. வேறு படத்தை முயற்சிக்கவும்.",
        "pdf_note": "PDF அறிக்கைகள் ஆங்கிலத்தில் உருவாக்கப்படும்.",
        "guest": "விருந்தினர்",
        "image_size": "படத்தின் அளவு",
        "saved": "உங்கள் முடிவு சேமிக்கப்பட்டது.",
        "no_image": "முதலில் செடியின் படத்தைப் பதிவேற்றவும்."
    }
}

# ==========================================================
# 3. LANGUAGE AND SESSION STATE
# ==========================================================

if "language" not in st.session_state:
    st.session_state.language = "English"

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "last_result" not in st.session_state:
    st.session_state.last_result = None

def go_to(page):
    st.session_state.page = page

LANG = st.sidebar.selectbox(
    "🌐 Language / மொழி",
    ["English", "Tamil"],
    index=["English", "Tamil"].index(st.session_state.language),
    key="language_selector"
)

st.session_state.language = LANG
T = TEXT[LANG]


# ==========================================================
# 4. DESIGN
# ==========================================================

st.markdown("""
<style>
.stApp {
    background-color: #f4faf5;
}
.main .block-container {
    max-width: 1200px;
    padding-top: 2rem;
}
h1, h2, h3 {
    color: #173d2a;
}
div.stButton > button {
    background-color: #168253;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 0.65rem 1.2rem;
    font-weight: 600;
    min-height: 45px;
}
div.stButton > button:hover {
    background-color: #0d603b;
    color: white;
}
.card {
    background: white;
    border: 1px solid #dce9df;
    border-radius: 16px;
    padding: 22px;
    min-height: 155px;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 5. LOAD MODEL
# ==========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(str(MODEL_PATH))

    if not CLASS_PATH.exists():
        raise FileNotFoundError(str(CLASS_PATH))

    loaded_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        labels = json.load(file)

    return loaded_model, labels


try:
    model, class_names = load_model()
    model_ready = True
except Exception as error:
    model_ready = False
    model = None
    class_names = []
    st.error(T["error_model"])
    st.code(str(error))


# ==========================================================
# 6. DATABASE
# ==========================================================

def setup_database():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT,
                disease TEXT,
                confidence REAL,
                image_name TEXT,
                created_at TEXT
            )
        """)


def save_result(disease, confidence, image_name):
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""
            INSERT INTO predictions
            (username, disease, confidence, image_name, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            T["guest"],
            disease,
            confidence,
            image_name,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        ))


def read_history():
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query(
            "SELECT disease, confidence, image_name, created_at "
            "FROM predictions ORDER BY id DESC",
            con
        )


setup_database()


# ==========================================================
# 7. PREDICTION
# ==========================================================

def prepare_image(image):
    image = image.convert("RGB").resize((224, 224))
    image_array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(image_array, axis=0)


def predict_image(image):
    image_array = prepare_image(image)

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    top_indices = np.argsort(predictions)[::-1][:3]

    results = []

    for index in top_indices:
        results.append({
            "disease": class_names[index],
            "confidence": float(predictions[index] * 100)
        })

    return results


# ==========================================================
# 8. GRAD-CAM IMAGE EXPLANATION
# ==========================================================

def generate_gradcam(image, class_index):
    """
    Generates a Grad-CAM heatmap using the nested MobileNetV2
    feature extractor and the existing classification layers.
    """

    # Find the nested MobileNetV2 model.
    base_model = None

    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            try:
                layer.get_layer("out_relu")
                base_model = layer
                break
            except ValueError:
                continue

    if base_model is None:
        raise ValueError(
            "Could not find the MobileNetV2 feature extractor."
        )

    # Find the final convolutional feature layer.
    last_conv_layer = base_model.get_layer("out_relu")

    # Create a feature extractor with two outputs:
    # final convolution features and MobileNetV2 output.
    feature_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            last_conv_layer.output,
            base_model.output
        ]
    )

    # Prepare the image exactly as MobileNetV2 expects.
    image_array = prepare_image(image)
    input_tensor = tf.convert_to_tensor(image_array)

    input_tensor = tf.keras.applications.mobilenet_v2.preprocess_input(
        input_tensor
    )

    base_index = model.layers.index(base_model)
    head_layers = model.layers[base_index + 1:]

    with tf.GradientTape() as tape:

        conv_outputs, base_outputs = feature_model(
            input_tensor,
            training=False
        )

        tape.watch(conv_outputs)

        x = base_outputs

        # Pass the features through the original classifier head.
        for layer in head_layers:
            x = layer(x, training=False)

        predictions = x
        class_score = predictions[:, class_index]

    # Calculate gradients of the selected class score.
    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError("Gradients could not be calculated.")

    # Average the gradients across spatial dimensions.
    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    # Combine feature maps using the gradient weights.
    cam = tf.reduce_sum(
        conv_outputs * weights[:, tf.newaxis, tf.newaxis, :],
        axis=-1
    )

    cam = tf.nn.relu(cam)
    cam = cam[0]

    maximum = tf.reduce_max(cam)

    if float(maximum.numpy()) > 0:
        cam = cam / maximum

    # Resize the heatmap to the uploaded image dimensions.
    cam = tf.image.resize(
        cam[..., tf.newaxis],
        (224, 224)
    )

    heatmap = cam.numpy().squeeze()

    # Convert heatmap into a coloured image.
    colour_map = matplotlib.colormaps.get_cmap("jet")
    coloured = colour_map(heatmap)[:, :, :3]
    coloured = (coloured * 255).astype(np.uint8)

    heatmap_image = Image.fromarray(coloured).resize(
        image.convert("RGB").size
    )

    original = image.convert("RGB")
    overlay = Image.blend(
        original,
        heatmap_image,
        alpha=0.40
    )

    return heatmap_image, overlay


# ==========================================================
# 9. DISEASE EXPLANATION
# ==========================================================

def get_disease_details(disease):

    name = disease.replace("___", " - ").replace("__", " - ")
    name = name.replace("_", " ")

    is_healthy = "healthy" in disease.lower()

    if is_healthy:
        if LANG == "Tamil":
            return (
                name,
                "இந்தப் படத்தில் நோய் அறிகுறிகள் கண்டறியப்படவில்லை.",
                "வழக்கம்போல் தண்ணீர் ஊற்றி செடியைப் பராமரிக்கவும்.",
                "இலைகளைத் தொடர்ந்து கவனித்துப் பரிசோதிக்கவும்."
            )

        return (
            name,
            "The AI did not identify disease signs in this photo.",
            "Continue normal watering and plant care.",
            "Check your plant leaves regularly."
        )

    if LANG == "Tamil":
        return (
            name,
            "இந்தப் படத்தில் ஒரு குறிப்பிட்ட நோய் வகைக்கான அறிகுறிகள் இருக்கக்கூடும்.",
            "பாதிக்கப்பட்ட இலைகளைப் பரிசோதித்து வேளாண் நிபுணரிடம் ஆலோசனை பெறவும்.",
            "செடிகளுக்கு இடைவெளி விடவும். சுத்தமான கருவிகளைப் பயன்படுத்தவும். இலைகளைத் தொடர்ந்து கவனிக்கவும்."
        )

    return (
        name,
        "The AI found a possible match with a plant disease category.",
        "Inspect affected leaves and ask an agricultural expert for advice.",
        "Give plants enough space, use clean tools, and check leaves regularly."
    )


# ==========================================================
# 10. PDF REPORT
# ==========================================================

def create_pdf(result):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.darkgreen,
        fontSize=20,
        leading=25
    )

    story = [
        Paragraph("MY PLANT DOCTOR - PLANT CHECK REPORT", title_style),
        Spacer(1, 20),
        Paragraph(
            "Date: " + datetime.now().strftime("%d-%m-%Y %H:%M"),
            styles["Normal"]
        ),
        Spacer(1, 15),
        Paragraph("Prediction result", styles["Heading2"]),
        Paragraph(
            "Possible result: " + result["disease"].replace("_", " "),
            styles["Normal"]
        ),
        Paragraph(
            "AI match score: " + f'{result["confidence"]:.2f}%',
            styles["Normal"]
        ),
        Spacer(1, 15),
        Paragraph("Other possible matches", styles["Heading2"])
    ]

    table_data = [["Possible category", "Match score"]]

    for item in result["results"]:
        table_data.append([
            item["disease"].replace("_", " "),
            f'{item["confidence"]:.2f}%'
        ])

    table = Table(table_data, colWidths=[330, 130])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkgreen),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.extend([
        table,
        Spacer(1, 20),
        Paragraph("Important information", styles["Heading2"]),
        Paragraph(
            "This AI result is an educational suggestion only. "
            "It does not confirm a plant disease. Consult an agricultural "
            "expert before taking treatment decisions.",
            styles["Normal"]
        )
    ])

    document.build(story)
    buffer.seek(0)

    return buffer.getvalue()


# ==========================================================
# 11. SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.title("🌱 " + T["app"])
st.sidebar.caption(T["tagline"])
st.sidebar.divider()

navigation = [
    ("🏠 " + T["home"], "Home"),
    ("📷 " + T["check"], "Check My Plant"),
    ("📄 " + T["reports"], "My Reports"),
    ("📊 " + T["dashboard"], "My Dashboard"),
    ("🌦️ " + T["weather"], "Plant Care Check"),
    ("❓ " + T["help"], "Help")
]

for label, page_name in navigation:
    st.sidebar.button(
        label,
        key="nav_" + page_name.replace(" ", "_"),
        use_container_width=True,
        on_click=go_to,
        args=(page_name,)
    )

st.sidebar.divider()
st.sidebar.caption("AI Model: MobileNetV2")
st.sidebar.caption("15 plant disease categories")


# ==========================================================
# 12. HOME PAGE
# ==========================================================

page = st.session_state.page

if page == "Home":

    st.title("🌱 " + T["welcome"])
    st.subheader(T["tagline"])
    st.write(T["intro"])
    st.info(T["home_info"])

    st.header(T["what"])

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f'<div class="card"><h2>📷</h2>'
            f'<h3>{T["check"]}</h3>'
            f'<p>{T["check_desc"]}</p></div>',
            unsafe_allow_html=True
        )

        st.button(
            "📷 " + T["check"],
            key="home_check",
            use_container_width=True,
            on_click=go_to,
            args=("Check My Plant",)
        )

    with col2:
        st.markdown(
            f'<div class="card"><h2>📄</h2>'
            f'<h3>{T["reports"]}</h3>'
            f'<p>{T["reports_desc"]}</p></div>',
            unsafe_allow_html=True
        )

        st.button(
            "📄 " + T["reports"],
            key="home_reports",
            use_container_width=True,
            on_click=go_to,
            args=("My Reports",)
        )

    col3, col4 = st.columns(2)

    with col3:
        st.markdown(
            f'<div class="card"><h2>📊</h2>'
            f'<h3>{T["dashboard"]}</h3>'
            f'<p>{T["dashboard_desc"]}</p></div>',
            unsafe_allow_html=True
        )

        st.button(
            "📊 " + T["dashboard"],
            key="home_dashboard",
            use_container_width=True,
            on_click=go_to,
            args=("My Dashboard",)
        )

    with col4:
        st.markdown(
            f'<div class="card"><h2>🌦️</h2>'
            f'<h3>{T["weather"]}</h3>'
            f'<p>{T["weather_desc"]}</p></div>',
            unsafe_allow_html=True
        )

        st.button(
            "🌦️ " + T["weather"],
            key="home_weather",
            use_container_width=True,
            on_click=go_to,
            args=("Plant Care Check",)
        )

    st.divider()
    st.header(T["help_title"])

    for step in T["help_steps"]:
        st.write(step)


# ==========================================================
# 13. CHECK MY PLANT PAGE
# ==========================================================

elif page == "Check My Plant":

    st.title("📷 " + T["check"])
    st.subheader(T["upload_title"])
    st.write(T["upload_help"])
    st.info(T["photo_tip"])

    uploaded_file = st.file_uploader(
        T["upload"],
        type=["jpg", "jpeg", "png"],
        key="plant_photo"
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption=T["upload_title"],
                use_container_width=True
            )

            st.caption(
                f'{T["image_size"]}: {image.width} × {image.height}'
            )

            if st.button(
                "🔍 " + T["detect"],
                key="detect_plant",
                use_container_width=True
            ):

                if not model_ready:
                    st.error(T["error_model"])

                else:
                    with st.spinner(T["checking"]):

                        try:
                            results = predict_image(image)
                            best = results[0]

                            # Generate Grad-CAM for the top prediction.
                            gradcam_heatmap = None
                            gradcam_overlay = None
                            gradcam_error = None

                            try:
                                best_index = class_names.index(
                                    best["disease"]
                                )

                                gradcam_heatmap, gradcam_overlay = (
                                    generate_gradcam(
                                        image,
                                        best_index
                                    )
                                )

                            except Exception as error:
                                gradcam_error = str(error)

                            st.session_state.last_result = {
                                "disease": best["disease"],
                                "confidence": best["confidence"],
                                "results": results,
                                "image_name": uploaded_file.name,
                                "heatmap": gradcam_heatmap,
                                "overlay": gradcam_overlay,
                                "gradcam_error": gradcam_error
                            }

                            save_result(
                                best["disease"],
                                best["confidence"],
                                uploaded_file.name
                            )

                            st.success(T["saved"])

                        except Exception as error:
                            st.error(T["error_predict"])
                            st.code(str(error))

        except Exception:
            st.error(T["error_predict"])

    # Display the saved result.
    result = st.session_state.last_result

    if result is not None:

        st.divider()
        st.header(T["result"])

        disease = result["disease"]
        confidence = result["confidence"]

        name, meaning, care, prevention = get_disease_details(
            disease
        )

        is_healthy = "healthy" in disease.lower()

        if is_healthy:
            st.success("🌿 " + T["healthy"])
        else:
            st.warning("⚠️ " + T["possible_disease"])

        st.subheader(name)

        st.metric(
            T["confidence"],
            f"{confidence:.2f}%"
        )

        st.progress(
            max(0.0, min(confidence / 100, 1.0))
        )

        st.caption(T["score_note"])

        # Confidence messages.
        if confidence < 60:

            st.error(
                "⚠️ " + T["low_title"] + "\n\n" + T["low"]
            )

        elif confidence < 80:

            st.warning(
                "🔎 " + T["medium_title"] + "\n\n" + T["medium"]
            )

        else:

            st.success(
                "✅ " + T["high_title"] + "\n\n" + T["high"]
            )

        st.divider()
        st.header(T["top"])

        for item in result["results"]:

            st.write(
                item["disease"].replace("_", " ")
            )

            st.progress(
                max(
                    0.0,
                    min(item["confidence"] / 100, 1.0)
                )
            )

            st.caption(
                f'{item["confidence"]:.2f}%'
            )

        st.divider()

        st.subheader("📖 " + T["meaning"])
        st.write(meaning)

        st.subheader("💚 " + T["care"])
        st.write(care)

        st.subheader("🛡️ " + T["prevention"])
        st.write(prevention)

        # --------------------------------------------------
        # GRAD-CAM EXPLANATION
        # --------------------------------------------------

        st.divider()
        st.header("🔥 " + T["grad"])
        st.info(T["grad_info"])

        if result["heatmap"] is not None:

            image_col1, image_col2 = st.columns(2)

            with image_col1:
                st.image(
                    result["heatmap"],
                    caption=T["heatmap"],
                    use_container_width=True
                )

            with image_col2:
                st.image(
                    result["overlay"],
                    caption=T["overlay"],
                    use_container_width=True
                )

            st.caption(T["grad_note"])

        else:

            st.warning(T["grad_error"])

            with st.expander("Technical details"):
                st.code(
                    result.get("gradcam_error") or
                    "No additional details available."
                )

        # --------------------------------------------------
        # PDF REPORT
        # --------------------------------------------------

        st.divider()
        st.subheader("📄 " + T["pdf"])
        st.caption(T["pdf_note"])

        try:
            pdf_bytes = create_pdf(result)

            st.download_button(
                label="📥 " + T["download_pdf"],
                data=pdf_bytes,
                file_name="plant_disease_report.pdf",
                mime="application/pdf",
                key="download_plant_pdf"
            )

        except Exception as error:
            st.error("Could not create the PDF report.")
            st.code(str(error))


# ==========================================================
# 14. MY REPORTS PAGE
# ==========================================================

elif page == "My Reports":

    st.title("📄 " + T["reports"])
    st.write(T["reports_intro"])

    history = read_history()

    if history.empty:

        st.info(T["no_reports"])

    else:

        display_df = history.copy()

        display_df["disease"] = display_df["disease"].str.replace(
            "_", " ", regex=False
        )

        display_df = display_df.rename(columns={
            "disease": T["disease"],
            "confidence": T["confidence"],
            "image_name": T["image"],
            "created_at": T["date"]
        })

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = display_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            T["download_csv"],
            data=csv_data,
            file_name="plant_check_history.csv",
            mime="text/csv",
            key="download_history_csv"
        )


# ==========================================================
# 15. DASHBOARD PAGE
# ==========================================================

elif page == "My Dashboard":

    st.title("📊 " + T["dashboard"])

    history = read_history()

    if history.empty:

        st.info(T["empty_dashboard"])

    else:

        total = len(history)

        healthy_total = history["disease"].str.contains(
            "healthy",
            case=False,
            na=False
        ).sum()

        disease_total = total - healthy_total
        average_score = history["confidence"].mean()

        col1, col2 = st.columns(2)
        col3, col4 = st.columns(2)

        col1.metric(T["total"], total)
        col2.metric(T["healthy_count"], int(healthy_total))
        col3.metric(T["disease_count"], int(disease_total))
        col4.metric(T["average"], f"{average_score:.2f}%")

        st.divider()
        st.subheader(T["summary"])

        chart_data = history["disease"].value_counts()

        chart_data.index = chart_data.index.str.replace(
            "_", " ", regex=False
        )

        st.bar_chart(chart_data)

        st.subheader(T["reports_intro"])

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )


# ==========================================================
# 16. PLANT CARE CHECK PAGE
# ==========================================================

elif page == "Plant Care Check":

    st.title("🌦️ " + T["weather"])
    st.write(T["weather_desc"])

    temperature = st.number_input(
        T["temperature"],
        min_value=0.0,
        max_value=60.0,
        value=28.0,
        step=1.0
    )

    humidity = st.slider(
        T["humidity"],
        min_value=0,
        max_value=100,
        value=70
    )

    if st.button(
        T["weather_button"],
        key="check_conditions",
        use_container_width=True
    ):

        score = 0

        if humidity >= 85:
            score += 50
        elif humidity >= 70:
            score += 30
        elif humidity >= 60:
            score += 15

        if 20 <= temperature <= 30:
            score += 30
        elif 15 <= temperature < 20 or 30 < temperature <= 35:
            score += 15

        score = min(score, 100)

        st.subheader(T["weather_result"])
        st.metric("Indicator", f"{score}/100")
        st.progress(score / 100)

        if score >= 70:
            st.error(T["weather_high"])
        elif score >= 40:
            st.warning(T["weather_medium"])
        else:
            st.success(T["weather_low"])

        st.caption(T["weather_note"])


# ==========================================================
# 17. HELP PAGE
# ==========================================================

elif page == "Help":

    st.title("❓ " + T["help"])
    st.header(T["help_title"])

    for step in T["help_steps"]:
        st.write(step)

    st.divider()
    st.header(T["photo_title"])

    for tip in T["photo_tips"]:
        st.write("• " + tip)

    st.divider()
    st.warning(T["disclaimer"])


# ==========================================================
# 18. FOOTER
# ==========================================================

st.divider()

st.markdown(
    f"<div style='text-align:center;color:gray;padding:15px;'>"
    f"🌱 <b>{T['app']}</b><br>{T['footer']}</div>",
    unsafe_allow_html=True
)
