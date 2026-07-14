import streamlit as st
import requests
import cv2
import numpy as np
from PIL import Image
import io

# --- AYARLAR VE SABİTLER ---
API_URL = "http://127.0.0.1:8000/predict"
API_KEY = "dentavision_secret_key_2026"

# Sayfa Yapılandırması (Geniş ekran modu)
st.set_page_config(
    page_title="Dentavision CDSS",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Renk Yönetimi (Aşama 7 ile senkronize)
COLOR_MAP = {
    "Caries": (255, 165, 0),          # Turuncu
    "Deep Caries": (255, 0, 0),       # Kırmızı
    "Periapical Lesions": (255, 0, 255), # Mor
    "Impacted Teeth": (255, 255, 0),  # Sarı
    "Healthy Tooth": (0, 255, 0)      # Yeşil
}

def draw_boxes_on_image(image: Image.Image, predictions: list) -> Image.Image:
    """API'den gelen JSON koordinatlarını orijinal resim üzerine çizer."""
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    for pred in predictions:
        x1, y1, x2, y2 = map(int, pred["bbox"])
        pathology = pred.get("pathology", "Healthy Tooth")
        fdi = pred.get("fdi", "")
        conf = pred.get("conf", 0.0)
        
        color = COLOR_MAP.get(pathology, (255, 255, 255))
        
        # Bounding Box
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), color, 3)
        
        # Etiket ve Arka Plan
        label = f"{fdi} - {pathology} (%{conf*100:.0f})"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(img_cv, (x1, y1 - h - 10), (x1 + w, y1), color, -1)
        cv2.putText(img_cv, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
    return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

# --- SAYFA TASARIMI (UI) ---
st.title("🦷 Dentavision Klinik Karar Destek Sistemi")
st.markdown("Panoramik dental röntgenlerinizi yükleyerek yapay zeka destekli ön değerlendirme raporu alabilirsiniz.")

# Sayfayı iki kolona böl
col_input, col_result = st.columns([1, 2])

with col_input:
    st.header("📋 Hasta Bilgileri ve Veri Girişi")
    
    with st.form("patient_form"):
        patient_name = st.text_input("Hasta Adı Soyadı", placeholder="Örn: Ahmet Yılmaz")
        
        col_age, col_gender = st.columns(2)
        with col_age:
            patient_age = st.text_input("Yaş", placeholder="Örn: 45")
        with col_gender:
            patient_gender = st.selectbox("Cinsiyet", ["Erkek", "Kadın", "Belirtmek İstemiyor"])
            
        uploaded_file = st.file_uploader("Panoramik Röntgen (OPG) Yükle", type=["jpg", "jpeg", "png"])
        
        submit_button = st.form_submit_button("🚀 Yapay Zeka Analizini Başlat")

# Form gönderildiğinde çalışacak blok
if submit_button:
    if uploaded_file is None:
        st.error("Lütfen analize başlamadan önce bir röntgen görüntüsü yükleyin.")
    else:
        with col_result:
            with st.spinner('Yapay Zeka röntgeni analiz ediyor, lütfen bekleyin...'):
                try:
                    # 1. Resmi API'ye göndermek üzere hazırla
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    data = {
                        "patient_name": patient_name if patient_name else "Bilinmiyor",
                        "patient_age": patient_age if patient_age else "-",
                        "patient_gender": patient_gender
                    }
                    headers = {"X-API-Key": API_KEY}
                    
                    # 2. FastAPI'ye POST İsteği At
                    response = requests.post(API_URL, files=files, data=data, headers=headers)
                    
                    if response.status_code == 200:
                        result_json = response.json()
                        
                        st.success("Analiz Başarıyla Tamamlandı!")
                        
                        # 3. Sonuçları Çiz ve Ekrana Bas
                        original_image = Image.open(uploaded_file)
                        drawn_image = draw_boxes_on_image(original_image, result_json.get("predictions", []))
                        
                        st.image(drawn_image, caption="AI Tespit Sonuçları (Bounding Boxes)", use_container_width=True)
                        
                        # 4. Türkçe Klinik Raporu Bas (Aşama 8'den gelen rapor)
                        st.markdown("### 📄 Tıbbi Ön Değerlendirme Raporu")
                        st.info(result_json.get("clinical_report", "Rapor oluşturulamadı."))
                        
                    elif response.status_code == 403:
                        st.error("Yetkisiz Erişim: API Anahtarı Hatalı.")
                    else:
                        st.error(f"Sunucu Hatası: {response.status_code} - {response.text}")
                        
                except requests.exceptions.ConnectionError:
                    st.error("API Sunucusuna ulaşılamıyor. FastAPI'nin (uvicorn) çalıştığından emin olun.")