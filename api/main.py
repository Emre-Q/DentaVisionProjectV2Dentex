import os
import sys
import cv2
import numpy as np
import logging
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Security, Form
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

# Proje kök dizinini sisteme ekle
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.model_engine.inference import DentalInferenceEngine
from src.clinical_decision.rules_engine import ClinicalDecisionEngine
from api.schemas import InferenceResponse, PatientInfo

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# --- GÜVENLİK AYARLARI ---
API_KEY = "dentavision_secret_key_2026"
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def get_api_key(api_key_header: str = Security(api_key_header)):
    if api_key_header == API_KEY:
        return api_key_header
    raise HTTPException(status_code=403, detail="Yetkisiz Erişim: Geçersiz API Anahtarı")

# --- FASTAPI UYGULAMASI ---
app = FastAPI(
    title="Dentavision CDSS API",
    description="Diş Hekimleri İçin Yapay Zeka Destekli Klinik Karar Destek Sistemi",
    version="1.0.0"
)

# CORS (Frontend'in API'ye erişebilmesi için gerekli)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Production'da Streamlit sunucusunun IP'si yazılır
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- YAPAY ZEKA MOTORLARININ BAŞLATILMASI ---
# Not: Sunucu ayağa kalkarken model bir kez RAM'e yüklenir (Cold Start engellenir).
try:
    inference_engine = DentalInferenceEngine(model_path="runs/train/best.pt")
    decision_engine = ClinicalDecisionEngine()
    logging.info("Yapay Zeka Motorları Başarıyla Yüklendi.")
except Exception as e:
    logging.error(f"Motorlar yüklenirken hata: {e}")


@app.get("/", tags=["Health Check"])
async def root():
    """Sunucunun ayakta olup olmadığını kontrol eder."""
    return {"message": "Dentavision API Çalışıyor", "status": "Online"}


@app.post("/predict", response_model=InferenceResponse, tags=["AI Inference"])
async def predict(
    file: UploadFile = File(...),
    patient_name: str = Form("Bilinmiyor"),
    patient_age: str = Form("-"),
    patient_gender: str = Form("-"),
    api_key: str = Depends(get_api_key)
):
    """
    Röntgen görüntüsünü ve hasta bilgilerini alır, YOLO ile analiz eder, 
    karar destek motorundan geçirir ve Türkçe raporla birlikte döndürür.
    """
    # 1. Dosya Türü Kontrolü
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Lütfen geçerli bir görüntü dosyası yükleyin.")

    try:
        # 2. Görüntüyü RAM'de Byte -> NumPy Matrisine Çevirme (Diske yazmadan)
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError("Görüntü çözülemedi.")

        # 3. AI Tahmin Motoru (Aşama 7)
        # Not: Gerçek model ağırlığı yoksa test için boş döner.
        inference_result = inference_engine.run_inference(image)

        # 4. Klinik Karar Destek Motoru (Aşama 8)
        patient_info = {"name": patient_name, "age": patient_age, "gender": patient_gender}
        clinical_report = decision_engine.generate_clinical_report(inference_result, patient_info)

        # 5. API Yanıtı Oluşturma (Pydantic validasyonu ile)
        return InferenceResponse(
            status="success",
            predictions=inference_result.get("predictions", []),
            missing_teeth=inference_result.get("missing_teeth", []),
            clinical_report=clinical_report
        )

    except Exception as e:
        logging.error(f"İşlem sırasında hata: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Sunucu İçi Hata: {str(e)}")
