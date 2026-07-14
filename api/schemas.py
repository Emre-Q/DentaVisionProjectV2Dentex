from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class PatientInfo(BaseModel):
    """Frontend'den gelecek hasta bilgileri şeması."""
    name: str = Field(..., example="Ahmet Yılmaz", description="Hastanın Adı Soyadı")
    age: str = Field(..., example="45", description="Hastanın Yaşı")
    gender: str = Field(..., example="Erkek", description="Hastanın Cinsiyeti")

class PredictionBox(BaseModel):
    """Tek bir diş tespitinin JSON şeması."""
    bbox: List[float] = Field(..., example=[100.5, 200.1, 150.0, 250.5])
    fdi: int = Field(..., example=48)
    pathology: str = Field(..., example="Deep Caries")
    conf: float = Field(..., example=0.92)

class InferenceResponse(BaseModel):
    """API'nin Frontend'e döneceği nihai JSON şeması."""
    status: str = Field(..., example="success")
    predictions: List[PredictionBox]
    missing_teeth: List[int] = Field(..., example=[18, 28, 38, 48])
    clinical_report: str = Field(..., description="Türkçe tıbbi Markdown raporu")