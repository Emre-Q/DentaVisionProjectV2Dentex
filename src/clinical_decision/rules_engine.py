import logging
from typing import List, Dict, Any
import sys
import os

# SystemConfig'den yasal uyarıyı almak için (Testlerde hata vermemesi için fallback eklendi)
try:
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from configs.system_config import SystemConfig
    DISCLAIMER = SystemConfig.CLINICAL_WARNING
except ImportError:
    DISCLAIMER = "YASAL UYARI: Bu sistem yalnızca klinik karar destek amacıyla geliştirilmiştir. Nihai tanı hekime aittir."

from .mappings import CLINICAL_KNOWLEDGE_BASE

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class ClinicalDecisionEngine:
    """
    Model çıktılarını alarak tıbbi kurallar çerçevesinde risk analizi yapan 
    ve Türkçe Klinik Rapor üreten Karar Destek motoru.
    """

    def _determine_patient_risk(self, predictions: List[Dict[str, Any]]) -> str:
        """Tüm bulguları tarayarak hastanın genel ağız içi aciliyet durumunu belirler."""
        if not predictions:
            return "Risk Bulunmadı"
            
        risk_scores = []
        for pred in predictions:
            pathology = pred.get("pathology", "Healthy Tooth")
            risk = CLINICAL_KNOWLEDGE_BASE.get(pathology, {}).get("risk_level", "Bilinmiyor")
            
            if "Acil" in risk or "Yüksek" in risk:
                return "KRİTİK (Öncelikli Müdahale Gerekiyor)"
            elif "Orta" in risk:
                risk_scores.append(2)
            elif "Düşük" in risk:
                risk_scores.append(1)
                
        if sum(risk_scores) > 4:
            return "ORTA-İLERİ SEVİYE (Kapsamlı Tedavi Planlaması Gerekiyor)"
        elif sum(risk_scores) > 0:
            return "ORTA SEVİYE (Rutin Tedavi)"
            
        return "Düşük Risk"

    def generate_clinical_report(self, inference_results: Dict[str, Any], patient_info: Dict[str, str] = None) -> str:
        """
        Tahmin motorundan (Inference Engine) gelen sonuçları biçimlendirerek
        okunabilir, yapılandırılmış bir Türkçe Markdown raporu oluşturur.
        """
        predictions = inference_results.get("predictions", [])
        missing_teeth = inference_results.get("missing_teeth", [])
        
        # 1. Hasta Bilgileri ve Genel Risk Durumu
        report = []
        report.append("--- DENTAVISION KLİNİK ÖN DEĞERLENDİRME RAPORU ---")
        
        if patient_info:
            report.append(f"\nHasta Adı: {patient_info.get('name', 'Bilinmiyor')}")
            report.append(f"Yaş/Cinsiyet: {patient_info.get('age', '-')} / {patient_info.get('gender', '-')}")
            
        overall_risk = self._determine_patient_risk(predictions)
        report.append(f"\n[ GENEL RİSK DURUMU ]: {overall_risk}")
        
        # 2. Radyografik Bulgular ve Tedavi Önerileri
        report.append("\n[ TESPİT EDİLEN PATOLOJİK BULGULAR ]")
        if not predictions:
            report.append("> Tespit edilen belirgin bir patoloji bulunmamaktadır.")
        else:
            for pred in predictions:
                fdi = pred.get('fdi', 'Bilinmeyen Diş')
                pathology_en = pred.get('pathology', '')
                conf = pred.get('conf', 0.0)
                
                kbase = CLINICAL_KNOWLEDGE_BASE.get(pathology_en, {})
                tr_name = kbase.get("tr_name", pathology_en)
                risk = kbase.get("risk_level", "-")
                suggestion = kbase.get("suggestion", "-")
                
                report.append(f"\n- Diş No: {fdi} | {tr_name} (Güven Skoru: %{conf*100:.1f})")
                report.append(f"  Risk Seviyesi : {risk}")
                report.append(f"  Tedavi Önerisi: {suggestion}")

        # 3. Eksik Diş Analizi
        report.append("\n[ EKSİK DİŞ ANALİZİ ]")
        if not missing_teeth:
            report.append("> Tüm daimi dişler mevcut görünmektedir.")
        else:
            report.append(f"> Tespit Edilemeyen / Eksik Diş Numaraları: {', '.join(map(str, missing_teeth))}")

        # 4. Yasal Etik Uyarı (Zorunlu)
        report.append("\n" + "="*50)
        report.append(DISCLAIMER)
        report.append("="*50)

        return "\n".join(report)

# --- AŞAMA 8 KABUL KRİTERİ TEST BLOKU ---
if __name__ == "__main__":
    # Aşama 7'den çıktığını varsaydığımız Mock (Sahte) Inference sonucu
    mock_inference_results = {
        "predictions": [
            {"bbox": [100, 100, 200, 200], "fdi": 48, "pathology": "Impacted Teeth", "conf": 0.92},
            {"bbox": [300, 300, 400, 400], "fdi": 37, "pathology": "Deep Caries", "conf": 0.88}
        ],
        "missing_teeth": [18, 28, 47]
    }
    
    mock_patient = {"name": "Ahmet Yılmaz", "age": "45", "gender": "Erkek"}

    engine = ClinicalDecisionEngine()
    final_report = engine.generate_clinical_report(mock_inference_results, mock_patient)
    
    print(final_report)