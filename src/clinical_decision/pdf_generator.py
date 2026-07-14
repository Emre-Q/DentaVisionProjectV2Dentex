import os
import datetime
import logging
from typing import List, Dict, Any
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm

# Aşama 0'da belirlediğimiz Yasal Uyarıyı çek
try:
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from configs.system_config import SystemConfig
    DISCLAIMER = SystemConfig.CLINICAL_WARNING
except ImportError:
    DISCLAIMER = "YASAL UYARI: Bu sistem yalnızca klinik karar destek amacıyla geliştirilmiştir. Nihai tanı hekime aittir."

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class MedicalPDFGenerator:
    """
    Klinik standartlara uygun, Türkçe karakter destekli ve dinamik tablolu 
    PDF Karar Destek Raporu üreticisi (ReportLab Platypus mimarisi).
    """
    
    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()

    def _setup_custom_styles(self):
        """Türkçe karakterleri ve tıbbi rapor formatını destekleyen özel metin stilleri."""
        self.styles.add(ParagraphStyle(
            name='ReportTitle',
            parent=self.styles['Heading1'],
            fontSize=16,
            spaceAfter=15,
            textColor=colors.HexColor("#1e3d59"), # Medikal Mavi
            alignment=1 # Ortala
        ))
        self.styles.add(ParagraphStyle(
            name='Disclaimer',
            parent=self.styles['Normal'],
            fontSize=9,
            textColor=colors.HexColor("#c00000"), # Uyarı Kırmızısı
            alignment=1,
            spaceBefore=20
        ))

    def create_report(
        self, 
        patient_info: Dict[str, str], 
        predictions: List[Dict[str, Any]], 
        missing_teeth: List[int],
        overall_risk: str,
        image_path: str = None,
        output_filename: str = "klinik_rapor.pdf"
    ) -> str:
        """PDF dosyasını oluşturur ve diske kaydeder."""
        
        filepath = os.path.join(self.output_dir, output_filename)
        doc = SimpleDocTemplate(
            filepath, 
            pagesize=A4,
            rightMargin=2*cm, leftMargin=2*cm,
            topMargin=2*cm, bottomMargin=2*cm
        )
        
        # PDF'e eklenecek parçalar listesi
        elements = []

        # 1. Başlık
        elements.append(Paragraph("DENTAVISION YAPAY ZEKA KLİNİK ÖN DEĞERLENDİRME RAPORU", self.styles['ReportTitle']))
        elements.append(Paragraph(f"<b>Rapor Tarihi:</b> {datetime.datetime.now().strftime('%d.%m.%Y %H:%M')}", self.styles['Normal']))
        elements.append(Spacer(1, 0.5*cm))

        # 2. Hasta ve Doktor Bilgileri (Tablo)
        patient_data = [
            ["Hasta Adı Soyadı", patient_info.get("name", "Bilinmiyor")],
            ["Yaş / Cinsiyet", f"{patient_info.get('age', '-')} / {patient_info.get('gender', '-')}"]
        ]
        
        patient_table = Table(patient_data, colWidths=[5*cm, 10*cm])
        patient_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor("#f0f0f0")),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('BOX', (0, 0), (-1, -1), 1, colors.grey),
            ('INNERGRID', (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ]))
        elements.append(patient_table)
        elements.append(Spacer(1, 1*cm))

        # 3. Görsel (Röntgen Çıktısı)
        if image_path and os.path.exists(image_path):
            elements.append(Paragraph("<b>Radyografik İnceleme (AI Tespit Çizimleri):</b>", self.styles['Normal']))
            elements.append(Spacer(1, 0.2*cm))
            
            img = RLImage(image_path, width=15*cm, height=8*cm, kind='proportional')
            elements.append(img)
            elements.append(Spacer(1, 1*cm))

        # 4. Yapay Zeka Bulguları (Detaylı Tablo)
        elements.append(Paragraph("<b>Yapay Zeka Patoloji Tespitleri:</b>", self.styles['Normal']))
        elements.append(Spacer(1, 0.2*cm))

        table_data = [["FDI", "Patoloji Sınıfı", "Güven Skoru", "Risk Seviyesi"]] # Başlıklar
        
        if not predictions:
            table_data.append(["-", "Belirgin patoloji tespit edilemedi", "-", "-"])
        else:
            for pred in predictions:
                fdi = str(pred.get("fdi", "-"))
                # Frontend için mappings'den Türkçe çekilmiş hali buraya gelebilir.
                path = pred.get("pathology", "-") 
                conf = f"%{pred.get('conf', 0.0) * 100:.1f}"
                
                # Risk renklendirmesi için basit mantık
                risk = "Yüksek" if "Deep" in path or "Periapical" in path else "Orta"
                table_data.append([fdi, path, conf, risk])
                
        # Tablo Stili
        findings_table = Table(table_data, colWidths=[2*cm, 7*cm, 3*cm, 3*cm])
        findings_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1e3d59")), # Başlık arka planı
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),          # Başlık metin rengi
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        elements.append(findings_table)
        elements.append(Spacer(1, 0.5*cm))

        # 5. Eksik Dişler ve Genel Risk
        elements.append(Paragraph(f"<b>Eksik/Tespit Edilemeyen Dişler:</b> {', '.join(map(str, missing_teeth)) if missing_teeth else 'Yok'}", self.styles['Normal']))
        elements.append(Paragraph(f"<b>Klinik Risk Durumu:</b> {overall_risk}", self.styles['Normal']))
        elements.append(Spacer(1, 1.5*cm))

        # 6. Yasal Uyarı (Aşama 0'dan gelen zorunlu KVKK/Tıbbi uyarı)
        elements.append(Paragraph(DISCLAIMER, self.styles['Disclaimer']))

        # PDF'i derle ve kaydet
        doc.build(elements)
        logging.info(f"PDF Raporu başarıyla oluşturuldu: {filepath}")
        return filepath


# --- AŞAMA 11 KABUL KRİTERİ TEST BLOKU ---
if __name__ == "__main__":
    import cv2
    import numpy as np
    
    # Test için geçici bir siyah "röntgen" resmi üretip diske kaydedelim
    mock_image = np.zeros((300, 600, 3), dtype=np.uint8)
    cv2.putText(mock_image, "RONTGEN GORUNTUSU SIMULASYONU", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    mock_image_path = "mock_xray.jpg"
    cv2.imwrite(mock_image_path, mock_image)

    # Örnek Veriler
    mock_patient = {"name": "Ahmet Yılmaz", "age": "45", "gender": "Erkek"}
    mock_preds = [
        {"fdi": 48, "pathology": "Gömülü Diş (Impacted)", "conf": 0.95},
        {"fdi": 37, "pathology": "Derin Çürük (Deep Caries)", "conf": 0.88}
    ]
    mock_missing = [18, 28, 47]
    mock_risk = "KRİTİK (Öncelikli Müdahale Gerekiyor)"

    # PDF Üretimi
    pdf_motoru = MedicalPDFGenerator(output_dir="outputs")
    uretilen_dosya = pdf_motoru.create_report(
        patient_info=mock_patient,
        predictions=mock_preds,
        missing_teeth=mock_missing,
        overall_risk=mock_risk,
        image_path=mock_image_path,
        output_filename="test_raporu.pdf"
    )

    print(f"\n[BAŞARILI] Rapor oluşturuldu. Lütfen '{uretilen_dosya}' dosyasını açıp kontrol edin.")