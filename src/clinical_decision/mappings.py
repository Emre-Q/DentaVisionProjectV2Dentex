from typing import Dict, Any

# İngilizce Patoloji -> Türkçe Bilgiler ve Risk Yönetimi
CLINICAL_KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    "Caries": {
        "tr_name": "Başlangıç/Orta Seviye Çürük",
        "risk_level": "Orta",
        "suggestion": "Restoratif tedavi (dolgu) planlaması önerilir. Radyografik ve klinik muayene ile lezyon derinliği teyit edilmelidir."
    },
    "Deep Caries": {
        "tr_name": "Derin Çürük",
        "risk_level": "Yüksek (Acil)",
        "suggestion": "Pulpa odasına yakınlık gözlenmektedir. Endodontik değerlendirme (kanal tedavisi) veya kuafaj gerekebilir. Vitalite testi önerilir."
    },
    "Periapical Lesions": {
        "tr_name": "Periapikal Lezyon",
        "risk_level": "Yüksek",
        "suggestion": "Kök ucunda radyolüsensi mevcut. İlgili dişe endodontik tedavi (kanal tedavisi) veya apikal rezeksiyon değerlendirilmelidir."
    },
    "Impacted Teeth": {
        "tr_name": "Gömülü Diş",
        "risk_level": "Düşük/Orta",
        "suggestion": "Çevre dokulara ve komşu diş köklerine baskı durumu klinik olarak değerlendirilmeli. Gerekli görülürse cerrahi çekim planlanabilir."
    },
    "Healthy Tooth": {
        "tr_name": "Sağlıklı Diş Buluntusu",
        "risk_level": "Yok",
        "suggestion": "Rutin kontrole devam ediniz."
    }
}