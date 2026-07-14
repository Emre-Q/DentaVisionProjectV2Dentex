import os

class SystemConfig:
    """Proje genelinde kullanılacak statik ayarlar ve hukuki uyarılar."""
    
    # Hukuki ve Etik Uyarı (PDF Raporlarında ve API'de kullanılacak)
    CLINICAL_WARNING = (
        "YASAL UYARI: Bu sistem yalnızca klinik karar destek amacıyla geliştirilmiştir. "
        "Nihai tanı ve tedavi planlaması diş hekiminin sorumluluğundadır. "
        "Yapay zeka analizleri %100 doğruluk garantisi vermez."
    )
    
    # Dizin Yolları (İleride path hatası almamak için merkezi yönetim)
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
    DATASET_YAML_PATH = os.path.join(PROCESSED_DATA_DIR, "dataset.yaml")