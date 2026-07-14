import json
import logging
from typing import Dict, List, Any, Optional

# Loglama ayarları
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


class DentexJSONParser:
    """
    DENTEX 2023 veri setinin JSON etiketlerini okuyarak,
    manuel IoU ve NumPy işlemleri için optimize edilmiş Dictionary yapısına çevirir.
    """

    # UI ve Klinik Raporlama için İngilizce -> Türkçe çeviri sözlüğü
    PATHOLOGY_MAPPING: Dict[str, str] = {
        "Caries": "Çürük",
        "Deep Caries": "Derin Çürük",
        "Periapical Lesions": "Periapikal Lezyon",
        "Impacted Teeth": "Gömülü Diş"
    }

    def __init__(self, json_path: str):
        self.json_path = json_path
        # Ana veri yapısı: { "image_name.jpg": [ {bbox, fdi, pathology}, ... ] }
        self.parsed_data: Dict[str, List[Dict[str, Any]]] = {}

    def _validate_bbox(self, bbox: List[float], img_width: int, img_height: int) -> bool:
        """
        Kutu koordinatlarının geçerliliğini kontrol eder (Negatif değer, dışa taşma).
        Format beklenen: [x_min, y_min, width, height]
        """
        if len(bbox) != 4:
            return False

        x, y, w, h = bbox
        if x < 0 or y < 0 or w <= 0 or h <= 0:
            logging.warning(f"Geçersiz koordinat veya boyut: {bbox}")
            return False

        if (x + w) > img_width or (y + h) > img_height:
            logging.warning(f"Görüntü dışına taşan bounding box: {bbox}")
            return False

        return True

    def parse_file(self) -> Dict[str, List[Dict[str, Any]]]:
        """JSON dosyasını okur, doğrular ve bellek dostu formata dönüştürür."""
        try:
            with open(self.json_path, 'r', encoding='utf-8') as file:
                raw_data = json.load(file)
        except FileNotFoundError:
            logging.error(f"JSON dosyası bulunamadı: {self.json_path}")
            return {}
        except json.JSONDecodeError:
            logging.error(f"Bozuk JSON formatı: {self.json_path}")
            return {}

        # DENTEX/COCO hiyerarşisini indeksleme
        images_info = {img['id']: img for img in raw_data.get('images', [])}
        categories = {cat['id']: cat['name'] for cat in raw_data.get('categories', [])}

        for ann in raw_data.get('annotations', []):
            img_id = ann.get('image_id')
            img_meta = images_info.get(img_id)

            if not img_meta:
                continue

            img_name = img_meta['file_name']
            bbox = ann.get('bbox', [])

            # Aşama 2 Kabul Kriteri: Veri Doğrulama (Edge-case kontrolleri)
            if not self._validate_bbox(bbox, img_meta['width'], img_meta['height']):
                continue

            # Kategori eşleştirmeleri (DENTEX özel hiyerarşisi varsayılarak)
            # Not: Gerçek JSON yapısına göre category_id alanları güncellenebilir.
            fdi_number = ann.get('category_id_2', "Unknown")
            pathology_en = categories.get(ann.get('category_id_3', -1), "Unknown")

            # Listeye ekle
            if img_name not in self.parsed_data:
                self.parsed_data[img_name] = []

            self.parsed_data[img_name].append({
                "bbox": bbox,  # [x, y, w, h]
                "fdi": fdi_number,
                "pathology_en": pathology_en,
                "pathology_tr": self.PATHOLOGY_MAPPING.get(pathology_en, "Bilinmeyen Teşhis")
            })

        logging.info(f"Başarıyla ayrıştırılan benzersiz görüntü sayısı: {len(self.parsed_data)}")
        return self.parsed_data


# --- AŞAMA 2 KABUL KRİTERİ TEST BLOKU ---
if __name__ == "__main__":
    # Test için mock bir JSON dosyası yaratıp fonksiyonu deniyoruz.
    mock_json_content = {
        "images": [
            {"id": 1, "file_name": "hasta_001.jpg", "width": 1000, "height": 500},
            {"id": 2, "file_name": "hasta_002.jpg", "width": 800, "height": 600}
        ],
        "categories": [
            {"id": 10, "name": "Caries"},
            {"id": 11, "name": "Impacted Teeth"}
        ],
        "annotations": [
            # Doğru veri
            {"id": 101, "image_id": 1, "bbox": [50, 50, 100, 100], "category_id_2": 48, "category_id_3": 11},
            # Hatalı Veri (Negatif Koordinat - filtrelenmeli)
            {"id": 102, "image_id": 1, "bbox": [-10, 50, 100, 100], "category_id_2": 37, "category_id_3": 10},
            # Hatalı Veri (Görüntü dışına taşma - filtrelenmeli)
            {"id": 103, "image_id": 2, "bbox": [750, 500, 200, 200], "category_id_2": 11, "category_id_3": 10}
        ]
    }

    with open("mock_test.json", "w") as f:
        json.dump(mock_json_content, f)

    parser = DentexJSONParser("mock_test.json")
    parsed_dict = parser.parse_file()

    print("\n--- Parsed Dictionary Sonucu ---")
    print(json.dumps(parsed_dict, indent=2, ensure_ascii=False))