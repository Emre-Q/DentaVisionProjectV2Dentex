import cv2
import numpy as np
import logging
from typing import List, Dict, Any, Tuple
from ultralytics import YOLO
import sys
import os

# Aşama 6'daki kendi IoU fonksiyonumuzu kullanmak için yolu ekle
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.evaluation.matrix_ops import calculate_iou_matrix

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class DentalInferenceEngine:
    """
    Klinik raporlama standartlarına uygun, çakışma (overlap) kontrollü 
    ve eksik diş analizine sahip üretim (production) seviyesi tahmin motoru.
    """
    
    # Yetişkin diş hekimliği FDI haritası (Statik Küme)
    STANDARD_ADULT_FDI = set(
        list(range(11, 19)) + list(range(21, 29)) + 
        list(range(31, 39)) + list(range(41, 49))
    )

    # Renk Yönetimi (Frontend için kutu renkleri - BGR formatında)
    COLOR_MAP = {
        "Caries": (0, 165, 255),          # Turuncu
        "Deep Caries": (0, 0, 255),       # Kırmızı (Acil)
        "Periapical Lesions": (255, 0, 255), # Mor
        "Impacted Teeth": (0, 255, 255),  # Sarı
        "Healthy Tooth": (0, 255, 0)      # Yeşil
    }

    def __init__(self, model_path: str, conf_threshold: float = 0.5, overlap_iou_threshold: float = 0.75):
        """
        Args:
            model_path: Eğitilmiş YOLO ağırlık dosyasının yolu (best.pt)
            conf_threshold: Bu skorun altındaki tahminler çöpe atılır.
            overlap_iou_threshold: İki farklı dişin aynı yeri kaplama limiti.
        """
        self.conf_threshold = conf_threshold
        self.overlap_iou_threshold = overlap_iou_threshold
        # Not: Gerçek kullanımda YOLO(model_path) yüklenir. 
        # Test bloğunda patlamaması için None bırakıyoruz, run_inference'da mocklayacağız.
        try:
            self.model = YOLO(model_path)
        except Exception:
            self.model = None

    def _medical_overlap_filter(self, predictions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Aynı piksellerde üst üste binen farklı diş numaralarını eler.
        NumPy kullanarak düşük seviyeli matris kesişimlerini analiz eder.
        """
        if not predictions:
            return []

        # Önce Güven Skoruna (conf) göre büyükten küçüğe sırala (Greedy NMS)
        predictions.sort(key=lambda x: x.get("conf", 0.0), reverse=True)
        
        boxes = np.array([p["bbox"] for p in predictions])
        iou_matrix = calculate_iou_matrix(boxes, boxes)
        
        keep_indices = set(range(len(predictions)))
        
        for i in range(len(predictions)):
            if i not in keep_indices:
                continue
            for j in range(i + 1, len(predictions)):
                if j not in keep_indices:
                    continue
                
                # Eğer iki kutu fiziksel olarak aşırı örtüşüyorsa
                if iou_matrix[i, j] > self.overlap_iou_threshold:
                    # Ve eğer bunlar FDI numarası olan iki nesneyse (Farklı numaralarsa saçmadır, biri silinmeli)
                    if "fdi" in predictions[i] and "fdi" in predictions[j]:
                        logging.debug(f"Çakışma tespit edildi: {predictions[i]['fdi']} ve {predictions[j]['fdi']}. Düşük skorlu olan siliniyor.")
                        keep_indices.remove(j) # j, conf olarak daha düşük olduğu için silinir

        filtered_preds = [predictions[i] for i in sorted(list(keep_indices))]
        return filtered_preds

    def analyze_missing_teeth(self, detected_fdis: List[int]) -> List[int]:
        """Tespit edilen FDI numaralarını baz alarak eksik dişleri hesaplar."""
        detected_set = set(detected_fdis)
        missing_set = self.STANDARD_ADULT_FDI - detected_set
        return sorted(list(missing_set))

    def draw_results(self, image: np.ndarray, predictions: List[Dict[str, Any]]) -> np.ndarray:
        """Sonuçları uygun renk yönetimi ve kalınlıklarla resim üzerine çizer."""
        img_drawn = image.copy()
        
        for pred in predictions:
            x1, y1, x2, y2 = map(int, pred["bbox"])
            pathology = pred.get("pathology", "Healthy Tooth")
            fdi = pred.get("fdi", "")
            conf = pred.get("conf", 0.0)
            
            color = self.COLOR_MAP.get(pathology, (255, 255, 255))
            
            # Kutuyu çiz
            cv2.rectangle(img_drawn, (x1, y1), (x2, y2), color, 2)
            
            # Etiketi yaz (Örn: "48 - Caries (0.92)")
            label = f"{fdi} - {pathology} ({conf:.2f})"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            
            # Metin arka planı
            cv2.rectangle(img_drawn, (x1, y1 - h - 5), (x1 + w, y1), color, -1)
            cv2.putText(img_drawn, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

        return img_drawn

    def run_inference(self, image: np.ndarray, mock_predictions: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Tüm tahmin ve filtreleme boru hattını çalıştırır."""
        raw_predictions = []
        
        if mock_predictions is not None:
            raw_predictions = mock_predictions
        else:
            # Gerçek YOLO modelinden tahmin al (Sadece 1 görüntü)
            results = self.model.predict(image, conf=self.conf_threshold, verbose=False)[0]
            # Not: Burada gerçek YOLO sonuçlarını bizim dictionary formatına çeviren 
            # bir parser yazılacak (Aşama 9'da API'ye entegre edilecek).
            pass

        # 1. Aşama: Özel Medikal Overlap (NMS) Filtresi
        clean_predictions = self._medical_overlap_filter(raw_predictions)
        
        # 2. Aşama: Sonuçların Sıralanması (Doktor için anatomik sıraya dizilir: FDI'a göre)
        clean_predictions.sort(key=lambda x: str(x.get("fdi", "99")))

        # 3. Aşama: Eksik Diş Analizi
        detected_fdis = [p["fdi"] for p in clean_predictions if "fdi" in p and isinstance(p["fdi"], int)]
        missing_teeth = self.analyze_missing_teeth(detected_fdis)

        # 4. Aşama: Çizim
        drawn_image = self.draw_results(image, clean_predictions)

        return {
            "predictions": clean_predictions,
            "missing_teeth": missing_teeth,
            "visualized_image": drawn_image
        }

# --- AŞAMA 7 KABUL KRİTERİ TEST BLOKU ---
if __name__ == "__main__":
    engine = DentalInferenceEngine(model_path="dummy.pt")
    
    # Siyah boş bir test resmi
    test_image = np.zeros((600, 800, 3), dtype=np.uint8)

    # Senaryo: Model çuvallamış ve aynı yere hem 48 hem 47 demiş (Overlap sorunu)
    mock_preds = [
        {"bbox": [100, 100, 200, 200], "fdi": 48, "pathology": "Impacted Teeth", "conf": 0.95},
        {"bbox": [105, 105, 195, 195], "fdi": 47, "pathology": "Healthy Tooth", "conf": 0.60}, # Yüksek IoU çakışması, silinmeli
        {"bbox": [300, 300, 400, 400], "fdi": 37, "pathology": "Deep Caries", "conf": 0.88}
    ]

    print("\n--- INFERENCE (TAHMİN) MOTORU TESTİ ---")
    print(f"Ham Tahmin Sayısı: {len(mock_preds)}")
    
    result = engine.run_inference(test_image, mock_predictions=mock_preds)
    
    print(f"Filtrelenmiş Tahmin Sayısı: {len(result['predictions'])} (Fiziksel Çakışma NMS ile engellendi)")
    print("\nTemizlenmiş Sonuçlar (Anatomik Sıralı):")
    for p in result['predictions']:
        print(f"  FDI: {p['fdi']} | Teşhis: {p['pathology']} | Güven: %{p['conf']*100:.1f}")
        
    print(f"\nEksik Diş Analizi: Sistemde {len(result['missing_teeth'])} adet eksik diş tespit edildi.")
    print(f"Örnek Eksik Dişler: {result['missing_teeth'][:5]} ...")
    
    cv2.imwrite("inference_result.jpg", result['visualized_image'])
    print("\n[BAŞARILI] Çizimli sonuç 'inference_result.jpg' olarak diske kaydedildi.")