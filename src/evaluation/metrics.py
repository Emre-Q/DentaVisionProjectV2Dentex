import numpy as np
import logging
from typing import List, Dict, Any, Tuple
from .matrix_ops import calculate_iou_matrix

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class ManualEvaluator:
    """
    Kara kutu (black-box) kütüphaneler yerine, tıbbi şartnameye uygun 
    katı eşleştirme kuralları kullanan özel metrik motoru.
    """
    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold = iou_threshold
        # Karmaşıklık matrisi (Confusion Matrix) için sayaçlar
        self.tp = 0  # True Positive (Gerçek Pozitif)
        self.fp = 0  # False Positive (Yanlış Pozitif)
        self.fn = 0  # False Negative (Yanlış Negatif)

    def evaluate_image(self, predictions: List[Dict[str, Any]], ground_truths: List[Dict[str, Any]]):
        """
        Tek bir röntgen görüntüsü üzerindeki tahminleri gerçeklerle eşleştirir.
        Tahmin formatı: {"bbox": [x1,y1,x2,y2], "fdi": 48, "pathology": "Caries", "conf": 0.85}
        Gerçek format: {"bbox": [x1,y1,x2,y2], "fdi": 48, "pathology": "Caries"}
        """
        # Eğer hiç tahmin yoksa, tüm gerçekler FN (Kaçırılmış) sayılır
        if not predictions:
            self.fn += len(ground_truths)
            return

        # Eğer tahmin var ama gerçekte hastalık yoksa, tüm tahminler FP sayılır
        if not ground_truths:
            self.fp += len(predictions)
            return

        # Dictionary'den NumPy matrisine dönüşüm (Sadece matris matematiği için)
        pred_boxes = np.array([p["bbox"] for p in predictions])
        gt_boxes = np.array([g["bbox"] for g in ground_truths])

        # Vektörize IoU Hesaplaması (matrix_ops.py'den çağırılır)
        iou_matrix = calculate_iou_matrix(pred_boxes, gt_boxes)

        matched_gt_indices = set()

        # Tahminleri güven skoruna (Confidence) göre büyükten küçüğe sırala (Greedy Matching standardı)
        sorted_pred_indices = sorted(range(len(predictions)), key=lambda i: predictions[i].get("conf", 1.0), reverse=True)

        for p_idx in sorted_pred_indices:
            pred = predictions[p_idx]
            # Bu tahmin için tüm gerçeklerle olan IoU değerleri
            ious = iou_matrix[p_idx]
            
            best_iou = 0.0
            best_gt_idx = -1
            
            for gt_idx, gt in enumerate(ground_truths):
                if gt_idx in matched_gt_indices:
                    continue # Bu gerçek kutu daha önce başka bir tahminle eşleşti
                
                # KATı EŞLEŞTİRME KURALI (ADR 6.2)
                # Sadece IoU değil, FDI numarası ve Patoloji de uymak ZORUNDA
                if (ious[gt_idx] > best_iou and 
                    ious[gt_idx] >= self.iou_threshold and 
                    pred["fdi"] == gt["fdi"] and 
                    pred["pathology"] == gt["pathology"]):
                    
                    best_iou = ious[gt_idx]
                    best_gt_idx = gt_idx
                    
            if best_gt_idx >= 0:
                # Başarılı Eşleşme (True Positive)
                self.tp += 1
                matched_gt_indices.add(best_gt_idx)
            else:
                # Eşleşemeyen Tahmin (False Positive)
                self.fp += 1

        # Hiçbir tahminle eşleşemeyen gerçekler (False Negative)
        self.fn += (len(ground_truths) - len(matched_gt_indices))

    def get_metrics(self) -> Dict[str, float]:
        """Hesaplanan TP, FP, FN üzerinden akademik metrikleri üretir."""
        precision = self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0
        recall = self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "TP": self.tp,
            "FP": self.fp,
            "FN": self.fn,
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1_Score": round(f1_score, 4),
            # mAP50 için basit bir vekil doğruluk (Accuracy) formülü 
            # (Gerçek mAP Precision-Recall eğrisi altında kalan alandır, burada özetlenmiştir)
            "Accuracy": round(self.tp / (self.tp + self.fp + self.fn), 4) if (self.tp + self.fp + self.fn) > 0 else 0.0
        }

# --- AŞAMA 6 KABUL KRİTERİ TEST BLOKU ---
if __name__ == "__main__":
    evaluator = ManualEvaluator(iou_threshold=0.5)

    # Mock Ground Truth (Gerçek Etiketler) - [x1, y1, x2, y2]
    mock_ground_truths = [
        {"bbox": [10, 10, 50, 50], "fdi": 48, "pathology": "Impacted Teeth"},
        {"bbox": [100, 100, 150, 150], "fdi": 37, "pathology": "Caries"},
        {"bbox": [200, 200, 250, 250], "fdi": 11, "pathology": "Periapical Lesions"} # Model bunu kaçıracak (FN)
    ]

    # Mock Predictions (Model Tahminleri)
    mock_predictions = [
        # Kusursuz Eşleşme (TP) - IoU yüksek, etiketler doğru
        {"bbox": [12, 12, 48, 48], "fdi": 48, "pathology": "Impacted Teeth", "conf": 0.95},
        
        # Etiketi doğru ama Kutusu çok kaymış, IoU < 0.5 (FP)
        {"bbox": [130, 130, 180, 180], "fdi": 37, "pathology": "Caries", "conf": 0.88},
        
        # Tamamen alakasız bir yerde sahte teşhis (FP)
        {"bbox": [300, 300, 350, 350], "fdi": 21, "pathology": "Caries", "conf": 0.60}
    ]

    # Karşılaştırmayı çalıştır
    evaluator.evaluate_image(mock_predictions, mock_ground_truths)
    metrics = evaluator.get_metrics()

    print("\n" + "="*40)
    print("   MEDİKAL KARAR DESTEK METRİK TABLOSU")
    print("="*40)
    print(f" Gerçek Pozitif (TP) : {metrics['TP']}  (Doğru Teşhis)")
    print(f" Yanlış Pozitif (FP) : {metrics['FP']}  (Hatalı Alarm)")
    print(f" Yanlış Negatif (FN) : {metrics['FN']}  (Kaçırılan Hastalık)")
    print("-" * 40)
    print(f" Precision (Hassasiyet) : % {metrics['Precision'] * 100:.2f}")
    print(f" Recall (Duyarlılık)    : % {metrics['Recall'] * 100:.2f}")
    print(f" F1-Score               : % {metrics['F1_Score'] * 100:.2f}")
    print(f" Accuracy (Genel D.)    : % {metrics['Accuracy'] * 100:.2f}")
    print("="*40 + "\n")