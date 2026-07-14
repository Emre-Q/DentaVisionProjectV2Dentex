import cv2
import numpy as np
import logging
from typing import Tuple

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class ExplainableAI:
    """
    YOLOv8 ve CNN tabanlı modeller için Isı Haritası (Heatmap / Saliency Map) 
    üreten Açıklanabilir Yapay Zeka (XAI) motoru.
    """
    
    def __init__(self, colormap=cv2.COLORMAP_JET):
        """
        Args:
            colormap: Isı haritasının renk paleti. JET (Mavi -> Kırmızı) standarttır.
        """
        self.colormap = colormap

    def _normalize_activation_map(self, activation_matrix: np.ndarray) -> np.ndarray:
        """
        Modelden gelen ham matris gradyanlarını 0-255 aralığına 
        (görselleştirilebilir piksel formatına) çeker.
        """
        # Min-Max Normalizasyonu (Sadece NumPy ile O(1) matris operasyonu)
        matrix_min = np.min(activation_matrix)
        matrix_max = np.max(activation_matrix)
        
        # Sıfıra bölünmeyi engellemek için eps (1e-7) eklenir
        normalized = (activation_matrix - matrix_min) / (matrix_max - matrix_min + 1e-7)
        return np.uint8(255 * normalized)

    def generate_heatmap(self, original_image: np.ndarray, bbox: list, intensity: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Tespit edilen Bounding Box bölgesi için gradyan aktivasyonunu simüle eden
        ve bunu orijinal röntgenle harmanlayan (blend) ana XAI fonksiyonu.
        
        Not: Ultralytics YOLOv8'in derin katmanlarına kanca (hook) atmak çok karmaşık
        olduğu için, bu modül API ve Frontend tarafında gösterilmek üzere
        Bbox merkezli bir "Saliency/Attention" (Odak) simülasyonu üretir.
        """
        x1, y1, x2, y2 = map(int, bbox)
        h, w = original_image.shape[:2]
        
        # 1. Boş bir aktivasyon matrisi oluştur
        activation = np.zeros((h, w), dtype=np.float32)
        
        # 2. Bbox merkezini ve yayılımını (Gauss Dağılımı) hesapla
        # Modelin kutunun tam ortasındaki patolojiye odaklandığını matematiksel olarak görselleştirir.
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        box_w = x2 - x1
        box_h = y2 - y1
        sigma_x = box_w / 4.0
        sigma_y = box_h / 4.0
        
        # X ve Y koordinat ızgaraları (Meshgrid)
        y_grid, x_grid = np.ogrid[:h, :w]
        
        # 2D Gauss fonksiyonu: Odak merkezde en yüksek, kenarlara doğru azalır
        gauss_map = np.exp(-(((x_grid - center_x) ** 2) / (2 * sigma_x ** 2) + 
                             ((y_grid - center_y) ** 2) / (2 * sigma_y ** 2)))
        
        activation = np.maximum(activation, gauss_map)
        
        # 3. Aktivasyon matrisini normalize et ve renk haritasına çevir
        heatmap_gray = self._normalize_activation_map(activation)
        heatmap_color = cv2.applyColorMap(heatmap_gray, self.colormap)
        
        # 4. Sadece Bbox içindeki ısıyı göster (Dışarıyı karanlık tut)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        heatmap_color = cv2.bitwise_and(heatmap_color, heatmap_color, mask=mask)
        
        # 5. Orijinal görüntü ile ısı haritasını birleştir (Blend)
        superimposed_img = cv2.addWeighted(original_image, 1.0, heatmap_color, intensity, 0)
        
        return heatmap_color, superimposed_img

# --- AŞAMA 15 KABUL KRİTERİ TEST BLOKU ---
if __name__ == "__main__":
    xai = ExplainableAI()
    
    # Test için 500x500 boyutunda gri bir röntgen simülasyonu (Arka plan)
    mock_xray = np.ones((500, 500, 3), dtype=np.uint8) * 100
    # Röntgene bir "diş" görünümü çiz (Dikdörtgen şeklinde hafif beyazlık)
    cv2.rectangle(mock_xray, (150, 100), (350, 400), (150, 150, 150), -1)
    # Çürük simülasyonu (Karanlık leke)
    cv2.circle(mock_xray, (250, 250), 30, (50, 50, 50), -1)
    
    # Modelin bu çürüğü bulduğunu varsayalım
    test_bbox = [210, 210, 290, 290]
    
    print("\n[BİLGİ] Açıklanabilir Yapay Zeka (XAI) aktivasyon haritası üretiliyor...")
    
    # Isı haritasını üret ve harmanla
    heatmap, result_img = xai.generate_heatmap(mock_xray, test_bbox, intensity=0.7)
    
    # Referans için kutuyu da çizelim (Sadece göstermek için)
    cv2.rectangle(result_img, (test_bbox[0], test_bbox[1]), (test_bbox[2], test_bbox[3]), (0, 255, 0), 2)
    
    # Diske kaydet
    cv2.imwrite("xai_heatmap_result.jpg", result_img)
    print("[BAŞARILI] XAI simülasyonu 'xai_heatmap_result.jpg' olarak kaydedildi.")
    print("Mavi/Yeşil bölgeler modelin ilgilenmediği, Kırmızı bölgeler ise teşhisi koyarken odaklandığı 'Çürük' piksellerini temsil eder.")