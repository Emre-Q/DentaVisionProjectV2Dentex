import cv2
import numpy as np
import logging
from typing import Tuple, List, Dict, Any

# Loglama ayarları
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class MedicalPreprocessor:
    """
    Panoramik dental röntgenler için özel olarak tasarlanmış, 
    tıbbi gerçekliğe uygun ön işleme ve veri artırma motoru.
    """

    def __init__(self, target_size: Tuple[int, int] = (640, 640)):
        """
        Args:
            target_size: YOLOv8 için hedeflenen kare matris boyutu (Genişlik, Yükseklik).
        """
        self.target_size = target_size
        # CLAHE Parametreleri: Tıbbi görüntüler için ideal endüstri standartları
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Görüntüye Contrast Limited Adaptive Histogram Equalization uygular.
        """
        # Görüntü RGB veya BGR ise önce gri formata veya LAB uzayına alıp 
        # sadece L (Lightness) kanalına uygulamak en güvenlisidir.
        if len(image.shape) == 3 and image.shape[2] == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l_channel, a, b = cv2.split(lab)
            cl = self.clahe.apply(l_channel)
            merged = cv2.merge((cl, a, b))
            return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        else:
            return self.clahe.apply(image)

    def resize_image_and_boxes(
        self, 
        image: np.ndarray, 
        bboxes: List[List[float]]
    ) -> Tuple[np.ndarray, List[List[float]]]:
        """
        Görüntüyü YOLO formatına boyutlandırırken, Bounding Box'ların 
        matris koordinatlarını da aynı oranda günceller.
        """
        original_h, original_w = image.shape[:2]
        target_w, target_h = self.target_size

        # Yeniden boyutlandırma (Linear interpolasyon kaliteyi korur)
        resized_img = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)

        # Matris oranlarını hesapla
        scale_x = target_w / original_w
        scale_y = target_h / original_h

        new_bboxes = []
        for bbox in bboxes:
            x, y, w, h = bbox
            new_x = x * scale_x
            new_y = y * scale_y
            new_w = w * scale_x
            new_h = h * scale_y
            new_bboxes.append([new_x, new_y, new_w, new_h])

        return resized_img, new_bboxes

    def medical_augmentation(
        self, 
        image: np.ndarray, 
        bboxes: List[List[float]],
        prob: float = 0.5
    ) -> Tuple[np.ndarray, List[List[float]]]:
        """
        Tıbbi olarak geçerli (anatomik gerçekliği bozmayan) veri artırma.
        Yalnızca parlaklık ve yatay çevirme (horizontal flip) uygular.
        DİKKAT: Yatay çevirme yapılırsa FDI numaralarının da simetrik olarak 
        (Örn: 48 -> 38) güncellenmesi gerekir. Bu proje kapsamında koordinat 
        testi yapıyoruz.
        """
        aug_img = image.copy()
        aug_bboxes = bboxes.copy()

        # 1. Anatomik olarak güvenli Parlaklık/Kontrast değişimi
        if np.random.rand() < prob:
            alpha = np.random.uniform(0.8, 1.2) # Kontrast
            beta = np.random.uniform(-20, 20)   # Parlaklık
            aug_img = cv2.convertScaleAbs(aug_img, alpha=alpha, beta=beta)

        # Not: Horizontal Flip burada kutu koordinatlarını ters çevirir ancak
        # FDI mapping mantığını bozmamak için bu projede fiziksel yönelim 
        # augmentasyonlarını modelin (YOLO) kendi transform motoruna devredeceğiz, 
        # piksel işleme aşamasında sadece radyometrik dönüşümler (ışık/kontrast) yapacağız.

        return aug_img, aug_bboxes

    def process(self, image: np.ndarray, bboxes: List[List[float]]) -> Tuple[np.ndarray, List[List[float]]]:
        """Tüm ön işleme boru hattını çalıştırır."""
        # 1. Kontrast Geliştirme (CLAHE)
        img_clahe = self.apply_clahe(image)
        # 2. Boyutlandırma ve Kutu Güncelleme
        img_resized, bboxes_resized = self.resize_image_and_boxes(img_clahe, bboxes)
        # 3. Güvenli Augmentation
        img_final, bboxes_final = self.medical_augmentation(img_resized, bboxes_resized)
        
        # 4. YOLO için Normalizasyon (0-255 aralığından 0.0-1.0 aralığına)
        # img_normalized = img_final.astype(np.float32) / 255.0
        # Not: Kaydetme ve görselleştirme için şimdilik uint8 bırakıyoruz.
        
        return img_final, bboxes_final

# --- AŞAMA 3 KABUL KRİTERİ TEST BLOKU ---
if __name__ == "__main__":
    # Test için 1000x500 boyutlarında siyah bir "sahte röntgen" matrisi oluşturalım
    mock_image = np.zeros((500, 1000, 3), dtype=np.uint8)
    
    # Sahte bir diş bölgesine gürültülü gri tonlama ekleyelim (Röntgeni simüle etmek için)
    cv2.rectangle(mock_image, (100, 100), (300, 300), (50, 50, 50), -1)
    
    # Test Bounding Box (Genişlik=1000, Yükseklik=500 üzerindeki koordinatlar)
    mock_bboxes = [[100, 100, 200, 200]] 

    preprocessor = MedicalPreprocessor(target_size=(640, 640))
    
    # Ön İşlemeyi Uygula
    processed_img, processed_bboxes = preprocessor.process(mock_image, mock_bboxes)

    print("--- Orijinal Matris ---")
    print(f"Boyut: {mock_image.shape}, Kutu: {mock_bboxes[0]}")
    
    print("\n--- İşlenmiş Matris (CLAHE + Resize + Augment) ---")
    print(f"Yeni Boyut: {processed_img.shape}")
    print(f"Yeni Kutu (Orantılı Ölçeklenmiş): {processed_bboxes[0]}")
    
    # Görseli kaydet (Kabul kriteri: Önce/Sonra görselleri)
    cv2.imwrite("before_preprocessing.jpg", mock_image)
    cv2.imwrite("after_preprocessing_clahe_resized.jpg", processed_img)
    print("\n[BAŞARILI] 'before_preprocessing.jpg' ve 'after_preprocessing_clahe_resized.jpg' diske kaydedildi.")