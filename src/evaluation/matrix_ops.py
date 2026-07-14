import numpy as np
from typing import Tuple

def calculate_iou_matrix(boxes_pred: np.ndarray, boxes_gt: np.ndarray) -> np.ndarray:
    """
    For döngüsü KULLANMADAN, iki kutu listesi arasındaki tüm IoU 
    (Intersection over Union) kombinasyonlarını vektörel olarak hesaplar.
    Format: [x1, y1, x2, y2] (Sol üst ve Sağ alt koordinatlar)
    
    Args:
        boxes_pred: Tahmin edilen kutular (N, 4)
        boxes_gt: Gerçek kutular (M, 4)
        
    Returns:
        iou_matrix: (N, M) boyutunda kesişim oranları matrisi
    """
    if len(boxes_pred) == 0 or len(boxes_gt) == 0:
        return np.zeros((len(boxes_pred), len(boxes_gt)))

    # NumPy Broadcasting ile tüm (N, M) kombinasyonları için sol üst (tl) ve sağ alt (br) köşeleri bul
    # [:, None, :2] ifadesi N boyutunu Nx1x2 yapar, böylece 1xMx2 ile karşılaştırılabilir
    tl = np.maximum(boxes_pred[:, None, :2], boxes_gt[:, :2])
    br = np.minimum(boxes_pred[:, None, 2:], boxes_gt[:, 2:])

    # Kesişim alanının genişlik ve yüksekliği (Eğer kesişim yoksa 0 olur)
    intersection_wh = np.maximum(0.0, br - tl)
    intersection_area = intersection_wh[:, :, 0] * intersection_wh[:, :, 1]

    # Her bir kutunun kendi alanlarını hesapla
    area_pred = (boxes_pred[:, 2] - boxes_pred[:, 0]) * (boxes_pred[:, 3] - boxes_pred[:, 1])
    area_gt = (boxes_gt[:, 2] - boxes_gt[:, 0]) * (boxes_gt[:, 3] - boxes_gt[:, 1])

    # Union (Bileşim) Alanı = A + B - Kesişim
    union_area = area_pred[:, None] + area_gt - intersection_area

    # Sıfıra bölünme hatasını engellemek için eps ekle
    eps = 1e-6
    iou_matrix = intersection_area / (union_area + eps)
    
    return iou_matrix