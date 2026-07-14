import pytest
import numpy as np
import json
import os
import sys

# Modülleri içe aktarmak için proje kök dizinini ekle
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_pipeline.json_parser import DentexJSONParser
from src.evaluation.matrix_ops import calculate_iou_matrix

# --- FIXTURES (TEST HAZIRLIKLARI) ---

@pytest.fixture
def mock_corrupted_json(tmp_path):
    """Test için bozuk ve eksik etiketli bir JSON dosyası üretir."""
    data = {
        "images": [{"id": 1, "file_name": "test.jpg", "width": 1000, "height": 1000}],
        "categories": [{"id": 10, "name": "Caries"}],
        "annotations": [
            # Doğru veri
            {"image_id": 1, "bbox": [10, 10, 50, 50], "category_id_2": 11, "category_id_3": 10},
            # Edge Case 1: Negatif Koordinat (Yanlış Etiket)
            {"image_id": 1, "bbox": [-5, 10, 50, 50], "category_id_2": 12, "category_id_3": 10},
            # Edge Case 2: Görüntü Dışına Taşan Kutu
            {"image_id": 1, "bbox": [900, 900, 200, 200], "category_id_2": 13, "category_id_3": 10},
            # Edge Case 3: Eksik Bbox Listesi (Bozuk JSON)
            {"image_id": 1, "bbox": [10, 10], "category_id_2": 14, "category_id_3": 10}
        ]
    }
    file_path = tmp_path / "corrupt_test.json"
    with open(file_path, "w") as f:
        json.dump(data, f)
    return str(file_path)

# --- UNIT TESTS (BİRİM TESTLERİ) ---

def test_json_parser_edge_cases(mock_corrupted_json):
    """
    ŞARTNAME: Bozuk JSON, Yanlış Etiket, Eksik Kutu kontrolleri.
    """
    parser = DentexJSONParser(json_path=mock_corrupted_json)
    parsed_data = parser.parse_file()
    
    image_data = parsed_data.get("test.jpg", [])
    
    # 4 eklentiden sadece 1 tanesi sağlam olduğu için listenin uzunluğu 1 olmalı
    assert len(image_data) == 1, "Parser bozuk verileri (negatif, dışa taşan, eksik boyut) filtreleyemedi!"
    assert image_data[0]["fdi"] == 11, "Sağlam veri yanlış ayrıştırıldı."

def test_missing_image_file():
    """
    ŞARTNAME: Eksik görüntü.
    """
    # Olmayan bir JSON dosyası verildiğinde sistem çökmemeli, boş dict dönmeli
    parser = DentexJSONParser(json_path="olmayan_dosya_xyz.json")
    result = parser.parse_file()
    assert result == {}, "Eksik dosya durumunda Exception fırlatıldı, sistem durdu!"

# --- INTEGRATION & MATH TESTS (MATEMATİK VE ENTEGRASYON) ---

def test_vectorized_iou_matrix():
    """
    ŞARTNAME: Hazır coco_eval kullanılmayacak, NumPy matris IoU'su test edilecek.
    """
    # [x_min, y_min, x_max, y_max] formatında
    boxes_pred = np.array([
        [0, 0, 10, 10],   # Kutu 1
        [20, 20, 30, 30]  # Kutu 2
    ])
    
    boxes_gt = np.array([
        [0, 0, 10, 10],   # Kutu 1 ile birebir aynı (IoU = 1.0)
        [5, 5, 15, 15]    # Kutu 1 ile kesişiyor (IoU hesaplanmalı)
    ])
    
    iou_matrix = calculate_iou_matrix(boxes_pred, boxes_gt)
    
    # Boyut Kontrolü (2x2 matris dönmeli)
    assert iou_matrix.shape == (2, 2)
    
    # Birebir eşleşme kontrolü (0,0 indeksi 1.0 olmalı)
    assert np.isclose(iou_matrix[0, 0], 1.0), "Kusursuz eşleşmede IoU 1.0 çıkmadı!"
    
    # Alakasız kutular kesişmemeli
    assert iou_matrix[1, 0] == 0.0, "Uzak kutular arasında sahte kesişim hesaplandı!"

# --- PERFORMANCE & MEMORY TEST (BELLEK TESTİ) ---

def test_memory_constraint():
    """
    ŞARTNAME: Bellek testi (Sistem binlerce kutuyu aynı anda çökertecek mi?)
    O(N*M) IoU matrisi için ekstrem yük testi.
    """
    # 5.000 tahmin ve 5.000 gerçek kutu üret (Büyük bir tensör yükü)
    boxes_large_pred = np.random.rand(5000, 4) * 100
    # Koordinatları geçerli hale getirmek için (x2 > x1) ekleme yap
    boxes_large_pred[:, 2:] += boxes_large_pred[:, :2] 
    
    boxes_large_gt = np.random.rand(5000, 4) * 100
    boxes_large_gt[:, 2:] += boxes_large_gt[:, :2]
    
    try:
        # Vektörize fonksiyon bu yükü saniyeden kısa sürede, for döngüsü olmadan bitirmeli
        iou_matrix = calculate_iou_matrix(boxes_large_pred, boxes_large_gt)
        assert iou_matrix.shape == (5000, 5000)
    except MemoryError:
        pytest.fail("Bellek Testi Başarısız: Sistem 5000x5000 matris çarpımında OOM (Out of Memory) hatası verdi.")