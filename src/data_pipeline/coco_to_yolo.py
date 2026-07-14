import json
import os
import shutil
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class DentexToYOLOConverter:
    """
    DENTEX COCO JSON formatını, YOLOv8'in normalize edilmiş .txt formatına çeviren 
    ve resimleri hedef klasörlere taşıyan veri boru hattı (pipeline) scripti.
    """
    def __init__(self, raw_dir: str, processed_dir: str):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        
        # Sınıf Eşleştirmeleri (DENTEX'in karmaşık ID'lerini 0-3 aralığına sıkıştırıyoruz)
        # Aşama 9'daki dataset.yaml ile birebir uyumlu olmalıdır.
        self.class_mapping = {
            "Caries": 0,
            "Deep Caries": 1,
            "Periapical Lesions": 2,
            "Impacted Teeth": 3
        }

    def convert_bbox(self, size, box):
        """COCO BBox [x_min, y_min, w, h] formatını YOLO [x_center, y_center, w, h] formatına normalize eder."""
        dw = 1. / size[0]
        dh = 1. / size[1]
        x_center = box[0] + box[2] / 2.0
        y_center = box[1] + box[3] / 2.0
        w = box[2]
        h = box[3]
        
        # 0-1 aralığına normalizasyon
        x_center = x_center * dw
        w = w * dw
        y_center = y_center * dh
        h = h * dh
        return (x_center, y_center, w, h)

    def process_split(self, split_name: str):
        """Train veya Val klasörünü işler."""
        json_path = self.raw_dir / split_name / "labels.json"
        images_raw_dir = self.raw_dir / split_name / "images"
        
        out_images_dir = self.processed_dir / "images" / split_name
        out_labels_dir = self.processed_dir / "labels" / split_name
        
        if not json_path.exists():
            logging.error(f"{json_path} bulunamadı! Atlanıyor...")
            return

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Kategorileri çek (DENTEX JSON'ı içinde kategori id'lerini isimle eşleştir)
        categories = {cat['id']: cat['name'] for cat in data.get('categories', [])}
        
        # Resim ID'lerini boyutlarıyla birlikte sözlüğe al
        images_info = {img['id']: img for img in data.get('images', [])}

        annotations = data.get('annotations', [])
        logging.info(f"{split_name} seti için {len(annotations)} adet etiket işleniyor...")

        for ann in annotations:
            image_id = ann.get('image_id')
            img_info = images_info.get(image_id)
            
            if not img_info:
                continue

            file_name = img_info['file_name']
            
            # .ipynb_checkpoints gibi gizli dosyaları yoksay
            if file_name.startswith('.'):
                continue
                
            img_width = img_info['width']
            img_height = img_info['height']
            bbox = ann.get('bbox')
            
            # Hastalık/Patoloji adını bul (DENTEX'te category_id_3 hastalık bilgisidir)
            cat_id = ann.get('category_id_3')
            pathology_name = categories.get(cat_id)
            
            yolo_class_id = self.class_mapping.get(pathology_name)
            
            # Eğer hastalık (disease) değilse atla (Örn: Sadece diş numarasıysa)
            if yolo_class_id is None:
                continue

            # YOLO Normalizasyonu
            yolo_bbox = self.convert_bbox((img_width, img_height), bbox)
            
            # Etiket dosyasını yaz (Aynı resme birden fazla etiket eklenebilir, 'a' modu kullanılır)
            txt_filename = os.path.splitext(file_name)[0] + ".txt"
            txt_filepath = out_labels_dir / txt_filename
            
            with open(txt_filepath, 'a', encoding='utf-8') as txt_file:
                txt_file.write(f"{yolo_class_id} {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}\n")
                
            # Resmi hedef klasöre kopyala (Eğer henüz kopyalanmadıysa)
            src_image = images_raw_dir / file_name
            dst_image = out_images_dir / file_name
            if src_image.exists() and not dst_image.exists():
                shutil.copy(src_image, dst_image)

        logging.info(f"[BAŞARILI] {split_name.upper()} verileri YOLO formatına çevrildi.")

    def run(self):
        logging.info("DENTEX -> YOLO Dönüşümü Başlıyor...")
        self.process_split("train")
        self.process_split("val")
        logging.info("Tüm dönüşümler tamamlandı! Model eğitime hazır.")

if __name__ == "__main__":
    # Yollar projenin kök dizinine göredir
    RAW_DIR = "data/raw"
    PROCESSED_DIR = "data/processed"
    
    converter = DentexToYOLOConverter(RAW_DIR, PROCESSED_DIR)
    converter.run()