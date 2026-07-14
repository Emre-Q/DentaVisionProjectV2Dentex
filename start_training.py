import os
from src.model_engine.trainer import YoloTrainer

if __name__ == "__main__":
    # YOLOv8'in 'Small' (s) versiyonunu kullanıyoruz. 
    # Öğrenci donanımları ve RTX 3050/3060 gibi kartlarda OOM (Bellek) hatası vermeden 
    # en iyi hız/doğruluk dengesini sunan model budur.
    trainer = YoloTrainer(model_version="yolov8s.pt") 
    
    # Dataset.yaml dosyasının mutlak yolunu (absolute path) alıyoruz
    yaml_path = os.path.abspath("data/processed/dataset.yaml")
    
    if not os.path.exists(yaml_path):
        print(f"[HATA] {yaml_path} bulunamadı! data/processed klasörüne dataset.yaml oluşturduğundan emin ol.")
    else:
        print(f"[BİLGİ] Eğitim başlatılıyor... Veri Seti Haritası: {yaml_path}")
        
        # Aşama 4'te yazdığımız o devasa bellek optimizasyonlu eğitim motorunu tetikliyoruz
        # Epoch sayısını test için 50 yaptık, istersen artırabilirsin.
        trainer.train(
            data_yaml_path=yaml_path,
            custom_params={"epochs": 50, "batch": 8} 
        )