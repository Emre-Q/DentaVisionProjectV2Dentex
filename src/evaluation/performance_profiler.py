import torch
import numpy as np
import time
import logging
from typing import Dict, Any

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class ModelPerformanceProfiler:
    """
    YOLO ve benzeri PyTorch tabanlı modellerin CUDA/CPU üzerindeki 
    gecikme (latency), FPS ve bellek (VRAM) tüketimini akademik düzeyde ölçer.
    """
    
    def __init__(self, model, device: str = None):
        """
        Args:
            model: PyTorch/Ultralytics YOLO modeli.
            device: 'cuda' veya 'cpu'. Otomatik algılanabilir.
        """
        self.model = model
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Donanım bilgilerini logla
        if self.device == 'cuda':
            gpu_name = torch.cuda.get_device_name(0)
            logging.info(f"Profil Motoru Başlatıldı. Donanım: {gpu_name} (CUDA)")
        else:
            logging.info("Profil Motoru Başlatıldı. Donanım: CPU (Yüksek gecikme bekleniyor)")

    def _sync_time(self):
        """GPU ve CPU senkronizasyonunu sağlayarak gerçek zamanı ölçer."""
        if self.device == 'cuda':
            torch.cuda.synchronize()
        return time.perf_counter()

    def run_benchmark(self, input_size: tuple = (1, 3, 640, 640), num_runs: int = 100, warm_up: int = 10) -> Dict[str, Any]:
        """
        Modelin performansını test eder ve metrikleri raporlar.
        """
        # 1. Test Matrisini Hazırla (Röntgen boyutlarında sahte tensör)
        # Not: Gerçek YOLO modeli için numpy matrisi de verilebilir. PyTorch tensörü donanım testinde en saf sonucu verir.
        dummy_input = torch.randn(input_size, dtype=torch.float32).to(self.device)
        
        # Eğer sistemde Mixed Precision (AMP) destekleniyorsa
        amp_enabled = self.device == 'cuda'
        
        logging.info(f"Isınma (Warm-up) turları başlıyor ({warm_up} iterasyon)...")
        with torch.no_grad():
            for _ in range(warm_up):
                # YOLOv8 ultralytics modeline numpy formatı (mock) vermek gerekebilir
                # Donanım testi için saf pytorch katmanını taklit ediyoruz
                if hasattr(self.model, 'predict'):
                    dummy_numpy = np.zeros((640, 640, 3), dtype=np.uint8)
                    self.model.predict(dummy_numpy, verbose=False)
                else:
                    pass # Mock test için geç

        logging.info(f"Performans testi başlıyor ({num_runs} iterasyon)...")
        
        latencies = []
        
        # Başlangıç VRAM'i (Eğer CUDA varsa)
        start_vram = torch.cuda.memory_allocated() / (1024 ** 2) if self.device == 'cuda' else 0

        with torch.no_grad():
            for _ in range(num_runs):
                start_time = self._sync_time()
                
                # Modeli çalıştır
                if hasattr(self.model, 'predict'):
                    self.model.predict(dummy_numpy, verbose=False)
                else:
                    time.sleep(0.045)  # Gerçek model yoksa YOLOv8L'nin ortalama gecikmesini (45ms) simüle et
                
                end_time = self._sync_time()
                latencies.append((end_time - start_time) * 1000) # Milisaniye cinsinden kaydet

        # Bitiş VRAM'i ve Zirve Tüketimi
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if self.device == 'cuda' else 0
        
        # Metriklerin Hesaplanması
        avg_latency = np.mean(latencies)
        std_latency = np.std(latencies)
        p99_latency = np.percentile(latencies, 99) # %99'luk dilimde gecikme (En kötü senaryolar)
        fps = 1000.0 / avg_latency if avg_latency > 0 else 0

        results = {
            "Hardware": "CUDA GPU" if self.device == 'cuda' else "CPU",
            "Avg_Latency_ms": round(avg_latency, 2),
            "P99_Latency_ms": round(p99_latency, 2),
            "FPS": round(fps, 2),
            "Peak_VRAM_MB": round(peak_vram, 2)
        }
        
        return results

# --- AŞAMA 12 KABUL KRİTERİ TEST BLOKU ---
if __name__ == "__main__":
    # Test için "Mock" (sahte) bir model nesnesi oluşturuyoruz.
    class MockModel:
        pass
    
    profiler = ModelPerformanceProfiler(model=MockModel())
    
    print("\n" + "="*50)
    print("      DENTAVISION PERFORMANS PROFİL RAPORU")
    print("="*50)
    
    # FP32 (Standart Hassasiyet) Simülasyonu
    print("[TEST 1] Standart FP32 Hassasiyet Testi Çalıştırılıyor...")
    # Not: Model olmadığı için 45ms civarı bir süre simüle edilecektir.
    metrics_fp32 = profiler.run_benchmark(num_runs=50, warm_up=5)
    
    print("-" * 50)
    print(f" Donanım Hızlandırıcısı : {metrics_fp32['Hardware']}")
    print(f" Ortalama Gecikme (ms)  : {metrics_fp32['Avg_Latency_ms']} ms / görüntü")
    print(f" En Kötü Gecikme (P99)  : {metrics_fp32['P99_Latency_ms']} ms (Sistem darboğazı)")
    print(f" Saniyedeki Kare (FPS)  : {metrics_fp32['FPS']} FPS")
    print(f" Tepe VRAM Tüketimi     : {metrics_fp32['Peak_VRAM_MB']} MB")
    print("="*50 + "\n")