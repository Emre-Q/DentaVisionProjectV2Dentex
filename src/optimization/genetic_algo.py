import numpy as np
import logging
import copy
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class GeneticOptimizer:
    """
    YOLOv8 hiperparametrelerini optimize etmek için sıfırdan yazılmış 
    Özel Genetik Algoritma (GA) motoru.
    """
    def __init__(self, population_size: int = 10, generations: int = 5, mutation_rate: float = 0.2):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        
        # Optimize edilecek genler ve sınırları (Min, Max)
        self.gene_bounds = {
            'lr0': (0.0001, 0.01),          # Başlangıç Learning Rate
            'momentum': (0.8, 0.98),        # Momentum
            'weight_decay': (0.0001, 0.001),# Regülarizasyon
            'box': (0.02, 0.2),             # Bounding box loss ağırlığı
            'cls': (0.2, 2.0)               # Classification loss ağırlığı
        }

    def _initialize_population(self) -> List[Dict[str, float]]:
        """Sınırlar dahilinde rastgele başlangıç popülasyonunu oluşturur."""
        population = []
        for _ in range(self.population_size):
            individual = {}
            for gene, (low, high) in self.gene_bounds.items():
                individual[gene] = np.random.uniform(low, high)
            population.append(individual)
        return population

    def _tournament_selection(self, population: List[Dict[str, float]], fitnesses: List[float], k: int = 3) -> Dict[str, float]:
        """Turnuva seçilimi ile çaprazlama için ebeveyn seçer."""
        selected_indices = np.random.choice(len(population), k, replace=False)
        best_idx = selected_indices[np.argmax([fitnesses[i] for i in selected_indices])]
        return copy.deepcopy(population[best_idx])

    def _crossover(self, parent1: Dict[str, float], parent2: Dict[str, float]) -> Dict[str, float]:
        """Uniform Crossover (Tekdüze Çaprazlama) uygulayarak yeni çocuk üretir."""
        child = {}
        for gene in self.gene_bounds.keys():
            # %50 ihtimalle Anneden, %50 ihtimalle Babadan gen alır
            child[gene] = parent1[gene] if np.random.rand() > 0.5 else parent2[gene]
        return child

    def _mutate(self, individual: Dict[str, float]) -> Dict[str, float]:
        """Gauss dağılımı kullanarak genlerde mutasyon yaratır."""
        for gene, (low, high) in self.gene_bounds.items():
            if np.random.rand() < self.mutation_rate:
                # Gen genişliğinin %10'u kadar standart sapma ile mutasyon
                std_dev = (high - low) * 0.1
                mutation_value = np.random.normal(0, std_dev)
                new_val = individual[gene] + mutation_value
                
                # Sınırların dışına çıkmayı engelle (Clipping)
                individual[gene] = np.clip(new_val, low, high)
        return individual

    def _proxy_fitness_evaluation(self, individual: Dict[str, float]) -> float:
        """
        DİKKAT: Gerçek sistemde bu fonksiyon Aşama 4'teki YoloTrainer'ı 
        çağırıp 3 epoch'luk bir deneme eğitimi yapar ve val_mAP50 değerini döndürür.
        Şimdilik matematiksel testi geçmek için mock (sahte) bir fonksiyon.
        """
        # İdeal değerlere ne kadar yakınsa o kadar yüksek puan üreten sahte bir fonksiyon
        ideal = {'lr0': 0.001, 'momentum': 0.93, 'weight_decay': 0.0005, 'box': 0.05, 'cls': 0.5}
        error = sum([abs(individual[k] - ideal[k]) / (self.gene_bounds[k][1] - self.gene_bounds[k][0]) for k in ideal])
        fitness = max(0.01, 1.0 - (error / len(ideal)))
        return fitness

    def evolve(self):
        """Genetik Algoritmanın ana evrim döngüsü."""
        population = self._initialize_population()
        history = []

        logging.info("Genetik Evrim (GA) Başlıyor...")
        for gen in range(self.generations):
            # 1. Fitness Hesaplama (Proxy Training)
            fitnesses = [self._proxy_fitness_evaluation(ind) for ind in population]
            
            best_fitness = np.max(fitnesses)
            best_individual = population[np.argmax(fitnesses)]
            history.append(best_fitness)
            
            logging.info(f"Nesil {gen+1}/{self.generations} | En İyi Fitness (mAP): {best_fitness:.4f}")

            new_population = []
            
            # 2. Elitizm (En iyi 1 bireyi doğrudan yeni nesle aktar)
            new_population.append(copy.deepcopy(best_individual))

            # 3. Üreme (Seçilim + Çaprazlama + Mutasyon)
            while len(new_population) < self.population_size:
                parent1 = self._tournament_selection(population, fitnesses)
                parent2 = self._tournament_selection(population, fitnesses)
                
                child = self._crossover(parent1, parent2)
                child = self._mutate(child)
                
                new_population.append(child)

            population = new_population

        logging.info("Evrim Tamamlandı!")
        logging.info(f"Bulunan En İyi Hiperparametreler:\n{best_individual}")
        
        # İstenen yakınsama grafiği için veriyi döndür
        return best_individual, history

# --- AŞAMA 5 KABUL KRİTERİ TEST BLOKU ---
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    ga = GeneticOptimizer(population_size=10, generations=10, mutation_rate=0.2)
    best_params, convergence_history = ga.evolve()

    # Yakınsama (Convergence) Grafiğinin Çizilmesi
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(convergence_history) + 1), convergence_history, marker='o', linestyle='-', color='b')
    plt.title("Genetik Algoritma Yakınsama Eğrisi")
    plt.xlabel("Nesil (Generation)")
    plt.ylabel("Fitness Skoru (Proxy mAP)")
    plt.grid(True)
    plt.savefig("ga_convergence.png")
    print("\n[BAŞARILI] 'ga_convergence.png' başarıyla diske kaydedildi.")