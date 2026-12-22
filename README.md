# Action- and History-Aware Runtime Failure Detection for Generative Imitation Learning Policies

İTÜ YZV406E Robotics dönem projesi (Kudret Yenice, Enes Yemenli, Burak Koçoğlu).

Taklit öğrenmesiyle eğitilmiş bir robot policy'sini çalışırken izleyen ve işler kötüye gittiğinde alarm veren bir dedektör. Dedektör yalnızca başarılı rollout'lardan öğrenir. Temel alınan çalışma FAIL-Detect (Xu et al., RSS 2025); görev robomimic Square.

| Varyant | Dedektörün gördüğü |
|---|---|
| base (logpZO) | son 2 gözlem |
| A | son 2 gözlem + policy'nin önerdiği aksiyonlar |
| T | son 8 gözlem, yan yana |
| S | son 2 gözlem + son 8 gözlemin GRU özeti |

## Klasörler

```
faildet/       özellikler, akış tabanlı skor, alarm eşiği, ölçüler
tests/         simülasyon gerektirmeyen testler
colab/         Colab kurulumu ve policy eğitimi
collect/       policy yükleme, ortam değişiklikleri ve rollout toplama
detect/        dedektör eğitimi, skorlama ve sonuç tabloları
figures/       rapor ve sunum için grafikler ve tablolar
onset/         hata başlangıcı etiketleme sayfası ve etiket uyumu
eval/          checkpoint seçimi ve dondurma
configs/       seed aralıkları
third_party/   FAIL-Detect (submodule, b758e55, değiştirilmez)
```

Veri setleri, checkpoint'ler ve sonuçlar git'te tutulmaz (`data/`, `results/`).

## Kurulum ve testler

```
git clone --recurse-submodules https://github.com/burakkcglu/robot-failure-detection.git
cd robot-failure-detection
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install numpy scipy pyyaml pytest einops pillow matplotlib
.venv/bin/python -m pytest tests
```

Policy eğitimi ve rollout'lar için: [colab/README.md](colab/README.md), yerel GPU için: [SETUP_LOCAL.md](SETUP_LOCAL.md). Yol haritası: [ROADMAP.md](ROADMAP.md).
