# Transformers without Normalization (воспроизведение CVPR 2025)

* **Статья:** Jiachen Zhu, Xinlei Chen, Kaiming He, Yann LeCun, Zhuang Liu (`DOI: 10.1109/CVPR52734.2025.01388`, arXiv: 2503.10622)
* **Репозиторий проекта:** https://github.com
* **Наш репозиторий для MNIST (CPU):** https://github.com

## Быстрый старт

```bash
git clone https://github.com.git
cd transformers_without_normalization_itmo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Датасет, логи 12 прогонов и веса уже закоммичены в репозиторий.

## Проверка и инференс

```bash
# Тест предсказаний на MNIST
python predict.py --test-index 0
python predict.py --image data/examples/mnist_test_0_white_bg.png --invert

# Перезапуск обучения и генерации графиков
python train.py
python analyze.py
```

## Структура репозитория
* **`materials/`** — готовые материалы для сдачи (`Доклад_DyT.pptx`, `Отчет_DyT.docx`, текст выступления, вопросы).
* **`src/` и `third_party/DyT/`** — реализация TinyViT с механизмами DyT (`variant=official` и своя реализация `variant=own`), а также классический LayerNorm (`ln`) и вариант без нормализации (`none`).
* **`results/`** — логи, веса чеков, метрики, замеры устойчивости к шуму и бенчмарки скорости.
