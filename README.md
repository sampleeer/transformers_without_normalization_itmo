# Transformers without Normalization

Статья Jiachen Zhu, Xinlei Chen, Kaiming He, Yann LeCun, Zhuang Liu, **CVPR 2025 (A\*)**.
DOI конференционной статьи: [10.1109/CVPR52734.2025.01388](https://doi.org/10.1109/CVPR52734.2025.01388).
[Статья](https://arxiv.org/abs/2503.10622), [страница проекта](https://jiachenzhu.github.io/DyT/),
[официальный код](https://github.com/jiachenzhu/DyT).

В проекте выполнено **учебное воспроизведение метода на MNIST**. Полные результаты на ImageNet, LLM и других задачах из статьи здесь не воспроизводятся.
В авторском README для ViT используется 8 узлов по 8 GPU. Наш эксперимент рассчитан на CPU.

## Репозиторий и быстрый старт

```bash
git clone https://github.com/sampleeer/transformers_without_normalization_itmo.git
cd transformers_without_normalization_itmo
```

[Презентация PPTX](materials/Доклад_DyT.pptx) · [Слайды PDF](materials/Доклад_DyT.pdf) · [Отчёт PDF](materials/Отчет_DyT.pdf) · [Отчёт DOCX](materials/Отчет_DyT.docx)

Данные MNIST, результаты 12 обучений и сохранённые модели уже включены. После установки зависимостей демонстрация не требует загрузки данных или повторного обучения.

## Что сдавать

- `materials/Доклад_DyT.pptx` — презентация с заметками докладчика.
- `materials/Доклад_DyT.pdf` — версия слайдов для просмотра.
- `materials/Отчет_DyT.docx` и `materials/Отчет_DyT.pdf` — теория, эксперимент, результаты, ограничения и источники.
- `materials/Текст_выступления.md` — текст доклада и сценарий демонстрации.
- `materials/Вопросы_к_защите.md` — вопросы и ответы для подготовки.
- Код, исходные результаты, обученные модели и неизменённый авторский модуль в этом каталоге.

## Соответствие пунктам задания

| Пункт |  материал | Проверяемое свидетельство |
|---|---|---|
| Доклад | Презентация, отчёт, текст выступления | Формула, мотивация, результаты и ограничения статьи |
| Запуск реализации из статьи, 15 баллов | Неизменённый `third_party/DyT/dynamic_tanh.py` импортируется и применяется через авторскую `convert_ln_to_dyt` | Три полных запуска TinyViT с `variant=official`, лог и checkpoints |
| Собственная реализация, 25 баллов | `src/dyt.py`, интеграция в `src/model.py`, цикл обучения `train.py` | Тесты выходов и градиентов, три запуска `variant=own` |
| Примеры использования, 7 баллов | `predict.py`, `analyze.py` | Распознавание цифр, анализ ошибок и эксперимент с шумом |

Эта таблица связывает материалы с критериями. Решение о выставлении баллов принимает преподаватель.
Основной исследовательский метод принадлежит авторам статьи. Собственная реализация в комплекте написана по её формуле с помощью Codex; перед защитой нужно разобраться в коде и соблюдать правила курса об использовании ИИ.

## Быстрый запуск

Python 3.10 или новее. Выполнять команды **из корня этого проекта**.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python predict.py --test-index 0
python predict.py --test-index 1
```



```bash
python predict.py --image digit.png
# Для чёрной цифры на белом фоне:
python predict.py --image digit.png --invert
```


```bash
python predict.py --image data/examples/mnist_test_0.png
python predict.py --image data/examples/mnist_test_0_white_bg.png --invert
```

Это сохранённое первое изображение MNIST test, а не независимый внешний набор данных. Оба вызова проверены, выводы сохранены в `results/demo_png*.json`.

Картинка уменьшается до 28×28. Лучше заранее обрезать лишние поля и центрировать цифру.
Высокое качество на MNIST не гарантирует такое же качество на произвольном почерке.
Вывод softmax не является калиброванной вероятностью правильного ответа.

## Повторить эксперимент

```bash
# 12 обучений: четыре варианта, три seed, 25 эпох
python train.py
python analyze.py
```

Уже завершённые запуски пропускаются. Для чистого повторения с сохранением исходных результатов:

```bash
python train.py --out results/repeat
python analyze.py --out results/repeat
```

`analyze.py` пересоздаёт графики в [`figures/training/`](figures/training/) (обучение и точность), [`figures/predictions/`](figures/predictions/) (предсказания и ошибки) и [`figures/robustness/`](figures/robustness/) (устойчивость к шуму) и данные для сборки презентации из указанного набора результатов.
Для быстрого пробного обучения без перезаписи основного эксперимента:

```bash
python train.py --variants ln official own --seeds 11 --epochs 2 \
  --train-size 2000 --val-size 500 --out results/quick
```

## Протокол

- Один фиксированный  split: 12 000 train и 2 000 validation из официальных 60 000 обучающих MNIST.
- Официальные 10 000 test используются после выбора checkpoint по validation accuracy.
- Среднее и стандартное отклонение пикселей вычисляются только на train.
- TinyViT: patch 7×7, 16 патчей и CLS, два блока, размерность 48, три головы, FFN 96, dropout 0.
- AdamW, lr 0.003, cosine decay до 5% начальной lr, batch 256, 25 эпох, gradient clipping 1.0.
- Weight decay 0.05 только для параметров с ndim > 1. Векторы и alpha не получают weight decay.
- Seeds 11, 22, 33. Для парных вариантов совпадают начальные веса backbone и порядок батчей.
- Варианты `ln`, `official`, `own`, `none`. В DyT заменены все пять LayerNorm. GELU, attention и residual connections сохранены.
- Выбор checkpoint по validation accuracy, при равенстве сохраняется более ранний.
- Mean ± sample standard deviation по трём seed. Это не доверительный интервал и не доказательство статистической значимости.

## Где находятся свидетельства запуска

- `results/training.log` — полный журнал обучения.
- `results/verification.log` — проверки реализации.
- `results/main/environment.json` — фактическое окружение и параметры.
- `results/main/data_manifest.json` — split и SHA-256 исходных данных.
- `results/main/metrics.csv`, `summary.json` — индивидуальные и агрегированные метрики.
- `results/main/*_history.json` — значения по всем эпохам.
- `results/main/trained_equivalence.json` — совпадение обученных авторских и собственных моделей.
- `results/main/checkpoints/*.pt` — лучшие модели.
- `results/main/robustness.json` — шумовой эксперимент на первых 1000 test-изображений.
- `results/main/layer_benchmark.json` — локальное CPU-измерение отдельных слоёв без компиляции.

## Граница авторского и собственного кода

`third_party/DyT/` — официальный репозиторий, commit `aab5dde0bc1bdd4410f687dad404c87b31808f90`, лицензия MIT сохранена.
Авторский файл не редактировался. `src/model.py` импортирует его напрямую.
Авторские `main.py`/`engine.py` на ImageNet не запускались. Выполнено реальное обучение нашей небольшой модели с авторским слоем и авторской функцией конвертации.

`src/dyt.py` — отдельная реализация формулы с собственными именами параметров и проверкой формы.
`src/model.py`, `src/data.py`, `train.py`, `analyze.py`, `predict.py`, тесты и материалы доклада подготовлены в этом проекте.
Тесты сравнивают обе реализации при одинаковых параметрах. Сравнение методов проводится между LN, DyT и удалением нормализации; совпадение двух реализаций DyT служит проверкой корректности.


