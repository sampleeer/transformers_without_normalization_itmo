"""Создать и фактически выполнить демонстрационный ноутбук через IPython."""
import base64
import json
import os
import sys
from pathlib import Path
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
shell=InteractiveShell.instance()
cells=[]
count=0

def md(text):
    cells.append({"cell_type":"markdown","metadata":{},"source":text.splitlines(keepends=True)})

def code(text):
    global count
    count+=1
    with capture_output() as captured:
        result=shell.run_cell(text,store_history=False)
    if result.error_before_exec or result.error_in_exec:
        raise RuntimeError(result.error_before_exec or result.error_in_exec)
    outputs=[]
    if captured.stdout:outputs.append({"output_type":"stream","name":"stdout","text":captured.stdout.splitlines(keepends=True)})
    if captured.stderr:outputs.append({"output_type":"stream","name":"stderr","text":captured.stderr.splitlines(keepends=True)})
    for o in captured.outputs:
        outputs.append({"output_type":"display_data","data":o.data,"metadata":o.metadata})
    cells.append({"cell_type":"code","execution_count":count,"metadata":{},"source":text.splitlines(keepends=True),"outputs":outputs})

md("# Transformers without Normalization\n\nДемонстрация метода DyT по статье Zhu et al., CVPR 2025.\n\n[Статья](https://arxiv.org/abs/2503.10622) · [Официальный код](https://github.com/jiachenzhu/DyT)\n\nУчебное воспроизведение на MNIST. Сохранённые результаты уже включены. Все демонстрационные ячейки выполнены.\n\nАвторский модуль находится в `third_party/DyT/`, отдельная реализация — в `src/dyt.py`. Код и материалы подготовлены с помощью Codex по формуле статьи. Полный эксперимент ImageNet не воспроизводится.")
code("from pathlib import Path\nimport sys, json, csv, subprocess\nimport torch\nfrom IPython.display import Image, display\nfrom src.dyt import DyT\nfrom src.model import load_official\ntorch.set_num_threads(2)\nprint('Python:', sys.version.split()[0])\nprint('PyTorch:', torch.__version__)\nprint('Корень проекта:', Path.cwd())")
md("## 1 Формула и отдельная реализация\n\n$$y_c = \\gamma_c\\tanh(\\alpha x_c)+\\beta_c$$\n\nAlpha — один обучаемый скаляр на слой, gamma и beta — векторы каналов. Статистики активаций не вычисляются.")
code("import inspect\nprint(inspect.getsource(DyT.forward))\nlayer = DyT(channels=4)\nx = torch.tensor([[0., 1., 2., 10.]])\nprint('Вход:', x)\nprint('Выход:', layer(x).detach())\nprint('Параметров:', sum(p.numel() for p in layer.parameters()))")
md("## 2 Запуск неизменённого авторского модуля\n\nИмпортируется файл из зафиксированного официального репозитория. Эта ячейка действительно выполняет его forward.")
code("official_module = load_official()\nreference = official_module.DynamicTanh(4, channels_last=True)\nown = DyT(4)\nwith torch.no_grad():\n    expected, actual = reference(x), own(x)\nprint('Авторский output:', expected)\nprint('Собственный output:', actual)\nprint('max abs difference:', (expected - actual).abs().max().item())\nassert torch.equal(expected, actual)")
md("## 3 Проверки градиентов и полной модели")
code("result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], capture_output=True, text=True)\nprint(result.stdout + result.stderr)\nassert result.returncode == 0")
md("## 4 Обучение и сохранённые результаты\n\n12 запусков: четыре варианта, три seed, по 25 эпох. Checkpoint выбирается по validation accuracy. Для нового эксперимента: `python train.py --out results/repeat`. Следующая ячейка использует уже включённые результаты и не повторяет обучение, если они существуют.")
code("if not Path('results/main/metrics.csv').exists():\n    subprocess.run([sys.executable, 'train.py'], check=True)\n    subprocess.run([sys.executable, 'analyze.py'], check=True)\nelse:\n    print('Используем сохранённые результаты 12 завершённых запусков.')\nsummary = json.loads(Path('results/main/summary.json').read_text())\nfor name, r in summary.items():\n    print(f\"{name:10s} {r['test_accuracy_mean_pct']:.2f} ± {r['test_accuracy_std_pct']:.2f}%\")\nprint(); print('Сравнение обученных реализаций:')\nprint(Path('results/main/trained_equivalence.json').read_text())")
code("display(Image(filename='figures/training/learning_curves.png'))")
md("## 5 Применение сохранённой модели\n\nПоддерживается также собственный PNG: `python predict.py --image digit.png`. Белый фон можно инвертировать через `--invert`. Softmax score не является калиброванной вероятностью правильности.")
code("result = subprocess.run([sys.executable, 'predict.py', '--test-index', '0'], capture_output=True, text=True)\nprint(result.stdout)\nassert result.returncode == 0")
code("display(Image(filename='figures/predictions/prediction_examples.png'))\ndisplay(Image(filename='figures/predictions/confusion_matrix.png'))")
md("## 6 Использование на зашумлённых данных\n\nПервые 1000 test-изображений, Gaussian noise в шкале пикселей [0,1], общий шум для всех моделей. Модели не дообучаются на искажениях.")
code("display(Image(filename='figures/robustness/noise_robustness.png'))\ndisplay(Image(filename='figures/training/alpha_evolution.png'))")
md("## 7 Ограничения\n\nВ данном протоколе DyT уступил LayerNorm. Это не опровержение статьи: задача и масштаб другие, отдельного поиска гиперпараметров нет. Авторская и отдельная реализации совпадают в проведённых проверках. CPU benchmark отдельных слоёв не доказывает ускорение полной модели на GPU или после компиляции.\n\nОтчёт, презентация и текст выступления находятся в `materials/`. Подробные команды и соответствие пунктам задания — в `README.md`.")
notebook={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.10"}},"nbformat":4,"nbformat_minor":5}
for i,cell in enumerate(cells):cell["id"]=f"dyt-{i:02d}"
target=ROOT/"Демонстрация_DyT.ipynb"
target.write_text(json.dumps(notebook,ensure_ascii=False,indent=1))
print(f"Executed {count} code cells: {target}")
