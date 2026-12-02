"""Собрать отчёт DOCX и ноутбук из фактических результатов. ML-обучение не запускается."""
import base64
import contextlib
import csv
import io
import json
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "materials"
DATA = json.loads((ROOT / ".build/presentation_data.json").read_text())
S = DATA["summary"]
LABELS = {"ln": "LayerNorm", "official": "DyT авторский", "own": "DyT собственный", "none": "Без нормализации"}
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.7)
sec.left_margin, sec.right_margin = Cm(2.0), Cm(2.0)
for name in ["Normal", "Title", "Heading 1", "Heading 2", "Caption"]:
    style = doc.styles[name]
    style.font.name = "Arial"
    style.font.color.rgb = RGBColor(0, 0, 0)
doc.styles["Normal"].font.size = Pt(10.5)
doc.styles["Normal"].paragraph_format.line_spacing = 1.12
doc.styles["Normal"].paragraph_format.space_after = Pt(7)
doc.styles["Title"].font.size = Pt(25)
doc.styles["Heading 1"].font.size = Pt(18)
doc.styles["Heading 1"].paragraph_format.space_after = Pt(10)
doc.styles["Heading 2"].font.size = Pt(12)
doc.styles["Caption"].font.size = Pt(9)
footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run("DyT   ").font.size = Pt(8)
fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE"); footer._p.append(fld)
doc.core_properties.title = "Transformers without Normalization"
doc.core_properties.subject = "Обзор статьи CVPR 2025 и воспроизведение Dynamic Tanh на MNIST"
doc.core_properties.author = ""

def p(text,style=None):
    return doc.add_paragraph(text,style)

def h(text):
    return doc.add_heading(text,level=1)

def page(title):
    doc.add_page_break(); h(title)

def equation(text):
    para=doc.add_paragraph(); para.alignment=WD_ALIGN_PARAGRAPH.CENTER
    math=OxmlElement("m:oMath"); run=OxmlElement("m:r"); t=OxmlElement("m:t");t.text=text
    run.append(t);math.append(run);para._p.append(math)
    para.paragraph_format.space_before=Pt(6);para.paragraph_format.space_after=Pt(12)

def table(headers,rows,widths=None):
    t=doc.add_table(rows=1, cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER
    t.autofit=False
    for j,head in enumerate(headers):t.rows[0].cells[j].text=head
    for row in rows:
        for cell,value in zip(t.add_row().cells,row):cell.text=str(value)
    for i,row in enumerate(t.rows):
        for j,cell in enumerate(row.cells):
            if widths:cell.width=Cm(widths[j])
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pr=cell._tc.get_or_add_tcPr()
            sh=OxmlElement("w:shd");sh.set(qn("w:fill"),"17304F" if i==0 else ("F0F3F7" if i%2==0 else "FFFFFF"));pr.append(sh)
            borders=OxmlElement("w:tcBorders")
            for side in ["top","left","bottom","right"]:
                edge=OxmlElement("w:"+side);edge.set(qn("w:val"),"single");edge.set(qn("w:sz"),"4");edge.set(qn("w:color"),"D9D9D9");borders.append(edge)
            pr.append(borders)
            margins=OxmlElement("w:tcMar")
            for side in ["top","left","bottom","right"]:
                e=OxmlElement("w:"+side);e.set(qn("w:w"),"90");e.set(qn("w:type"),"dxa");margins.append(e)
            pr.append(margins)
            for para in cell.paragraphs:
                para.paragraph_format.space_after=Pt(2)
                para.paragraph_format.space_before=Pt(2)
                if j>0:para.alignment=WD_ALIGN_PARAGRAPH.CENTER
                for run in para.runs:
                    run.font.size=Pt(9.5);run.font.bold=i==0
                    run.font.color.rgb=RGBColor(255,255,255) if i==0 else RGBColor(0,0,0)
        no_split=OxmlElement("w:cantSplit");row._tr.get_or_add_trPr().append(no_split)
    repeat=OxmlElement("w:tblHeader");t.rows[0]._tr.get_or_add_trPr().append(repeat)
    if widths:
        for col,width in zip(t.columns,widths):col.width=Cm(width)
    p("").paragraph_format.space_after=Pt(1)
    return t

def pic(name,width,caption):
    para=doc.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER
    para.add_run().add_picture(str(ROOT/name),width=Cm(width))
    para.paragraph_format.space_after=Pt(2)
    para.paragraph_format.keep_with_next=True
    cap=p(caption,"Caption");cap.alignment=WD_ALIGN_PARAGRAPH.CENTER

def code(lines):
    para=p(lines)
    para.paragraph_format.line_spacing=1.05
    for r in para.runs:r.font.name="Courier New";r.font.size=Pt(9)

doc.add_paragraph("Transformers without\nNormalization","Title")
p("Разбор статьи и воспроизведение Dynamic Tanh на MNIST")
p("CVPR 2025   Учебный проект   31 октября 2026 года")
h("Цель работы")
delta=S["own"]["test_accuracy_mean_pct"]-S["ln"]["test_accuracy_mean_pct"]
p(f"Подготовлен доклад по статье Zhu et al. [1], выполнено обучение модели с неизменённым авторским модулем и отдельной реализацией DyT. В фиксированном эксперименте TinyViT на MNIST собственный DyT получил {S['own']['test_accuracy_mean_pct']:.2f}% против {S['ln']['test_accuracy_mean_pct']:.2f}% у LayerNorm. Две реализации DyT совпали по проверяемым выходам и градиентам. Преимущество качества на этой учебной задаче не подтверждено.")
p("Работа включает теоретический разбор, код, журнал 12 обучений, сохранённые модели и примеры применения. Полное воспроизведение ImageNet и других крупных задач статьи в этот эксперимент не входит.")
h("Библиографические сведения")
p("Jiachen Zhu, Xinlei Chen, Kaiming He, Yann LeCun, Zhuang Liu. Transformers without Normalization. Proceedings of CVPR, 2025, pp. 14901–14911. DOI: 10.1109/CVPR52734.2025.01388. CVPR имеет ранг A* в CORE/ICORE [4]. Для анализа использована версия arXiv v2 от 14 июня 2025 года.")
h("Основная идея")
p("LayerNorm вычисляет среднее и дисперсию по каналам каждого токена. DyT заменяет этот расчёт поэлементной нелинейностью и обучаемым аффинным преобразованием:")
equation("LayerNorm(x) = γ ⊙ (x − μ) / √(σ² + ε) + β")
equation("DyT(x) = γ ⊙ tanh(αx) + β")
p("Здесь α — один обучаемый скаляр на слой, γ и β — векторы по каналам. В нашей реализации им соответствуют alpha, scale и shift. Начальные значения: 0.5, 1 и 0. DyT не вычисляет статистики активаций и не гарантирует нулевое среднее или единичную дисперсию выхода.")

page("1 Метод и результаты статьи")
p("Мотивацией служит наблюдение авторов: совокупное отображение входных и выходных активаций некоторых нормализующих слоёв напоминает S-образную кривую. Tanh почти линейна около нуля и насыщается при больших аргументах. Такое сходство не является утверждением о математической эквивалентности DyT и LayerNorm [1, разделы 3–4].")
pic(Path("materials/architecture_official.png"),15.8,"Рисунок 1. Замена нормализации на DyT. Источник: Zhu et al. [1], Figure 1")
p("При интеграции авторы сохраняют attention, FFN, GELU и residual connections. Заменяются нормализующие слои. Обучаемый α регулирует масштаб аргумента tanh, а γ и β восстанавливают требуемый масштаб выхода. После аффинного преобразования диапазон выхода не ограничен [−1, 1].")
table(["Модель на ImageNet", "LayerNorm top 1", "DyT top 1"], [["ViT-B","82.3%","82.5%"],["ViT-L","83.1%","83.6%"],["ConvNeXt-B","83.7%","83.7%"],["ConvNeXt-L","84.3%","84.4%"]],[7,5,5])
p("Таблица 1 содержит опубликованные результаты авторов [1, Table 1]. Эти значения не получены в нашем запуске. В версии v2 авторы отмечают, что после достаточной оптимизации/компиляции DyT не даёт гарантированного ускорения. Прямая замена BatchNorm в классических ConvNet также не является универсально успешной [1, раздел 9, приложения C–D].")

page("2 Протокол воспроизведения")
p("Учебный эксперимент проверяет корректность метода и поведение небольшой модели. Основная гипотеза: замена всех LayerNorm на DyT сохраняет возможность обучения TinyViT. Отдельно сравниваются качество и кривые обучения. Утверждение об обязательном улучшении точности не закладывается.")
table(["Компонент", "Значение"],[["Данные","MNIST, изображения 28×28, 10 классов"],["Split","12 000 train, 2 000 validation, 10 000 test"],["Выбор train и val","Стратифицированный, split seed 2025"],["TinyViT","Patch 7×7, 16 патчей + CLS, dim 48"],["Блоки","2 pre-norm блока, 3 головы, FFN 96, GELU"],["Замены","5 LayerNorm: 2 на блок и 1 перед head"],["Оптимизация","AdamW, lr 0.003, batch 256, 25 эпох"],["Расписание","Cosine decay до 5% исходного lr"],["Регуляризация","Weight decay 0.05 для ndim > 1, dropout 0"],["Градиенты","Clipping нормы до 1.0"],["Повторы","Seeds 11, 22, 33"],["Checkpoint","Максимальная validation accuracy"]],[5.1,11.9])
p("Для каждого seed начальные веса общего backbone и порядок батчей одинаковы между вариантами. Векторы и α не получают weight decay. Среднее и стандартное отклонение пикселей рассчитаны только по train. Test не используется для выбора эпохи, архитектуры или отдельного поиска гиперпараметров.")
p("Варианты: LayerNorm, авторский DyT, собственный DyT, полное удаление LayerNorm. Последний контроль имеет на 480 параметров меньше, чем LayerNorm. У каждого DyT на пять параметров больше, чем у LayerNorm, поскольку добавляется один скаляр α на каждый из пяти слоёв.")
p("Среднее ± std относится к разбросу по трём инициализациям при фиксированном split и test set. Это не доверительный интервал. Фактическое окружение и SHA-256 данных сохранены в results/main/environment.json и data_manifest.json.")

page("3 Запуск авторского кода и отдельная реализация")
p("Официальный репозиторий [2] зафиксирован на commit aab5dde0bc1bdd4410f687dad404c87b31808f90. Файл dynamic_tanh.py не редактировался. src/model.py импортирует DynamicTanh и применяет авторскую convert_ln_to_dyt к TinyViT. Выполнены три обучения variant=official с сохранением checkpoints. Авторские main.py и engine.py для ImageNet не запускались.")
p("Отдельный класс src/dyt.py реализует уравнение (2) статьи. Он поддерживает каналы в последней позиции [..., C] и в позиции [B, C, ...], проверяет размерность и не использует LayerNorm. Для последовательности основное вычисление выглядит так:")
code("self.alpha = nn.Parameter(torch.tensor([0.5]))\nself.scale = nn.Parameter(torch.ones(channels))\nself.shift = nn.Parameter(torch.zeros(channels))\n\ndef forward(self, x):\n    bounded = torch.tanh(x * self.alpha)\n    return bounded * self.scale + self.shift")
p("В полной реализации векторы масштабирования получают форму для broadcasting. Производная по x пропорциональна γ · α · (1 − tanh²(αx)). Насыщение может уменьшать градиенты. Это одна из причин не считать α произвольной несущественной константой.")
table(["Проверка", "Фактический результат"],[["Выходы и градиенты слоя","Авторский эталон, float64, допуск 1e−12"],["Численный градиент","torch.autograd.gradcheck пройден"],["Поэлементная независимость","Изменение другого канала не меняет элемент"],["Полная модель","Выходы совпадают, все 5 LayerNorm заменены"]],[6.1,10.9])
p("После обучения выполнено сравнение на 1000 test-изображениях для каждого seed. Максимальное абсолютное отличие logits: "+str(max(e["max_logit_abs_difference"] for e in DATA["equivalence"]))+". Доля совпадения предсказаний: 100%. Логи проверок и результаты находятся в verification.log и trained_equivalence.json.")
p("Авторство метода сохраняется за Zhu et al. Собственная реализация и материалы подготовлены по формуле статьи с помощью Codex. Перед защитой необходимо понимать код и учитывать правила курса об использовании ИИ.")

page("4 Результаты на MNIST")
table(["Вариант", "Accuracy mean ± std", "Параметры", "Время с"],[[LABELS[v],f"{S[v]['test_accuracy_mean_pct']:.2f} ± {S[v]['test_accuracy_std_pct']:.2f}%",S[v]["parameters"],f"{S[v]['mean_train_seconds']:.1f}"] for v in ["ln","official","own","none"]],[6.0,5.1,3.1,2.8])
p(f"DyT минус LayerNorm: {delta:+.2f} процентного пункта. В этом протоколе DyT обучается, но уступает LayerNorm. Совпадение авторского и собственного вариантов проверяет корректность реализации, а не превосходство метода. Время — среднее полного обучения с validation и сохранением checkpoint на данном CPU, без строгой изоляции фоновой нагрузки.")
pic(Path("figures/training/learning_curves.png"),16.5,"Рисунок 2. Train loss и validation accuracy. Линия — среднее, область — ±1 sample std по трём seed")
p("Контроль без нормализации также способен обучаться в этой маленькой сети. Поэтому из эксперимента нельзя заключить, что DyT необходим для MNIST, или что результаты статьи неверны. Гиперпараметры общие и не подбирались отдельно под каждый вариант.")
table(["Seed", "LN", "DyT авторский", "DyT свой", "Без LN"],[[str(seed)]+[f"{next(float(r['test_accuracy'])*100 for r in csv.DictReader((ROOT/'results/main/metrics.csv').open()) if r['variant']==v and int(r['seed'])==seed):.2f}%" for v in ["ln","official","own","none"]] for seed in [11,22,33]],[2.0,3.5,4.0,4.0,3.5])

page("5 Применение сохранённой модели")
p("Первый пример — классификация отдельной цифры из официального test set или внешнего PNG. predict.py загружает собственный checkpoint с seed 11, выполняет тот же preprocessing и выводит три наиболее вероятных по softmax класса. Для внешнего PNG нужны светлый штрих на тёмном фоне, обрезка лишних полей и положение цифры, близкое к MNIST.")
code("python predict.py --test-index 0\npython predict.py --image digit.png\npython predict.py --image digit.png --invert")
pic(Path("figures/predictions/prediction_examples.png"),16.5,"Рисунок 3. Seed 11. По одному верному примеру каждого класса и первые пять ошибок в порядке test set")
p("Галерея специально включает ошибки. Она не является случайной выборкой для оценки доли верных ответов. Полная оценка использует все 10 000 test-изображений. Значение p на рисунке — softmax score, а не калиброванная вероятность правильности.")
p("Второй пример — анализ ошибок. Полная матрица ошибок сохранена в figures/predictions/confusion_matrix.png и results/main/confusion_matrix.csv. Индивидуальные предсказания и softmax-векторы находятся в predictions_own_seed11.npz. Они позволяют посмотреть, какие пары цифр модель путает чаще всего.")

page("6 Шум и обучаемые параметры")
p("Третий пример использования — проверка поведения готовой модели на искажённых данных. Gaussian noise с σ ∈ {0, 0.1, 0.2, 0.4, 0.6} добавляется в исходном масштабе пикселей [0,1], затем значения ограничиваются этим диапазоном. Использованы первые 1000 test-изображений. Шум одинаков для всех моделей и seed, параметры моделей не изменяются.")
pic(Path("figures/robustness/noise_robustness.png"),15.4,"Рисунок 4. Средняя accuracy ± sample std по трём seed на зашумлённых данных")
p("Этот эксперимент иллюстрирует использование модели при конкретном сдвиге данных. Он не является универсальной оценкой OOD, сертификацией устойчивости или дополнительным подбором модели по test.")
pic(Path("figures/training/alpha_evolution.png"),15.4,"Рисунок 5. Пять обучаемых α. Каждая кривая усредняет соответствующий параметр по трём seed")

page("7 Время работы и ограничения")
p("Измерение отдельного слоя использует torch.utils.benchmark: CPU, float32, два потока, eager inference без torch.compile. В таблице медиана и межквартильный размах повторных измерений. Это локальные характеристики операций, не сравнительная стоимость всей модели.")
table(["B×T×C", "Слой", "Медиана мкс", "IQR мкс"],[["×".join(map(str,r["shape"])),LABELS[r["variant"]],f"{r['median_us']:.2f}",f"{r['iqr_us']:.2f}"] for r in DATA["timing"]],[5.0,5.1,3.5,3.4])
p("Стоимость tanh, реализация редукций, размер тензора, fusion, компиляция и устройство могут изменить результат. Отсутствие расчёта среднего и дисперсии само по себе не доказывает ускорение. Версия v2 статьи содержит соответствующее ограничение [1, раздел 9 и приложение C].")
h("Границы выводов")
p("Эксперимент охватывает одну простую задачу и маленькую сеть. Три seed дают лишь начальную оценку разброса. Отдельного поиска гиперпараметров нет. Результат нельзя переносить на ImageNet, генеративные модели или LLM. Замена нормализации не сохраняет автоматически функцию уже обученной сети.")
p("Диапазон tanh ограничен, но выход DyT после обучаемых γ и β не обязан лежать в [−1,1]. Alpha — параметр слоя, а не функция текущего входа. LayerNorm и DyT математически различны. BatchNorm выполняет другую роль и в экспериментах статьи не заменяется без потери качества.")
h("Вывод")
p(f"Запуск авторского модуля и отдельная реализация метода выполнены. В исследованном протоколе DyT достигает {S['own']['test_accuracy_mean_pct']:.2f} ± {S['own']['test_accuracy_std_pct']:.2f}% accuracy, LayerNorm — {S['ln']['test_accuracy_mean_pct']:.2f} ± {S['ln']['test_accuracy_std_pct']:.2f}%. Две реализации DyT совпадают в проведённых проверках. Получены воспроизводимые результаты и несколько примеров применения, однако преимущество DyT по точности здесь не подтверждено.")

page("8 Воспроизведение и материалы для сдачи")
table(["Пункт задания", "Подготовленное свидетельство"],[["Доклад","Презентация с заметками и текст выступления"],["Запуск кода статьи 15 баллов","3 official-запуска, авторский файл, журнал и checkpoints"],["Своя реализация 25 баллов","src/dyt.py, тесты, 3 own-запуска и результаты"],["Примеры 7 баллов","predict.py, ошибки, шумовой эксперимент, ноутбук"]],[6.2,10.8])
p("Окончательное соответствие требованиям и баллы определяет преподаватель. Комплект демонстрирует именно запуск авторского слоя в учебном стенде, а не запуск полного ImageNet pipeline.")
code("python3 -m venv .venv\nsource .venv/bin/activate\npython -m pip install -r requirements.txt\npython -m unittest discover -s tests -v\npython predict.py --test-index 0\n\n# Новое обучение с сохранением исходных результатов\npython train.py --out results/repeat\npython analyze.py --out results/repeat")
p("Данные, результаты и checkpoints включены в комплект. ML-код не требует runtime Codex. Документы уже собраны. Полные инструкции, условия сравнения и границы авторского кода описаны в README.md.")
h("Источники")
for value in [
    "[1] Zhu J. et al. Transformers without Normalization. CVPR 2025. arXiv:2503.10622v2. https://arxiv.org/abs/2503.10622. DOI: 10.1109/CVPR52734.2025.01388.",
    "[2] Jiachen Zhu. Official DyT code. https://github.com/jiachenzhu/DyT. Commit aab5dde0bc1bdd4410f687dad404c87b31808f90. MIT License.",
    "[3] LeCun Y., Cortes C., Burges C. MNIST handwritten digit database. https://yann.lecun.com/exdb/mnist/. Файлы MNIST и их SHA-256 включены в проект.",
    "[4] CORE/ICORE Conference Rankings. https://portal.core.edu.au/conf-ranks/. CVPR — A*. Проверено при подготовке подборки статей.",
    "[5] Собственные результаты: results/main/metrics.csv, summary.json, *_history.json, trained_equivalence.json, robustness.json, layer_benchmark.json. Полный журнал: results/training.log."]:
    para=p(value)
    for run in para.runs:run.font.size=Pt(9)
for tree in [doc._element, doc.styles.element]:
    for border in tree.xpath('.//w:pBdr'):
        border.getparent().remove(border)
doc.save(OUT/"Отчет_DyT.docx")
print(OUT/"Отчет_DyT.docx")
