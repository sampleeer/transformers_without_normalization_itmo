import fs from 'node:fs/promises';
import path from 'node:path';

const PAPER='https://arxiv.org/abs/2503.10622';
const REPO='https://github.com/jiachenzhu/DyT';
const C={ink:'#10233F',muted:'#46566C',paper:'#F7F8FA',blue:'#335C99',orange:'#DF6A32',green:'#18927C',purple:'#9C708F'};
export async function buildDeck(pres,root,{skipCover=false}={}) {
  const d=JSON.parse(await fs.readFile(path.join(root,'.build/presentation_data.json'),'utf8'));
  pres.theme.defaultFont='Arial';
  const titles=[]; const speech=[];
  const s=d.summary;
  const variants=['ln','official','own','none'];
  const labels={ln:'LayerNorm',official:'DyT авторский',own:'DyT собственный',none:'Без нормализации'};
  function text(slide,value,x,y,w,h,size=28,color=C.ink,bold=false,font='Arial') {
    const sh=slide.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
    sh.text=value;
    sh.text.style={fontSize:size,typeface:font,color,bold,verticalAlignment:'top'};
    return sh;
  }
  function page(title,note,source='results/main/metrics.csv') {
    const sl=pres.slides.add({width:1280,height:720,background:{fill:C.paper}});
    text(sl,title,64,44,1152,90,44,C.ink,true);
    const n=pres.slides.items.length;
    text(sl,String(n).padStart(2,'0'),1160,670,60,25,17,C.muted);
    sl.speakerNotes.text=note+'\n\nИсточники: '+source;
    titles.push(title);speech.push({slide:n,title,text:note,source});
    return sl;
  }
  function table(sl,values,{x=64,y=165,w=1152,h=350,widths=null,size=26}={}) {
    const opts={rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values};
    if(widths)opts.columnWidths=widths;
    const t=sl.tables.add(opts);
    t.borders.assign({fill:'#CCD5DF',width:1,style:'solid'});
    t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({
      textStyle:{typeface:'Arial',fontSize:size,color:C.ink},margins:{left:16,right:12,top:12,bottom:12},anchor:'center'});
    for(let i=0;i<values.length;i++) for(let j=0;j<values[0].length;j++){
      const cell=t.getCell(i,j);cell.fill=i===0?C.ink:(i%2?'#FFFFFF':'#EBF0F5');
      cell.text.style={fontSize:size,typeface:'Arial',color:i===0?'#FFFFFF':C.ink,bold:i===0};
    }
    return t;
  }
  async function picture(sl,name,x,y,w,h){
    const bytes=await fs.readFile(path.join(root,name));
    sl.images.add({dataUrl:'data:image/png;base64,'+bytes.toString('base64'),contentType:'image/png',alt:name,position:{left:x,top:y,width:w,height:h},fit:'contain'});
  }
  function chart(sl,categories,series,{x=64,y=150,w=1152,h=420,yTitle='',xTitle='',min,max}={}){
    series=series.map(s=>({...s,values:s.values.map(v=>Number(v.toPrecision(10)))}));
    const ch=sl.charts.add('line',{position:{left:x,top:y,width:w,height:h},title:'',categories,series,
      hasLegend:true,legend:{position:'bottom',textStyle:{typeface:'Arial',fontSize:21,fill:C.muted}},
      xAxis:{title:{text:xTitle,textStyle:{typeface:'Arial',fontSize:20}},textStyle:{typeface:'Arial',fontSize:18,fill:C.muted}},
      yAxis:{title:{text:yTitle,textStyle:{typeface:'Arial',fontSize:20}},min,max,textStyle:{typeface:'Arial',fontSize:18,fill:C.muted},majorGridlines:{fill:'#DEE5ED',width:1}},
      lineOptions:{smooth:false},chartFill:C.paper,plotAreaFill:C.paper,dataLabels:{showValue:false}});
    return ch;
  }
  let sl;
  if(!skipCover){
    sl=pres.slides.add({width:1280,height:720,background:{fill:C.paper}});
    text(sl,'Transformers without\nNormalization',64,170,1152,190,64,C.ink,true);
    text(sl,'Dynamic Tanh\nРазбор статьи и учебное воспроизведение',64,412,1120,90,30,C.muted);
    text(sl,'Zhu et al.   CVPR 2025',64,610,1100,32,23,C.muted);
    sl.speakerNotes.text='Доклад о статье Transformers without Normalization. Сначала объясню, чем Dynamic Tanh отличается от нормализации, затем покажу запуск авторского кода и отдельную реализацию метода. Практическая часть выполнена на MNIST, поэтому её численные результаты не являются повторением ImageNet.\nИсточник: '+PAPER;
  }
  titles.push('Transformers without Normalization');
  speech.push({slide:1,title:titles[0],text:'Рассматриваем статью Jiachen Zhu, Xinlei Chen, Kaiming He, Yann LeCun и Zhuang Liu, принятую на CVPR 2025. Цель практики — проверить DyT в небольшом трансформере, выполнить запуск авторского модуля и подготовить отдельную реализацию. Масштаб эксперимента учебный.',source:PAPER});
  sl=page('LayerNorm и мотивация замены',
    'LayerNorm для каждого токена вычисляет среднее и дисперсию по каналам. Это создаёт зависимость между выходами разных каналов. Авторы заметили, что совокупное отображение активаций в некоторых обученных моделях напоминает S-образную кривую. Это наблюдение мотивирует замену на tanh, но не доказывает равенство LayerNorm и DyT. Центральная область tanh почти линейна, большие аргументы насыщаются.',PAPER+' sections 2–4');
  text(sl,'LN(x) = γ ⊙ (x − μ) / √(σ² + ε) + β',64,190,1140,78,42,C.blue);
  text(sl,'μ и σ² вычисляются по каналам каждого токена',64,300,1135,55,30);
  text(sl,'Наблюдение авторов: некоторые отображения активаций\nимеют S-образную форму',64,418,1135,108,30,C.muted);
  text(sl,'Сходство формы мотивирует новую архитектуру',64,585,1135,48,28,C.orange,true);
  sl=page('Dynamic Tanh',
    'Полная формула включает три группы параметров. Alpha — один скаляр на слой. Gamma и beta имеют по одному значению на канал. Alpha обучается вместе с сетью, а на inference фиксирована. Статистики входных активаций не вычисляются. Значения после tanh лежат в диапазоне от минус единицы до единицы, но после gamma и beta общий выход этим диапазоном не ограничен. Мы начинаем с alpha 0.5, gamma 1 и beta 0.',PAPER+' equation 2');
  text(sl,'DyT(x) = γ ⊙ tanh(αx) + β',64,178,1152,90,54,C.orange,true);
  text(sl,'α  один обучаемый скаляр на слой',64,310,1120,55,31);
  text(sl,'γ, β  обучаемые векторы по каналам',64,395,1120,55,31);
  text(sl,'Инициализация: α = 0.5, γ = 1, β = 0',64,480,1120,55,31);
  text(sl,'Без среднего, дисперсии и агрегирования активаций',64,590,1120,45,27,C.muted);
  sl=page('Замена слоя в трансформере',
    'На схеме авторов видно, что меняется только нормализующий слой перед attention или FFN. Мы заменяем все пять LayerNorm в нашем TinyViT: по два в двух блоках и один перед классификатором. Attention, GELU и residual connections остаются. Это эксперимент с обучением с нуля. Простая замена в готовой обученной сети не обязана сохранять её предсказания.',PAPER+' Figure 1; src/model.py');
  await picture(sl,'materials/architecture_official.png',140,145,1000,405);
  text(sl,'Сохраняются attention, GELU и residual connections',64,595,1140,45,28,C.muted);
  sl=page('Результаты авторов на ImageNet',
    'Это опубликованные результаты авторов, а не результаты нашего запуска. Для ViT-B top-1 растёт с 82.3 до 82.5 процента, для ViT-L с 83.1 до 83.6. У ConvNeXt-B значения одинаковые. Таблица показывает работоспособность замены в крупных моделях, но не гарантирует улучшение на любой задаче. Наше воспроизведение далее использует MNIST и гораздо меньшую сеть.',PAPER+' Table 1; '+REPO);
  table(sl,[['Модель','LayerNorm, %','DyT, %'],['ViT-B','82.3','82.5'],['ViT-L','83.1','83.6'],['ConvNeXt-B','83.7','83.7'],['ConvNeXt-L','84.3','84.4']],{h:365,widths:[500,326,326]});
  text(sl,'Публикация авторов. Эти числа не получены в нашем эксперименте',64,585,1152,45,25,C.muted);
  sl=page('Протокол учебного эксперимента',
    'Мы используем 12 тысяч обучающих изображений, две тысячи validation и официальный test из десяти тысяч MNIST. Разбиение стратифицированное и фиксированное. Среднее и стандартное отклонение вычисляем только на train. Три seed меняют начальные веса модели, но не split. Для каждого seed начальные веса backbone и порядок батчей совпадают между вариантами. Лучший checkpoint выбирается по validation accuracy, test используется после обучения.', 'src/data.py; train.py; results/main/data_manifest.json');
  table(sl,[['Компонент','Настройки'],['Данные','MNIST: 12 000 train / 2 000 val / 10 000 test'],['Модель','2 блока, dim 48, 3 головы, patch 7×7'],['Обучение','AdamW, lr 0.003, batch 256, 25 эпох'],['Повторы','seed 11, 22, 33; общий split'],['Контроли','LayerNorm, DyT авторский, DyT свой, без LN']],{h:380,widths:[245,907],size:24});
  text(sl,'Обучение с нуля на CPU. Checkpoint выбирается по validation',64,580,1140,60,26,C.muted);
  sl=page('Собственная реализация DyT',
    'В собственной реализации alpha хранится отдельно от поканальных scale и shift. В прямом проходе выполняется tanh, после чего применяется аффинное преобразование. Параметры имеют те же математические роли, что в статье, но код хранится отдельно от авторского репозитория. Полный файл дополнительно проверяет форму и поддерживает каналы в начале или конце тензора. Эта реализация и материалы подготовлены с помощью Codex по формуле статьи.', 'src/dyt.py; '+PAPER+' equation 2');
  text(sl,'self.alpha = nn.Parameter(torch.tensor([0.5]))\nself.scale = nn.Parameter(torch.ones(channels))\nself.shift = nn.Parameter(torch.zeros(channels))\n\ndef forward(self, x):\n    bounded = torch.tanh(x * self.alpha)\n    return bounded * self.scale + self.shift',64,170,1152,310,27,C.ink,false,'Courier New');
  text(sl,'Сокращённый вариант для [..., C]. Полный код: src/dyt.py',64,560,1152,60,25,C.muted);
  sl=page('Запуск авторского кода и проверка',
    'Из официального репозитория зафиксирован commit aab5dde. Файл dynamic_tanh.py не менялся. Авторская функция convert_ln_to_dyt преобразует нашу исходную модель. С авторским модулем выполнены три полных обучения. Четыре теста проверяют выходы и градиенты, численный градиент, поэлементную независимость и эквивалентность всей модели. Дополнительно после обучения сравниваем logits на тысяче test-изображений для каждого seed.',REPO+' commit aab5dde0bc1bdd4410f687dad404c87b31808f90; results/verification.log; results/main/trained_equivalence.json');
  table(sl,[['Проверка','Результат'],['Выходы и градиенты слоя','Совпадают с авторским эталоном'],['Численный градиент','gradcheck пройден'],['Все пять LayerNorm','Заменены в обоих вариантах DyT'],['Обученные модели','Совпадение предсказаний: '+(100*Math.min(...d.equivalence.map(e=>e.prediction_agreement))).toFixed(0)+'%']],{h:355,widths:[485,667],size:26});
  text(sl,'Реально запущен авторский слой внутри TinyViT. Launcher ImageNet не запускался',64,580,1140,65,24,C.muted);
  sl=page('Точность на тестовой выборке MNIST',
    `На слайде среднее и выборочное стандартное отклонение по трём seed. LayerNorm: ${s.ln.test_accuracy_mean_pct.toFixed(2)} процента. Собственный DyT: ${s.own.test_accuracy_mean_pct.toFixed(2)} процента. Авторский и собственный DyT совпадают, что подтверждает корректность реализации. Разница DyT минус LN составляет ${(s.own.test_accuracy_mean_pct-s.ln.test_accuracy_mean_pct).toFixed(2)} процентного пункта. Преимущество из ImageNet на наш небольшой эксперимент не перенеслось. Мы не меняли настройки после просмотра test ради улучшения результата.`, 'results/main/metrics.csv; results/main/summary.json');
  table(sl,[['Вариант','Accuracy, %','Параметры','Обучение, с'],...variants.map(v=>[labels[v],`${s[v].test_accuracy_mean_pct.toFixed(2)} ± ${s[v].test_accuracy_std_pct.toFixed(2)}`,String(s[v].parameters),s[v].mean_train_seconds.toFixed(1)])],{h:355,widths:[405,290,230,227],size:25});
  text(sl,'Среднее ± выборочное std по 3 seed. Test: 10 000 изображений',64,580,1152,45,26,C.muted);
  sl=page('Кривые обучения',
    'График показывает среднюю validation accuracy по трём seed на каждой эпохе. Это не тестовая точность. Для каждого отдельного запуска выбор лучшей эпохи выполняется только по validation. Контроль без нормализации тоже учится, что ожидаемо для небольшой сети на простой задаче. Поэтому наш эксперимент проверяет реализацию и локальный эффект замены, но не позволяет делать вывод о необходимости нормализации в больших трансформерах.', 'results/main/*_history.json');
  const epochs=d.histories.ln[0].map(e=>String(e.epoch));
  chart(sl,epochs,['ln','own','none'].map(v=>({name:labels[v],values:epochs.map((_,i)=>100*d.histories[v].reduce((a,h)=>a+h[i].val_accuracy,0)/3),line:{fill:v==='ln'?C.blue:v==='own'?C.orange:C.purple,width:3}})),{yTitle:'Validation accuracy, %',xTitle:'Эпоха',min:0,max:100});
  text(sl,'Одинаковые гиперпараметры. Результаты усреднены по трём seed',64,615,1152,40,25,C.muted);
  sl=page('Обучение параметра α',
    'В каждом из пяти слоёв DyT есть собственный alpha. На графике показано среднее значение по трём seed. Стартовое значение одинаково и равно 0.5, но далее параметры адаптируются отдельно. Это демонстрирует смысл обучаемого масштаба. Alpha не является статистикой текущего батча и не меняется от входа во время inference.', 'results/main/own_seed*_history.json');
  const names=Object.keys(d.histories.own[0][0].alpha);
  chart(sl,epochs,names.map((name,j)=>({name:name.replace('blocks.','b').replace('.norm',' n').replace('final_norm','final'),values:epochs.map((_,i)=>d.histories.own.reduce((a,h)=>a+h[i].alpha[name],0)/3),line:{fill:[C.blue,C.orange,C.green,C.purple,'#817237'][j],width:3}})),{yTitle:'α, среднее по 3 seed',xTitle:'Эпоха'});
  text(sl,'Один скаляр на слой. Во время inference значения фиксированы',64,615,1152,40,25,C.muted);
  sl=page('Пример применения и ошибки',
    'Здесь предсказания сохранённой собственной модели с seed 11. В первых двух рядах по одному верному примеру каждого класса, в третьем — первые пять ошибок в порядке test set. Отбор явно подписан, поэтому галерея не оценивает долю ошибок. Для неё есть полная тестовая метрика. Значение p — softmax score выбранного класса, а не калиброванная уверенность. В наборе есть predict.py для применения к внешней картинке.', 'results/main/examples.json; predict.py; figures/predictions/prediction_examples.png');
  await picture(sl,'figures/predictions/prediction_examples.png',220,138,840,470);
  text(sl,'Seed 11. Два ряда верных примеров и первые пять ошибок теста',64,626,1152,35,24,C.muted);
  sl=page('Пример применения на зашумлённых данных',
    'Это отдельная демонстрация поведения готовых моделей. К первым тысяче test-изображений добавляется один и тот же Gaussian noise в масштабе пикселей от нуля до единицы. После добавления пиксели ограничиваются этим диапазоном и стандартизуются статистиками train. Веса не меняются. По оси x sigma, по оси y средняя accuracy. Такой тест показывает поведение при конкретном искажении, но не является общим доказательством устойчивости.', 'analyze.py; results/main/robustness.json');
  const sigmas=[0,.1,.2,.4,.6];
  chart(sl,sigmas.map(String),['ln','own','none'].map(v=>({name:labels[v],values:sigmas.map(sig=>100*d.robustness.filter(r=>r.variant===v&&r.sigma===sig).reduce((a,r)=>a+r.accuracy,0)/3),line:{fill:v==='ln'?C.blue:v==='own'?C.orange:C.purple,width:3},marker:{symbol:'circle',size:7}})),{yTitle:'Accuracy, %',xTitle:'σ шума, шкала пикселей [0,1]',min:0,max:100});
  text(sl,'1 000 тестовых изображений, одинаковый шум, среднее по трём seed',64,615,1152,40,24,C.muted);
  sl=page('Время работы отдельного слоя',
    'Показаны медианные времена CPU eager inference. Измеряется отдельный слой с float32 и двумя потоками, а не вся сеть. Для каждого размера тензора сравниваются LayerNorm и собственный DyT. Нельзя переносить эти цифры на GPU, torch.compile или другие размеры. В версии v2 статьи авторы отдельно указывают, что после оптимизации и компиляции DyT не даёт гарантированного ускорения.', 'results/main/layer_benchmark.json; '+PAPER+' v2, section 9 and Appendix C');
  table(sl,[['Тензор B×T×C','Слой','Медиана, мкс'],...d.timing.map(r=>[r.shape.join('×'),labels[r.variant],r.median_us.toFixed(2)])],{h:355,widths:[435,400,317],size:27});
  text(sl,'CPU, float32, 2 потока, без torch.compile. Это не benchmark всей сети',64,580,1152,65,25,C.muted);
  sl=page('Демонстрация на защите',
    'Для показа не нужно снова обучать все модели. Сначала запускаю тесты, затем классификацию одного test-изображения и внешнего PNG при необходимости. Далее показываю metrics.csv, историю обучения и сохранённые модели. Пункт запуска авторского кода подтверждают три official-запуска и неизменённый авторский файл. Пункт собственной реализации подтверждают src/dyt.py, тесты и три own-запуска. Примеры применения — распознавание, ошибки и шум. Материалы нужно понимать, окончательное решение о баллах принимает преподаватель.', 'README.md; results/verification.log; results/training.log');
  text(sl,'python -m unittest discover -s tests -v\n\npython predict.py --test-index 0\n\npython predict.py --image digit.png',64,175,1152,250,28,C.ink,false,'Courier New');
  text(sl,'15 баллов: авторский модуль и 3 запуска\n25 баллов: отдельная реализация, тесты и 3 запуска\n7 баллов: примеры использования сохранённых моделей',64,475,1152,145,28,C.muted);
  sl=page('Выводы и границы результата',
    `Метод реализован и работает. Авторская и отдельная реализации совпадают по выходам и градиентам, а после обучения — по предсказаниям. В нашем фиксированном протоколе DyT получил ${s.own.test_accuracy_mean_pct.toFixed(2)} процента против ${s.ln.test_accuracy_mean_pct.toFixed(2)} у LayerNorm. Это не подтверждает улучшение качества на MNIST и не опровергает результаты авторов на других масштабах. Ограничения: одна простая задача, маленькая сеть, три seed, одинаковые гиперпараметры без отдельного поиска. Универсальное ускорение, замену BatchNorm и сохранение функций готовой сети мы не утверждаем.`, 'results/main/summary.json; '+PAPER+' section 9');
  text(sl,'Реализация метода и запуск авторского кода подтверждены',64,170,1140,75,34,C.ink,true);
  text(sl,`MNIST: DyT ${s.own.test_accuracy_mean_pct.toFixed(2)}%   LayerNorm ${s.ln.test_accuracy_mean_pct.toFixed(2)}%`,64,285,1140,70,38,C.orange,true);
  text(sl,'Одна задача, небольшая сеть, три seed\nКачество зависит от масштаба и настроек\nУскорение зависит от реализации и устройства',64,405,1140,170,30,C.muted);
  sl=page('Источники',
    'Основной источник — статья Zhu et al., версия arXiv v2 и публикация CVPR 2025. Авторский код зафиксирован по commit. Данные — официальный MNIST. Собственные результаты находятся в проекте и связаны с сохранёнными checkpoints и журналами. Статья и изображения авторов обозначены отдельно от результатов нашего эксперимента.', PAPER+'; '+REPO+'; https://yann.lecun.com/exdb/mnist/');
  text(sl,'Zhu J., Chen X., He K., LeCun Y., Liu Z.\nTransformers without Normalization. CVPR 2025.\nhttps://arxiv.org/abs/2503.10622',64,170,1152,140,28);
  text(sl,'Официальный код\nhttps://github.com/jiachenzhu/DyT\ncommit aab5dde0bc1bdd4410f687dad404c87b31808f90',64,340,1152,130,25,C.muted);
  text(sl,'MNIST: https://yann.lecun.com/exdb/mnist/\nНаш эксперимент: results/main/ и README.md',64,520,1152,100,25,C.muted);
  return {titles,speech,slideCount:pres.slides.items.length};
}
