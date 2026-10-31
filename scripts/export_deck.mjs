import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Presentation,PresentationFile} from '/Users/pavelnehaenko/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
import {buildDeck} from './deck_content.mjs';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
process.env.RUNTIME_NODE_MODULES='/Users/pavelnehaenko/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
process.env.RUNTIME_NODE='/Users/pavelnehaenko/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node';
const build=path.join(root,'.build');
const pres=Presentation.create({slideSize:{width:1280,height:720}});
const info=await buildDeck(pres,root);
await fs.writeFile(path.join(build,'deck_info.json'),JSON.stringify(info,null,2));
const speech=['# Текст выступления\n\nРасчётная длительность: 10–12 минут плюс демонстрация. Текст можно сокращать под регламент.\n'];
for(const item of info.speech)speech.push(`## Слайд ${item.slide}. ${item.title}\n\n${item.text}\n`);
speech.push('## Сценарий демонстрации\n\n1. Открыть терминал в корне проекта и активировать окружение.\n2. Выполнить `python -m unittest discover -s tests -v`.\n3. Открыть `src/dyt.py` и показать alpha, scale, shift и forward.\n4. Показать неизменённый `third_party/DyT/dynamic_tanh.py` и импорт в `src/model.py`.\n5. Выполнить `python predict.py --test-index 0` и `python predict.py --test-index 1`.\n6. Показать `results/main/metrics.csv`, `trained_equivalence.json` и графики.\n7. Для вопроса о повторном обучении показать команду `python train.py --out results/repeat`. Во время доклада обучение запускать необязательно.\n\nЕсли преподаватель требует запуск именно своего PNG, выполнить `python predict.py --image digit.png` или добавить `--invert` для белого фона.\n');
await fs.writeFile(path.join(root,'materials/Текст_выступления.md'),speech.join('\n'));
await (await PresentationFile.exportPptx(pres)).save(path.join(build,'candidate.pptx'));
const {finalizePresentation}=await import('/Users/pavelnehaenko/.codex/plugins/cache/openai-primary-runtime/presentations/26.1030.10813/skills/presentations/container_tools/artifact_tool_utils.mjs');
const skill='/Users/pavelnehaenko/.codex/plugins/cache/openai-primary-runtime/presentations/26.1030.10813/skills/presentations';
const result=await finalizePresentation({workspaceDir:root,candidatePath:path.join(build,'candidate.pptx'),finalPath:path.join(root,'materials/Доклад_DyT.pptx'),
  pythonExecutable:'/Users/pavelnehaenko/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit','--validate-bullet-geometry',...[5,6,8,9,14].flatMap(n=>['--require-native-table-slide',String(n)])],
  explicitTotalSlideCount:17,requiredNativeTableOwnerSlides:[5,6,8,9,14],requiredNativeChartOwnerSlides:[10,11,13],
  materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:['Arial','Courier New']},
  verifyArtifactToolImport:true,receiptPath:path.join(build,'deck_validation.json')});
console.log(JSON.stringify(result));
