# Установка Scrawler на Windows, macOS и Linux

Пайплайн преобразует размеченный русскоязычный текст с формулами LaTeX в рукописные листы A4. Входной PDF можно разобрать отдельной командой, сверить текст и формулы с оригиналом и затем получить такие же листы. Установщик и генератор — сценарии Python: одни и те же команды работают в PowerShell, командной строке bash и zsh. Все команды ниже выполняйте из корня пайплайна, где находится этот файл, если в примере явно не меняется каталог.

## 1. Установите инструменты

Для чистой установки понадобятся интернет, Git, Node.js LTS с npm и `uv`. Python 3.12 установит `uv`. Откройте новое окно терминала после установки и проверьте, что все программы доступны.

**Windows.** При наличии WinGet выполните в PowerShell:

```powershell
winget install --id Git.Git -e
winget install --id OpenJS.NodeJS.LTS -e
winget install --id astral-sh.uv -e
```

Если WinGet недоступен, используйте официальные установщики. [Git for Windows](https://git-scm.com/install/windows), [Node.js](https://nodejs.org/en/download), [uv](https://docs.astral.sh/uv/getting-started/installation/)

```powershell
git --version
node --version
npm.cmd --version
uv --version
```

**macOS.** При наличии Homebrew:

```sh
brew install git node uv
```

Без Homebrew установите Git и Node.js LTS из официальных пакетов, а `uv` сценарием установки с сайта. [Git](https://git-scm.com/install/mac), [Node.js](https://nodejs.org/en/download), [uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
git --version
node --version
npm --version
uv --version
```

**Debian и Ubuntu.**

```sh
sudo apt install git nodejs npm curl
curl -LsSf https://astral.sh/uv/install.sh | sh
```

В старых выпусках дистрибутива пакет `nodejs` бывает очень старым: в этом случае поставьте LTS с [nodejs.org](https://nodejs.org/en/download). Проверка та же, что для macOS. Для остальных систем Linux установите Git и Node.js LTS средствами дистрибутива, а `uv` сценарием с сайта.

## 2. Запустите установщик

Склонируйте репозиторий по HTTPS-адресу из кнопки **Code** на GitHub и перейдите в каталог клона. Если уже открыли папку клона, переходите к установке.

```sh
git clone https://github.com/vocheat/scrawler-mcp.git Scrawler
cd Scrawler
```

Одна команда подготавливает всё остальное:

```sh
uv run --no-project --python 3.12 tools/scrawler/install.py
```

Установщик проверяет четыре программы из шага 1 и затем:

1. скачивает в `model/` закреплённую версию Scrawler-open, с которой проверена совместимость;
2. создаёт два окружения Python 3.12: `model/.venv` для модели и `tools/scrawler/mcp/.venv` для MCP-сервера;
3. ставит PyTorch, зависимости модели и сервера, а также закреплённые `pymupdf` 2.3 и `pillow` 13.0.0 для экспорта;
4. скачивает с Hugging Face веса `--site`: модели страниц и компоненты для русского текста, включая распознаватель, фиксированной ревизии;
5. ставит MathJax, который рассчитывает расположение элементов формул;
6. запоминает найденные пути к `uv` и `node` и ревизию весов в `.scrawler-install.json` и печатает готовую команду запуска MCP-сервера.

Повторный запуск безопасен: готовые части пропускаются. Параметры:

- `--json` печатает результат одним документом JSON, прогресс идёт в stderr; `status: ready` означает готовность;
- `--check-only` только проверяет модель, окружения, веса, MathJax и сохранённые пути, ничего не устанавливая;
- `--torch-backend cpu` выбирает CPU-сборку PyTorch для нового окружения модели. Существующая рабочая установка PyTorch сохраняется.

Веса скачиваются не веткой main, а коммитом из `WEIGHTS_REVISION` в `tools/scrawler/install.py`: две машины с одной версией пайплайна получают одни и те же веса, и пороги распознавателя настроены именно на них. Ревизия сохраняется в `.scrawler-install.json` и выводится установщиком (поле `weights_revision` в `--json`). Установка, сделанная до закрепления ревизии, проходит `--check-only` без перекачки; очередной запуск без `--check-only` сверяет файлы с закреплённой ревизией и записывает её — уже соответствующие файлы не скачиваются заново. Чтобы перейти на новую ревизию, замените значение `WEIGHTS_REVISION` на поле `sha` из https://huggingface.co/api/models/levossadtchi/Scrawler-open и запустите установщик: `--check-only` сообщит о расхождении, полный запуск скачает только изменившиеся файлы.

У кода Scrawler-open лицензия Apache-2.0, у весов CC BY-NC 4.0. Для двуязычной модели и трассировщика авторы дополнительно указывают режим некоммерческого исследования. [Исходники модели](https://github.com/Levos06/Scrawler-open), [карточка весов](https://huggingface.co/levossadtchi/Scrawler-open), [условия трассировщика](https://github.com/Levos06/Scrawler-open/blob/ed97ff135c8aee81236265cba5a3ec783ee60fab/trace/TRAINING_DATA.md)

При совместимой сборке PyTorch и драйвере NVIDIA генератор автоматически использует CUDA, на Apple Silicon — MPS, иначе считает на CPU. [Выбор сборки PyTorch в uv](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection) CPU подходит для работы, но генерация может занимать значительно больше времени. Переменная `SCRAWLER_DEVICE=cpu` заставляет модель считать на CPU в текущем сеансе. Если на CPU PyTorch останавливается с `could not create a primitive`, задайте также `SCRAWLER_DISABLE_MKLDNN=1`: библиотека oneDNN отключается, и распознаватель работает на универсальных ядрах. Так бывает в виртуальных машинах с процессором ARM, например на виртуальной машине GitHub, где автоматическая проверка поэтому считает на CPU.

Установщик запоминает найденные пути к `uv` и `node` в `.scrawler-install.json`. Настольные клиенты на macOS и Linux запускают сервер без `PATH` оболочки, поэтому сервер и генератор ищут эти программы сначала в записи установщика и только затем в `PATH`. После переустановки Node.js или `uv` в другое место запустите установщик ещё раз без `--check-only`.

## 3. Выполните пробную генерацию

Создайте папку задачи и положите в её `work/` исходник первой страницы в UTF-8.

```sh
mkdir -p generations/2026-12-19_smoke-test/work
```

```powershell
New-Item -ItemType Directory -Force ./generations/2026-12-19_smoke-test/work | Out-Null
```

Сохраните следующий текст как `generations/2026-12-19_smoke-test/work/page_01.txt`.

```text
// @page id=01 format=A4
// @block id=B01 role=setup task=1
1

Решим уравнение.
$x^2=1$.
// @endblock
```

Запустите генератор интерпретатором модели. В PowerShell это `model\.venv\Scripts\python.exe`, в bash — `model/.venv/bin/python`.

```sh
model/.venv/bin/python tools/scrawler/generate.py --input generations/2026-12-19_smoke-test/work --seed 42 --check-seeds 2
```

```powershell
& ./model/.venv/Scripts/python.exe tools/scrawler/generate.py --input generations/2026-12-19_smoke-test/work --seed 42 --check-seeds 2
```

Без явного эталона генератор берёт `references/my_line.npy` и `references/my_line.txt`, если есть оба файла, иначе публичный образец HWR200 из upstream с его расшифровкой; о выборе он сообщает в начале работы. Для пробы личные данные не нужны.

При успешном запуске в `output/` появятся `page1.png`, `page1.svg`, `page1.pdf` и `pages.pdf`. Если команда завершилась ошибкой, её причина — в последней строке `ERROR: …`; `work/layout-report.json` пишется только при успешном экспорте. Проверьте `work/layout-report.json`, замечания в финальном выводе и `work/review-sheet.png`, если генератор создал лист проверки. Откройте `page1.png` и сверьте текст, степень и знак равенства. Модель может пропускать буквы и ошибаться в формулах. Порядок проверки и перерисовки фрагментов описан в [руководстве по генерации](tools/scrawler/README.md).

Для очередной задачи создавайте отдельный `generations/<задача>/work/`, храните исходники в UTF-8, по одному TXT на страницу, и указывайте путь к папке `work/` или список файлов. Если передаёте `work/`, держите текст расшифровки эталона за пределами этой папки. При повторном экспорте сохраните прежний `output/` в другом месте: при старте этот каталог должен отсутствовать.

## 4. Используйте свой эталон

Возьмите одну строку обычного текста длиной примерно 30–50 символов. Используйте собственный почерк или почерк человека, давшего согласие. Штрихи можно извлечь из файла приложения заметок или передать напрямую как JSON с последовательностью штрихов. `make_ref.py` преобразует JSON в NPY. [Поддерживаемые форматы и инструкции](https://github.com/Levos06/Scrawler-open/blob/ed97ff135c8aee81236265cba5a3ec783ee60fab/tablet/README.md)

Для фотографии обрежьте снимок до одной хорошо читаемой строки. При допустимом использовании трассировщика поместите снимок в локальный `references/my_line.png`, затем из корня пайплайна выполните команды ниже. Они устанавливают OpenCV в окружение модели, скачивают веса трассировщика и получают из снимка JSON, SVG и NPY. В PowerShell интерпретатор модели — `model\.venv\Scripts\python.exe`, переход в `model/` — `Set-Location ./model`, а в конце вернитесь через `Set-Location ..`.

```sh
uv pip install --python model/.venv/bin/python opencv-python
cd model
.venv/bin/python ./download_weights.py --tracer
.venv/bin/python ./trace/scrawler_trace.py ../references/my_line.png --out ../references/my_line.json --svg ../references/my_line.svg
.venv/bin/python ./make_ref.py ../references/my_line.json ../references/my_line.npy
cd ..
```

Откройте `references/my_line.svg` и проверьте, что линия сохранилась и соседние строки не попали в штрихи. Запишите точную расшифровку в `references/my_line.txt` в UTF-8. Если оба файла называются `my_line.npy` и `my_line.txt`, генератор и MCP-сервер найдут их автоматически. При других именах передайте оба пути через `--reference` и `--reference-text`, а в MCP — `reference_name` без расширения.

## 5. Преобразуйте PDF

Для PDF с текстовым слоем достаточно основной установки. Для сканов можно установить Tesseract и языковые данные `rus` и `eng`. Проверьте `tesseract --version` и `tesseract --list-langs` в новом окне терминала. Без Tesseract можно вручную расшифровать страницы по локальным вырезкам из PDF. [Установка Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html)

Передайте путь к исходному файлу: папка `generations/` и папка задачи создаются сами.

```sh
uv run --no-project --python 3.12 --with pymupdf==2.3 --with pillow==13.0.0 python tools/scrawler/pdf_pipeline.py --input '/путь/к/исходнику.pdf' --prepare-only
```

```powershell
uv run --no-project --python 3.12 --with pymupdf==2.3 --with pillow==13.0.0 python tools/scrawler/pdf_pipeline.py --input 'C:/путь/к/исходнику.pdf' --prepare-only
```

Сценарий выведет путь к папке задачи. Если заданию нужна сверка, код выхода `3` означает, что нужно заполнить `work/pdf-review.json` по исходнику и вырезкам в `work/`, затем повторить запуск с `--resume <папка-задачи> --prepare-only`. При успешном завершении с `--prepare-only` проверьте TXT и отчёт компоновки в `work/`. После проверки уберите `--prepare-only`, чтобы экспортировать листы в `output/`. Свои эталоны передаются через `--reference` и `--reference-text`. Общие с генератором: `--seed`, `--margin-mm`, `--check-seeds`, `--reference`, `--reference-text`. Только у PDF-сценария: `--pages`, `--min-size-factor`, `--ocr`, `--ocr-lang`, `--review-file`, `--prepare-only`. Все параметры, формат сверки и коды выхода описаны в [разделе о PDF руководства](tools/scrawler/README.md#9-pdf--рукопись-pdf_pipelinepy).

## 6. Сгенерируйте отдельную строку

Для русской строки используется установленный `--site`. Для английской дополнительно выполните `download_weights.py --bilingual` в каталоге `model` и передайте `--model bilingual`. Режим отдельных строк не обрабатывает формулы LaTeX.

```sh
PYTHONUTF8=1 model/.venv/bin/python model/write_line.py 'Пробная строка.' generations/single-line
```

```powershell
New-Item -ItemType Directory -Force ./generations | Out-Null
& ./model/.venv/Scripts/python.exe ./model/write_line.py 'Пробная строка.' ./generations/single-line
```

В этом примере `write_line.py` сам использует образец HWR200 и расшифровку из upstream. Для собственного образца передайте `--ref` с полным путём к NPY и `--ref-text` с самим текстом строки. Этот интерфейс `--ref-text` отличается от параметров генератора страниц, где указывается путь к файлу расшифровки.

## Если установка остановилась

| Симптом | Действие |
| --- | --- |
| `node` или `uv` не найдены | Закройте терминал, откройте новое окно и проверьте команды из шага 1. |
| Не найден интерпретатор `model/.venv` | Запустите установщик из шага 2. |
| В ошибке указан путь `ckpt_…` | Запустите установщик из шага 2: он докачет недостающие веса. |
| `Scrawler-open weights are recorded at revision …` | Запустите установщик без `--check-only`: он приведёт веса к закреплённой ревизии. |
| MathJax отсутствует | Запустите установщик либо выполните `npm --prefix ./model/tools/mathjax ci` из корня. |
| `CUDA available False` на машине с NVIDIA | Проверьте драйвер, `nvidia-smi` и сборку PyTorch. Для расчёта на CPU задайте `SCRAWLER_DEVICE=cpu`. |
| На Mac генерация оборвалась с `Handwriting generation failed` и отрицательным кодом | Ускоритель Metal остановил процесс штрихов. Генератор один раз повторяет штрихи на CPU сам; чтобы всегда считать на CPU, задайте `SCRAWLER_DEVICE=cpu`. |
| `RuntimeError: could not create a primitive` при расчёте на CPU | oneDNN не может собрать ядро распознавателя на этом процессоре. Задайте `SCRAWLER_DISABLE_MKLDNN=1`. |
| MCP-клиент отвечает `Missing uv` или `model/.venv` | Запустите установщик без `--check-only`, затем перезапустите клиент. |
| Не найден `references/my_line.*` | Генератор возьмёт публичный эталон HWR200. Свой подготовьте по шагу 4. |
| `output` уже существует | Сохраните прежний результат под другим именем и повторите команду. |
