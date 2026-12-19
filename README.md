# Scrawler MCP: рукописные листы A4 из текста

[![CI](https://github.com/vocheat/scrawler-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/vocheat/scrawler-mcp/actions/workflows/ci.yml)

**English.** Scrawler turns marked plain text into handwritten A4 pages with Russian text and LaTeX formulas, and ships as a local stdio MCP server. Send the repository link to your AI agent: it installs the pipeline, connects the server, solves the task or takes a ready solution, and returns a PDF. The pipeline runs on Windows, macOS and Linux on an NVIDIA GPU, Apple Silicon or the CPU. The model weights are for non-commercial use. See the [quick start](#быстрый-старт) and the [Scrawler MCP skill](.agents/skills/scrawler-mcp/SKILL.md).

## Что это такое

Scrawler — локальный генератор почерка. Он получает текст с формулами и одну строку почерка, а выдаёт листы A4, написанные от руки: PNG с разрешением 300 dpi, векторные SVG и PDF. Формулы собраны из рукописных штрихов: интегралы, знаки корня, дробные черты и квадратные скобки модель пишет по эталону, а MathJax задаёт каждому знаку размер и место.

В виде MCP-сервера Scrawler подключается к ИИ-агенту в Codex, OpenCode, Claude Desktop, Cursor и других клиентах с локальным `stdio`. Агент решает задачу или берёт готовое решение, размечает страницы в TXT и вызывает генерацию. Сервер проверяет разметку, создаёт PDF и PNG и отдаёт их агенту для сверки. Штрихи рассчитываются на машине пользователя.

## Быстрый старт

1. Установите Git, Node.js LTS с npm и `uv`. Python 3.12 скачает `uv`. [Команды для Windows, macOS и Linux](tools/scrawler/README.md#системные-инструменты)
2. Склонируйте репозиторий и запустите установщик из корня клона.

   ```sh
   git clone https://github.com/vocheat/scrawler-mcp.git Scrawler
   cd Scrawler
   uv run --no-project --python 3.12 tools/scrawler/install.py --json
   ```

   Дождитесь `status: ready`. Установщик подготовит модель, веса, MathJax и окружение сервера. Поля `mcp.command` и `mcp.args` содержат готовые пути для конфигурации.
3. [Подключите MCP-клиент](#подключение-mcp-клиента), откройте новый сеанс и попросите агента, например, «Реши задачи 12–14 и оформи решение от руки на A4». Для первого запуска можно попросить агента сгенерировать пробный лист по ссылке на этот репозиторий.

[Проверка подключения и пробный вызов](tools/scrawler/README.md#проверка-mcp-сервера) · [Инструкции для агента](.agents/skills/scrawler-mcp/SKILL.md) · [Генерация из терминала](#использование-без-mcp)

## Подключение MCP-клиента

Добавьте сервер `scrawler` к существующим настройкам клиента. Подставьте абсолютные пути из `mcp.command` и `mcp.args` вывода установщика. В примерах указан путь Windows, в macOS и Linux интерпретатор находится в `tools/scrawler/mcp/.venv/bin/python` внутри клона. Каждый аргумент храните отдельным элементом массива, в том числе когда в пути есть пробелы.

Для генерации задайте таймаут клиента больше `timeout_seconds` инструмента. По умолчанию у инструмента 600 секунд, у клиента можно задать 660 секунд. Для длинного задания увеличьте оба значения. После изменения настроек откройте новый сеанс.

### Codex

В пользовательском `~/.codex/config.toml` добавьте таблицу `mcp_servers.scrawler`. Таймауты заданы в секундах. [Справочник конфигурации Codex](https://learn.chatgpt.com/docs/config-file/config-reference)

```toml
[mcp_servers.scrawler]
command = "C:/Projects/Scrawler/tools/scrawler/mcp/.venv/Scripts/python.exe"
args = ["C:/Projects/Scrawler/tools/scrawler/mcp_server.py"]
startup_timeout_sec = 30
tool_timeout_sec = 660
```

Проверьте запись через `codex mcp list`. В интерактивном CLI команда `/mcp` показывает подключение и доступные инструменты. [MCP в Codex](https://developers.openai.com/codex/mcp)

### OpenCode

В проекте, из которого будете запускать OpenCode, добавьте сервер в `opencode.json` или `opencode.jsonc`. Для OpenCode V2 используйте `mcp.servers`. `codemode` со значением `false` открывает инструменты напрямую, а `protocol` со значением `legacy` использует инициализацию MCP по `stdio`. Таймаут в миллисекундах. [MCP в OpenCode](https://opencode.ai/docs/mcp-servers/)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "scrawler": {
        "type": "local",
        "command": [
          "C:/Projects/Scrawler/tools/scrawler/mcp/.venv/Scripts/python.exe",
          "C:/Projects/Scrawler/tools/scrawler/mcp_server.py"
        ],
        "protocol": "legacy",
        "codemode": false,
        "timeout": { "execution": 660000 }
      }
    }
  }
}
```

Для OpenCode V1 используйте структуру ниже. [Отличия конфигураций V1 и V2](https://opencode.ai/docs/migrate-v1#mcp-servers)

```json
{
  "mcp": {
    "scrawler": {
      "type": "local",
      "command": [
        "C:/Projects/Scrawler/tools/scrawler/mcp/.venv/Scripts/python.exe",
        "C:/Projects/Scrawler/tools/scrawler/mcp_server.py"
      ],
      "enabled": true
    }
  }
}
```

Из этого проекта выполните `opencode mcp list` и проверьте, что `scrawler` подключён.

В V2 таймаут `timeout.execution` можно настроить отдельно для Scrawler. В V1 поведение таймаута зависит от версии клиента.

### Клиенты с `mcpServers` в JSON

Этот формат подходит для `.cursor/mcp.json` и Claude Desktop. В Windows конфигурация Claude Desktop находится в `%APPDATA%/Claude/claude_desktop_config.json`, в macOS — в `~/Library/Application Support/Claude/claude_desktop_config.json`. Для другого клиента проверьте расположение файла, ключ раздела серверов и настройку таймаута. [Подключение локального MCP-сервера](https://py.sdk.modelcontextprotocol.io/get-started/real-host/)

```json
{
  "mcpServers": {
    "scrawler": {
      "command": "C:/Projects/Scrawler/tools/scrawler/mcp/.venv/Scripts/python.exe",
      "args": ["C:/Projects/Scrawler/tools/scrawler/mcp_server.py"]
    }
  }
}
```

Для расчёта на CPU задайте `SCRAWLER_DEVICE=cpu` в `env` записи сервера у Codex или клиента с `mcpServers`. В OpenCode используется `environment`. Если в журнале есть `could not create a primitive`, добавьте `SCRAWLER_DISABLE_MKLDNN=1`. [Настройки ускорения](tools/scrawler/README.md#установщик-и-ускорение)

Клиент может передавать аргументы инструментов и изображения своему провайдеру модели. Штрихи и экспорт рассчитываются локально.

## Так выглядит результат

![Пример рукописной страницы с формулами и местом под рисунок](assets/example-page.png)

Страница получена с публичным эталоном HWR200. Директива `@figure` оставляет справа от условия чистое место под рисунок.

<details>
<summary>Исходник страницы</summary>

```text
// @page id=01 format=A4
// @figure id=F01 anchor=B01 after=task_number side=right width_pct=30 height_mm=auto min_height_mm=46

// @block id=B01 role=setup task=12
12

Тело брошено вертикально вверх с начальной скоростью $v_0=20$ м/с. Через какое время оно окажется на высоте $h=15$ м? Сопротивлением воздуха пренебречь, $g=10$ м/с$^2$.
// @endblock

// @block id=B02 role=calculation task=12
Высота тела в момент времени $t$:
$h(t)=v_0t-\frac{gt^2}{2}.$

Подставим значения и получим квадратное уравнение:
$5t^2-20t+15=0,$
$t^2-4t+3=0.$

Его корни:
$t=\frac{v_0\pm\sqrt{v_0^2-2gh}}{g}=\frac{20\pm\sqrt{400-300}}{10}=\frac{20\pm10}{10}.$
// @endblock

// @block id=B03 role=generalization task=12
Ответ: $t_1=1$ с (подъём) и $t_2=3$ с (спуск).
// @endblock
```

</details>

## Возможности

- **Русский текст и формулы LaTeX.** Степени, индексы, дроби, корни, интегралы с пределами и скобки записываются полными выражениями в `$…$`. MathJax рассчитывает расположение элементов, модель почерка рисует знаки.
- **Разметка страниц в простом тексте.** Страница, логические блоки и пустые области для рисунков задаются директивами `@page`, `@block` и `@figure`. Переносы, поля, наклон строк и масштаб рассчитывает генератор.
- **Свой почерк по одной строке.** Достаточно одной строки текста длиной 30–50 символов с расшифровкой. Без своего образца используется публичный эталон HWR200.
- **Готовые файлы.** Для каждого листа создаются PNG, SVG и PDF, а также общий PDF со всеми страницами по порядку.
- **Автоматическая проверка читаемости.** Встроенный распознаватель перечитывает написанное, сомнительные формулы перерисовываются, а оставшиеся места собираются на лист вырезок `review-sheet.png`.
- **Воспроизводимость.** Одинаковые исходник, эталон и seed дают одинаковую компоновку. Проверка нескольких seed подряд показывает, устойчив ли лист.
- **Рукопись из PDF.** Локальный сценарий разбирает PDF с текстовым слоем или скан через Tesseract, показывает вырезки для сверки формул и затем пишет те же листы.
- **Работа через MCP.** Инструменты `validate_pages`, `generate_pages`, `redraw_fragments` и `inspect_image` проверяют разметку, запускают генерацию, перерисовывают отдельные фрагменты готового листа с сохранением масштаба и показывают агенту страницы. Задание продолжается теми же страницами после проверки компоновки, сбоя или таймаута: `resume_job_id` берёт штрихи из кэша и не пишет их заново.
- **Windows, macOS и Linux.** Одна команда установки. Ускорение на NVIDIA CUDA и Apple Silicon MPS выбирается автоматически, CPU работает медленнее.

## Использование без MCP

Положите исходники в `generations/<задача>/work/` и запустите генератор из корня репозитория. При запуске папка `output/` задачи должна отсутствовать.

```sh
model/.venv/bin/python tools/scrawler/generate.py --input 'generations/ИМЯ_ЗАДАЧИ/work'
```

```powershell
$env:PYTHONUTF8 = '1'
& ./model/.venv/Scripts/python.exe tools/scrawler/generate.py --input './generations/ИМЯ_ЗАДАЧИ/work'
```

Готовые страницы и общий `pages.pdf` появятся в `output/`, исходники и отчёт компоновки останутся в `work/`. [Пробный лист из терминала](tools/scrawler/README.md#пробная-генерация-из-терминала) · [Параметры генератора](tools/scrawler/README.md#3-запуск-одной-командой) · [Входной PDF](tools/scrawler/README.md#9-pdf--рукопись-pdf_pipelinepy)

## Формат исходника

Каждая страница — отдельный файл UTF-8. Директива `@page` задаёт лист, `@block … @endblock` — логический блок, `@figure` — чистую область для рисунка. Формулы записываются целиком в одиночных `$…$`. Служебные строки `//` не попадают в почерк. Прежний формат `pages.md` также поддерживается. [Правила разметки и примеры](tools/scrawler/README.md#2-размеченный-txt-основной-формат)

## Структура репозитория

| Путь | Назначение |
| --- | --- |
| `tools/scrawler/install.py` | Установщик: модель, окружения, веса, MathJax, зависимости сервера |
| `tools/scrawler/generate.py` | Генератор страниц: штрихи, компоновка, экспорт |
| `tools/scrawler/mcp_server.py` | Локальный MCP-сервер `stdio` с четырьмя инструментами |
| `tools/scrawler/mcp_smoke.py` | Проверка сервера из нового процесса с пробной генерацией |
| `tools/scrawler/source.py`, `layout.py`, `paginate.py` | Разбор разметки, компоновка и разбиение на страницы |
| `tools/scrawler/ink.py`, `ink_worker.py`, `legibility.py` | Штрихи текста и формул, проверка читаемости |
| `tools/scrawler/export.py` | Экспорт PNG, SVG и PDF и лист проверки |
| `tools/scrawler/pdf_*.py` | Разбор PDF, подготовка разметки и сценарий «PDF → рукопись» |
| `tools/scrawler/runtime.py`, `check_weights.py`, `fetch_weights.py` | Общие пути и поиск программ `uv` и `node`; проверка и загрузка весов закреплённой ревизии |
| `tools/scrawler/test_*.py` | Тесты |
| `references/` | Эталоны почерка: пара `my_line.npy` и `my_line.txt` |
| `generations/` | Папки задач с `work/` и `output/`; создаётся при первой генерации |
| `model/` | Код и веса Scrawler-open; скачивается установщиком |
| [.agents/skills/scrawler-mcp/SKILL.md](.agents/skills/scrawler-mcp/SKILL.md) | Инструкции агенту для работы через MCP |
| [tools/scrawler/README.md](tools/scrawler/README.md) | Техническое руководство по установке, разметке, генерации, MCP и публикации |
| [Публикация на GitHub](tools/scrawler/README.md#публикация-на-github) | Состав публикации и лицензии |

## Требования и производительность

| Требование | Значение |
| --- | --- |
| Операционные системы | Windows, macOS, Linux |
| Инструменты | Git, Node.js LTS с npm, `uv`; Python 3.12 скачивает `uv` |
| Место на диске | около 1,3 ГБ с CPU-сборкой PyTorch, около 3,7 ГБ со сборкой CUDA |
| Устройство расчёта | NVIDIA CUDA, Apple Silicon MPS или CPU; выбирается автоматически, `SCRAWLER_DEVICE=cpu` принудительно |

Время замеряли на коротком листе с текстом и формулами. [Пробный вызов MCP](tools/scrawler/README.md#пробный-вызов)

| Запуск | Windows 11, RTX 3070 | Debian 13, 4 vCPU без GPU |
| --- | --- | --- |
| Генератор из командной строки | 61 с | 63 с |
| Через MCP: проверка компоновки, затем экспорт | 102 с | 241 с |

Страница с 16 формулами и 16 фрагментами текста заняла около 5 минут на RTX 3070 и около 9 минут на четырёх ядрах CPU без GPU. Время растёт с числом формул: каждая пишется с проверкой распознавателем и при сомнении перерисовывается.

Установка в уже прогретый кэш `uv` заняла 104 с на Windows и 36 с на Debian. Первый раз `uv` скачивает PyTorch и остальные пакеты, а установщик — около 150 МБ весов и MathJax; скорость зависит от сети. Для клиента MCP задайте таймаут вызова инструмента больше 10 минут.

## Ограничения

- Модель может пропускать и менять буквы и ошибаться в формулах. Автоматические замечания помогают найти сомнительные места, но не гарантируют совпадение с исходником: готовые страницы нужно просматривать.
- Режим страниц поддерживает русский текст и формулы. Английский доступен в режиме отдельных строк `write_line.py` с двуязычной моделью.
- Генератор оставляет место под рисунки, но не рисует их.
- Не имитируйте чужой почерк без согласия его автора.
- Код модели — Apache-2.0, веса — CC BY-NC 4.0: некоммерческое использование с указанием авторства. Двуязычная модель и трассировщик фотографий — только для некоммерческого исследования. [Условия Scrawler-open](https://github.com/Levos06/Scrawler-open), [карточка весов](https://huggingface.co/levossadtchi/Scrawler-open), [условия трассировщика](https://github.com/Levos06/Scrawler-open/blob/ed97ff135c8aee81236265cba5a3ec783ee60fab/trace/TRAINING_DATA.md)
- Лицензия на код обвязки в этом репозитории пока не выбрана: по условиям GitHub его можно просматривать и форкать, а повторное использование требует разрешения автора.

## Где проверено

- **Windows 11, NVIDIA RTX 3070.** Чистая установка в новую папку с пробелом и кириллицей в пути, все тесты, генерация из командной строки, через MCP с обычным и с системным `PATH`, отдельная строка.
- **Debian 13 в виртуальной машине Hyper-V, 4 vCPU без GPU.** Та же установка, тесты и генерация, отдельная строка и сценарий «PDF → рукопись».
- **macOS на Apple Silicon (GitHub Actions, `macos-latest`).** Чистая установка, тесты и генерация через MCP с системным `PATH`; расчёт на CPU, потому что у виртуальной машины GitHub нет настоящего GPU: её ускоритель MPS время от времени останавливает процесс, а oneDNN не может собрать на ней ядра для CPU. На настоящем Mac MPS выбирается автоматически; если Metal всё же останавливает процесс штрихов, генератор один раз повторяет его на CPU. На настоящем железе MPS проверял автор модели, в этом репозитории — нет.

Автоматическая проверка [GitHub Actions](https://github.com/vocheat/scrawler-mcp/actions/workflows/ci.yml) после каждого изменения в `tools/scrawler/` выполняет чистую установку, тесты и пробную генерацию через MCP на `windows-latest`, `ubuntu-latest` и `macos-latest`; статус виден по значку в начале файла.
