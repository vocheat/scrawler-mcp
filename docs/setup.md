# Установка и подключение

Установите [Git](https://git-scm.com/downloads), [Node.js LTS с npm](https://nodejs.org/) и [uv](https://docs.astral.sh/uv/getting-started/installation/).
Python 3.12 подготовит uv. На Windows, macOS и Linux запустите в терминале следующие команды.

```sh
git clone https://github.com/festy23/scrawler-mcp.git
cd scrawler-mcp
uv run --no-project --python 3.12 tools/scrawler/install.py --json
```

Установщик скачивает закреплённую версию [Scrawler-open](https://github.com/Levos06/Scrawler-open),
веса модели и MathJax. Он создаёт отдельные окружения для модели и MCP и сохраняет пути к Node.js и uv
в `.scrawler-install.json`. Поле `"status": "ready"` означает, что установка завершена.
После обновления с версии без `src/` повторите установку один раз. Установщик подключит пакет из текущего клона к обоим окружениям.
Для проверки существующей установки добавьте `--check-only`. При смене путей к программам повторите обычную установку.

Перед использованием ознакомьтесь с [условиями и ограничениями](#условия-использования).
Для первого запуска через терминал перейдите к [пробному листу](pages.md).

Если установщик не находит программу, проверьте `git --version`, `node --version`, `npm --version`
и `uv --version` в новом окне терминала. В PowerShell используйте `npm.cmd --version`.
Если проверка сообщает об отсутствующих весах, окружении или MathJax, повторите установку без `--check-only`.
При проблемах с ускорителем задайте `SCRAWLER_DEVICE=cpu` в окружении процесса.
Если на CPU возникает `could not create a primitive`, дополнительно задайте `SCRAWLER_DISABLE_MKLDNN=1`.

## Работа с агентом

Откройте клон в клиенте с поддержкой навыков. Для генерации через MCP подключите локальный сервер по `stdio`
с помощью `mcp.command` и `mcp.args` из вывода установщика. Само наличие навыков сервер не подключает.
Настройки клиента, параметры инструментов и способы исправить ошибки описаны в соответствующих навыках.

| Запрос агенту | Навык |
|---|---|
| «Подключи Scrawler к Codex и проверь, видны ли инструменты» | [Настройка и диагностика](../.agents/skills/scrawler-mcp-setup/SKILL.md) |
| «Проверь, поместится ли решение на A4 с полями 7 мм, пока без PDF» | [Валидация и генерация](../.agents/skills/scrawler-mcp-generate/SKILL.md) |
| «Сделай рукописный PDF из этих страниц и сверь ответы» | [Генерация](../.agents/skills/scrawler-mcp-generate/SKILL.md) и [сверка](../.agents/skills/scrawler-mcp-review/SKILL.md) |
| «Покажи крупнее степень на втором листе готового задания» | [Просмотр страницы и вырезки](../.agents/skills/scrawler-mcp-review/SKILL.md) |

При генерации и проверке компоновки сервер создаёт папку `generations/<job_id>/`. Сохраните `job_id`, чтобы вернуться к результату.
Штрихи генерируются локально. Клиент может передавать текст, изображения и ответы инструментов провайдеру своей модели.

## Свой почерк

Подготовьте одну строку обычного текста длиной 30–50 символов без формул, подчёркиваний и исправлений.
Используйте собственный почерк или образец с согласия автора. Создайте локальный каталог `references/`.
Для автоматического выбора нужны два файла с одним именем.

- `my_line.npy` содержит траекторию пера. Получите её по [фото или скану](https://github.com/Levos06/Scrawler-open#your-reference-line)
  либо [из приложения для заметок](https://github.com/Levos06/Scrawler-open/tree/ed97ff135c8aee81236265cba5a3ec783ee60fab/tablet).
- `my_line.txt` содержит точную расшифровку той же строки в UTF-8.

### Подготовка по фотографии в macOS и Linux

Обрежьте снимок до одной строки, написанной тёмной ручкой на светлой бумаге, и сохраните как `references/my_line.png`.
Проверьте [условия использования трассировщика](https://github.com/Levos06/Scrawler-open/blob/ed97ff135c8aee81236265cba5a3ec783ee60fab/trace/TRAINING_DATA.md).
Следующие команды устанавливают дополнительные зависимости и загружают его веса.

```sh
uv pip install --python model/.venv/bin/python -r model/trace/requirements.txt
cd model
.venv/bin/python download_weights.py --tracer
.venv/bin/python trace/scrawler_trace.py ../references/my_line.png --out ../references/my_line.json --svg ../references/my_line.svg
.venv/bin/python make_ref.py ../references/my_line.json ../references/my_line.npy
cd ..
```

Сверьте `references/my_line.svg` с фотографией. Добавьте расшифровку в `references/my_line.txt`.

Без полной пары `my_line` генератор по умолчанию выберет публичный образец HWR200.
Чтобы явно выбрать пару `ivan.npy` и `ivan.txt`, передайте CLI
`--reference references/ivan.npy --reference-text references/ivan.txt` или MCP `"reference_name": "ivan"`.
За один запуск используется одна строка. Чтобы сравнить несколько образцов, запустите один и тот же текст
с одинаковым `--seed` в разных папках. Формы отдельных букв и знаков могут отличаться от оригинала.

## Условия использования

Код [Scrawler-open](https://github.com/Levos06/Scrawler-open/blob/ed97ff135c8aee81236265cba5a3ec783ee60fab/README.md#license)
распространяется по лицензии Apache-2.0. Для [весов](https://huggingface.co/levossadtchi/Scrawler-open)
действует CC BY-NC 4.0. Указывайте авторство и используйте веса только в некоммерческих целях.
Двуязычную модель автор разрешает использовать только в некоммерческих исследованиях.
Для [трассировщика фотографий](https://github.com/Levos06/Scrawler-open/blob/ed97ff135c8aee81236265cba5a3ec783ee60fab/trace/TRAINING_DATA.md)
действуют дополнительные ограничения.

Для кода [vocheat/scrawler-mcp](https://github.com/vocheat/scrawler-mcp/blob/c53170d3903ba76b082a9b64f4a4c08114c49688/README.md#ограничения)
автор исходного проекта отдельную лицензию пока не выбрал.
