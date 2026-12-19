# Публикация пайплайна на GitHub

Публичный репозиторий содержит исходники обвязки Scrawler, тесты и инструкции. После клонирования читатель устанавливает модель отдельно по зафиксированной версии из [INSTALL.md](INSTALL.md). Веса скачиваются с Hugging Face и хранятся локально. Подготовка в отдельной папке позволяет опубликовать только перечисленные ниже файлы.

## Исходники и лицензии

- Для лицензии собственного кода и документации укажите условия, выбранные их правообладателями. Если репозиторий выпускается как открытый исходный код, добавьте соответствующий корневой `LICENSE` в список публикуемых файлов. [Лицензирование репозитория на GitHub](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
- Исходники Scrawler-open берутся из upstream вместе с его `LICENSE` и `NOTICE` непосредственно при установке. Если впоследствии решите включить копию модели в репозиторий, сохраните файлы лицензии, атрибуцию и отметьте изменения согласно Apache-2.0. Отдельные иллюстрации и зависимости имеют собственные условия, указанные в upstream `NOTICE`. [NOTICE Scrawler-open](https://github.com/Levos06/Scrawler-open/blob/ed97ff135c8aee81236265cba5a3ec783ee60fab/NOTICE), [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Весовые файлы остаются у исходного издателя под CC BY-NC 4.0. Для двуязычной модели и трассировщика авторы дополнительно указывают режим некоммерческого исследования. Для весов трассировщика в upstream также зафиксирован открытый вопрос о ShareAlike. [Карточка весов](https://huggingface.co/levossadtchi/Scrawler-open), [условия трассировщика](https://github.com/Levos06/Scrawler-open/blob/ed97ff135c8aee81236265cba5a3ec783ee60fab/trace/TRAINING_DATA.md)

## Подготовьте отдельный каталог для публикации

Из корня рабочей копии запустите в PowerShell. Список намеренно перечисляет каждый файл. Если добавлены новые исходники, тесты или утверждённые публичные примеры, впишите только их конкретные пути.

```powershell
$releaseRoot = Join-Path (Split-Path -Parent (Get-Location).Path) ('scrawler-release-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff'))
New-Item -ItemType Directory -Path $releaseRoot -ErrorAction Stop | Out-Null

$publicFiles = @(
    '.gitignore'
    'README.md'
    'INSTALL.md'
    'MCP.md'
    'PUBLISH.md'
    'references/README.md'
    '.github/workflows/ci.yml'
    'assets/example-page.png'
    '.agents/skills/scrawler-mcp/SKILL.md'
    'tools/scrawler/README.md'
    'tools/scrawler/generate.py'
    'tools/scrawler/install.py'
    'tools/scrawler/check_weights.py'
    'tools/scrawler/fetch_weights.py'
    'tools/scrawler/runtime.py'
    'tools/scrawler/mcp_server.py'
    'tools/scrawler/mcp_smoke.py'
    'tools/scrawler/export.py'
    'tools/scrawler/ink.py'
    'tools/scrawler/ink_worker.py'
    'tools/scrawler/layout.py'
    'tools/scrawler/legibility.py'
    'tools/scrawler/paginate.py'
    'tools/scrawler/pdf_content.py'
    'tools/scrawler/pdf_extract.py'
    'tools/scrawler/pdf_markup.py'
    'tools/scrawler/pdf_pipeline.py'
    'tools/scrawler/source.py'
    'tools/scrawler/test_export.py'
    'tools/scrawler/test_generate.py'
    'tools/scrawler/test_ink_flow.py'
    'tools/scrawler/test_ink_shapes.py'
    'tools/scrawler/test_install.py'
    'tools/scrawler/test_layout.py'
    'tools/scrawler/test_mcp_server.py'
    'tools/scrawler/test_legibility.py'
    'tools/scrawler/test_pagination.py'
    'tools/scrawler/test_pdf_content.py'
    'tools/scrawler/test_pdf_pipeline.py'
    'tools/scrawler/test_source.py'
)

foreach ($file in $publicFiles) {
    $target = Join-Path $releaseRoot $file
    New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force -ErrorAction Stop | Out-Null
    Copy-Item -LiteralPath $file -Destination $target -ErrorAction Stop
}

Set-Location $releaseRoot
git init -b main
git add -- $publicFiles
git diff --cached --check
git diff --cached --stat
git diff --cached
```

Перед коммитом проверьте список и содержимое: `model/`, `generations/`, личные эталоны, локальные инструкции и параметры доступа должны оставаться в рабочей копии. В `references/` публикуется только `README.md`. Ссылки из публичных документов должны вести на файлы из этого списка, внешние источники или общедоступные примеры.

## Опубликуйте проверенный коммит

Установите GitHub CLI, если его нет. Выполните `gh auth status` и при необходимости `gh auth login --hostname github.com --web`. Сверьте активный аккаунт и владельца будущего репозитория. Подставьте имя владельца и свободное имя репозитория, затем из подготовленной папки выполните:

```powershell
git commit -m 'Publish Scrawler handwriting pipeline'
gh repo create OWNER/REPOSITORY --public --source . --remote origin --push
gh repo view OWNER/REPOSITORY --json nameWithOwner,visibility,url
```

В результате `visibility` должно быть `PUBLIC`, а указанная ссылка открываться без входа. Для проверки установки склонируйте опубликованный репозиторий в отдельную папку и пройдите [INSTALL.md](INSTALL.md) до пробного PDF. Если удалённый репозиторий уже существует, используйте его проверенный HTTPS-адрес как `origin` и отправьте коммит в согласованную ветку. [Вход через GitHub CLI](https://cli.github.com/manual/gh_auth_login), [создание репозитория](https://cli.github.com/manual/gh_repo_create)

## Обновите опубликованный репозиторий

Публичный репозиторий [vocheat/scrawler-mcp](https://github.com/vocheat/scrawler-mcp) создан, и его адрес записан как `origin` в рабочей копии. После проверки изменений добавляйте только файлы из списка `$publicFiles` выше и отправляйте их в `main`.

```powershell
git add -- $publicFiles
git status --short
git commit -m 'Describe the change'
git push origin main
gh run list --limit 3
```

Каталоги `model/`, `generations/`, личные эталоны в `references/`, `.scrawler-install.json` и промежуточная папка `.scrawler-model-*` исключены `.gitignore`, поэтому они не попадут в коммит. После отправки изменений в `tools/scrawler/` GitHub Actions по `.github/workflows/ci.yml` выполняет чистую установку, тесты и пробную генерацию через MCP на Windows, Ubuntu и macOS. Результаты видны на вкладке **Actions** репозитория и по значку состояния в README.
