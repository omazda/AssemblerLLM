# GemmaASM 1.0.0 для Windows x64

Чат с Gemma 3 1B IT работает локально на CPU. Для запуска нужны `gemma.exe` и три файла модели. Python, отдельные библиотеки и подключение к интернету во время разговора не требуются.

## Первый запуск

1. Распакуйте `GemmaASM-1.0.0-win-x64.zip` в отдельную папку.
2. Скопируйте `config.json`, `model.safetensors` и `tokenizer.json` в подпапку `models\gemma-3-1b-it` рядом с `gemma.exe`. Файлы модели в архивы не входят. Используйте [эту версию Google Gemma](https://huggingface.co/google/gemma-3-1b-it/tree/dcc83ea841ab6100d6b47a070329e1ba4cf78752) с учётом [условий Gemma](https://ai.google.dev/gemma/terms). Имена и SHA-256 трёх файлов указаны в `model.sha256`.
3. Откройте PowerShell в папке с `gemma.exe` и выполните

```powershell
.\gemma.exe --chat .\models\gemma-3-1b-it
```

Введите вопрос и нажмите Enter. Например, спросите «Назови столицу Франции одним словом». По умолчанию чат использует контекст до 32 768 токенов. Ключ `--context N` задаёт предел от 256 до 32 768 токенов. В него входят история, вопрос, служебные маркеры и ответ.

```powershell
.\gemma.exe --chat .\models\gemma-3-1b-it --context 4096 --max-tokens 128
```

| Команда | Действие |
| --- | --- |
| `/help` | Показать доступные команды. |
| `/summary` | Показать текущую сводку. |
| `/history` | Показать историю разговора. |
| `/compact` | Запросить сжатие истории. Нажмите Ctrl+C, чтобы отменить составление сводки или пересчёт контекста. |
| `/clear` | Начать новый разговор, очистив историю и сводку. |
| `/exit` | Завершить сеанс. |

История хранится в оперативной памяти. Сводка может пропускать детали. Сохраняйте важные сведения отдельно.

## Проверка модели

В папке с `gemma.exe` выполните следующие команды PowerShell. Проверка остановится на первом отсутствующем или изменённом файле.

```powershell
$checks = Get-Content -LiteralPath .\model.sha256 -Encoding UTF8 -ErrorAction Stop
foreach ($name in 'config.json','model.safetensors','tokenizer.json') {
    $path = Join-Path .\models\gemma-3-1b-it $name
    $sha = (Get-FileHash -LiteralPath $path -Algorithm SHA256 -ErrorAction Stop).Hash
    if ("$sha  $name" -notin $checks) {
        throw "Файл не совпадает с эталоном — $path"
    }
    Write-Host "OK  $path"
}
```

## Повторная упаковка из исходников

Для сборки нужны Windows x64, Visual Studio Build Tools с MSVC x64, Windows SDK и 64-разрядный Windows PowerShell 5.1 или PowerShell 7. В корне исходников запустите

```powershell
powershell.exe -NoProfile -File .\build.ps1 -Test
powershell.exe -NoProfile -File .\tools\release.ps1 -NoModel
```

Первая команда собирает программу и запускает автономные тесты. Вторая подходит для GitHub Actions на Windows. Ключ `-NoModel` отключает доступ к файлам модели, генерацию текста и запуск AppContainer. Скрипт проверяет формат `docs\model.sha256`, распаковывает оба архива, сверяет имена и хеши всех записей, повторно собирает программу из упакованных исходников и сравнивает SHA-256 исполняемых файлов.

Для дополнительной проверки на своей машине положите три файла модели в `models\gemma-3-1b-it`. Оставьте около 2 ГиБ свободного места для временной копии и выполните

```powershell
powershell.exe -NoProfile -File .\tools\release.ps1
```

Скрипт дополнительно проверит хеши файлов модели и запустит чат во временном Windows AppContainer с пустым `PATH`. Он проверит отсутствие сетевых разрешений, ответ на контрольный вопрос и список загруженных библиотек. После проверки удалит временный профиль и копию модели.

Оба режима создают в `dist` три файла. Для пробного запуска добавьте к любой команде упаковки `-Probe`. Результат попадёт в `build\release-probe`.

| Файл | Содержимое |
| --- | --- |
| `GemmaASM-1.0.0-win-x64.zip` | `gemma.exe`, `README.md` и `model.sha256` |
| `GemmaASM-1.0.0-source.zip` | Исходники MASM, автономные тесты, дополнительная сверка ядер с PyTorch, скрипты сборки и проверки, документация и `docs/model.sha256` |
| `SHA256SUMS.txt` | SHA-256 двух архивов |

Для сверки архивов сравните вывод `Get-FileHash .\dist\*.zip -Algorithm SHA256` с `dist\SHA256SUMS.txt`.

Для побайтного воспроизведения ZIP используйте те же файлы, версию PowerShell и среду .NET. Порядок и даты записей фиксированы. Способ сжатия в разных версиях .NET может отличаться.
