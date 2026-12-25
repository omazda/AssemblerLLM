# GemmaASM

[![GitHub Release](https://img.shields.io/github/v/release/omazda/AssemblerLLM?label=Windows%20x64)](https://github.com/omazda/AssemblerLLM/releases/latest)
[![MASM x64](https://img.shields.io/badge/MASM-x86--64-164677)](https://github.com/omazda/AssemblerLLM/tree/main/src)

**Локальный консольный чат с Gemma 3 1B IT для Windows x64.** Загрузчик весов, токенизатор, 26 слоёв трансформера, выбор токена и управление историей написаны на ассемблере MASM x64. Программа работает на CPU. Для разговора достаточно `gemma.exe` и трёх файлов модели. Python, GPU и подключение к сети во время чата не требуются.

[Скачать для Windows](https://github.com/omazda/AssemblerLLM/releases/latest) · [Проверить архивы](SECURITY.md#проверка-выпуска-100) · [Собрать из исходников](#сборка-и-тесты) · [Статус CI](https://github.com/omazda/AssemblerLLM/actions/workflows/ci.yml) · [Что изменилось](CHANGELOG.md)

## Первый запуск

1. Распакуйте `GemmaASM-1.0.0-win-x64.zip` из [выпуска v1.0.0](https://github.com/omazda/AssemblerLLM/releases/tag/v1.0.0).
2. Откройте [поддерживаемую ревизию Google Gemma 3 1B IT](https://huggingface.co/google/gemma-3-1b-it/tree/dcc83ea841ab6100d6b47a070329e1ba4cf78752) и получите доступ к файлам модели на условиях Google. Скачайте `config.json`, `tokenizer.json` и `model.safetensors` в папку `models\gemma-3-1b-it` рядом с программой. [Сверьте SHA-256](docs/release.md#проверка-модели).
3. Откройте PowerShell в папке с программой и выполните

```powershell
.\gemma.exe --self-test
.\gemma.exe --chat .\models\gemma-3-1b-it --stats
```

Введите вопрос и нажмите Enter. Ответ появляется по мере генерации. По умолчанию программа выделяет до 128 токенов на ответ. Если видите `stop_reason=limit`, увеличьте лимит при следующем запуске.

```powershell
.\gemma.exe --chat .\models\gemma-3-1b-it --max-tokens 512
```

Для одного запроса в PowerShell 7 можно использовать конвейер. Ответ идёт в stdout, статистика — в stderr.

```powershell
"Назови столицу Франции одним словом." | .\gemma.exe --ask .\models\gemma-3-1b-it --stats
```

В Windows PowerShell 5.1 перед передачей русского текста через конвейер задайте `$OutputEncoding = [Text.UTF8Encoding]::new($false)` для текущего сеанса.

## Контекст и история

Программа хранит историю и KV-кэш в оперативной памяти. По умолчанию окно содержит 32 768 токенов вместе с резервом на ответ. При нехватке места Gemma составляет сводку старых реплик и пересчитывает контекст. Ключ `--context 4096` позволяет задать меньшее окно. Во время сжатия Ctrl+C отменяет операцию и сохраняет прежнюю историю.

| Команда | Действие |
| --- | --- |
| `/help` | Показать доступные команды |
| `/history` | Прочитать исходные реплики, включая уже сжатые |
| `/compact` | Составить сводку сейчас |
| `/summary` | Посмотреть последнюю принятую сводку |
| `/clear` | Начать новый диалог без перезагрузки весов |
| `/exit` | Завершить сеанс |

Модель может ошибаться и терять детали при сжатии. Сверяйте важные факты с первоисточником и исходными репликами.

## Как устроена программа

| Компонент | Где смотреть |
| --- | --- |
| Загрузка | [SafeTensors](src/safetensors.asm), [проверка схемы](src/schema.asm) и [отображение файла в память](src/model.asm) |
| Текст | [BPE](src/bpe.asm), [шаблон диалога](src/chat_template.asm) и [потоковый вывод](src/stream.asm) |
| Вычисления | [Проход по слоям](src/forward.asm), [линейные операции](src/linear.asm), [RoPE](src/rope.asm) и [attention](src/attention.asm) |
| CPU | [Топология процессора](src/topology.asm), [наборы инструкций](src/platform.asm) и [пул потоков](src/projection_pool.asm) |
| Генерация | [Проекция](src/projection.asm), [жадный выбор токена](src/argmax.asm) и [KV-кэш](src/kv.asm) |
| Диалог | [Консоль](src/chat_cli.asm), [история](src/chat_log.asm) и [сводка](src/summary.asm) |

Матрицы весов хранятся в BF16, вычисления и KV-кэш используют FP32. Оптимизированные ядра используют AVX2 и FMA. Команда `.\gemma.exe --cpu` показывает доступные ядра и кэш L3. Поддерживается указанная текстовая версия Gemma 3 1B IT. Другие архитектуры, GGUF и произвольные токенизаторы несовместимы.

## Сборка и тесты

Установите Visual Studio Build Tools с MSVC x64 и Windows SDK. Из корня проекта в 64-разрядном PowerShell выполните

```powershell
.\build.ps1 -Test
.\build\gemma.exe --cpu
.\tools\release.ps1 -NoModel
```

Первая команда собирает `build\gemma.exe` и запускает автономные тесты. Последняя проверяет оба ZIP и сравнивает исполняемый файл с повторной сборкой из исходного архива. Для полной проверки с моделью запустите `.\tools\release.ps1` без параметров. [Подробности выпуска](docs/release.md) и [сверка численных ядер с PyTorch](CONTRIBUTING.md) доступны отдельно.

## Распространение

Проект независимый. Веса и файлы токенизатора Google в репозиторий и архивы не входят. Для модели действуют [условия Gemma](https://ai.google.dev/gemma/terms). Лицензия на исходный код проекта пока не выбрана.

[Как предложить изменение](CONTRIBUTING.md) · [Сообщить об уязвимости](SECURITY.md)
