# Безопасность

Исправления предназначены для последней версии ветки 1.x. Укажите точную версию или хеш коммита, если нашли проблему в более ранней сборке.

Сообщайте об уязвимостях через [закрытую форму GitHub](https://github.com/omazda/AssemblerLLM/security/advisories/new). Опишите версию Windows, команду, наблюдаемое поведение и минимальные шаги воспроизведения. Не прикладывайте ключи доступа, пользовательские диалоги, полные дампы памяти и файлы модели.

Получайте модель из [официального источника](https://huggingface.co/google/gemma-3-1b-it) и [сверяйте хеши](docs/release.md) перед загрузкой. Чат хранит содержимое сеанса в памяти. Команды `/history` и `/summary` могут вывести чувствительные данные в терминал или перенаправленный поток.

## Проверка выпуска 1.0.0

Выпуск v1.0.0 собран локально на Windows x64. Для этой версии доступны SHA-256 и проверка повторной сборки. Подтверждения GitHub Actions для неё нет. Скачайте `SHA256SUMS.txt` и оба архива со [страницы выпуска](https://github.com/omazda/AssemblerLLM/releases/tag/v1.0.0). В каталоге загрузки выполните

```powershell
$expected = Get-Content -LiteralPath .\SHA256SUMS.txt -ErrorAction Stop
foreach ($name in 'GemmaASM-1.0.0-win-x64.zip','GemmaASM-1.0.0-source.zip') {
    $sha = (Get-FileHash -LiteralPath $name -Algorithm SHA256 -ErrorAction Stop).Hash
    if ("$sha  $name" -notin $expected) { throw "SHA-256 mismatch for $name" }
    Write-Host "OK  $name"
}
```

Хеши помогают обнаружить повреждение файлов. Для независимой проверки распакуйте исходный архив и [повторите сборку](docs/release.md#повторная-упаковка-из-исходников) с теми же версиями инструментов. Сравните хеши полученного файла `build\gemma.exe` и программы из бинарного архива.
