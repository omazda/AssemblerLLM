# Windows PowerShell 5.1 or PowerShell 7. The program itself needs no PowerShell.
[CmdletBinding()]
param([switch] $Test,
      [ValidateSet('release','stage7','profile7','profile8','tune','baseline-attention','baseline-linear')]
      [string] $Bench = 'release')

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) {
    throw 'Install Visual Studio Build Tools with MSVC x64 and the Windows SDK.'
}
$installation = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $installation) { throw 'MSVC x64 tools were not found.' }
$version = (Get-Content -Raw -LiteralPath (Join-Path $installation 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt')).Trim()
$toolsDir = Join-Path $installation "VC\Tools\MSVC\$version\bin\Hostx64\x64"
$sdk = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots').KitsRoot10
$lib = Get-ChildItem -Directory -LiteralPath (Join-Path $sdk 'Lib') |
    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'um\x64\kernel32.lib') } |
    Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
if (-not $lib) { throw 'Install the x64 Windows SDK libraries.' }
$kernel32 = Join-Path $lib.FullName 'um\x64\kernel32.lib'
$outDir = Join-Path $PSScriptRoot 'build'
$defines = @()
if ($Bench -ne 'release') {
    $outDir = Join-Path $outDir $Bench
    $defines += '/DBENCHMARK'
    if ($Bench -in 'stage7','profile7') { $defines += '/DSTAGE7_BASELINE' }
    if ($Bench -like 'profile*') { $defines += '/DPERF_PROFILE' }
    if ($Bench -eq 'baseline-attention') { $defines += '/DSERIAL_ATTN' }
    if ($Bench -in 'stage7','profile7','baseline-linear','baseline-attention') { $defines += '/DOLD_LINEAR' }
    if ($Bench -eq 'tune') { $defines += '/DTUNE_LINEAR' }
}
[void](New-Item -ItemType Directory -Path $outDir -Force)

function Build-AsmObject([string]$Source) {
    $obj = Join-Path $outDir ([IO.Path]::GetFileNameWithoutExtension($Source) + '.obj')
    & "$toolsDir\ml64.exe" /nologo /c /W3 /WX @defines "/I$PSScriptRoot\src" "/Fo$obj" (Join-Path $PSScriptRoot $Source) | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Assembly failed for $Source" }
    return $obj
}

function Build-AsmProgram([string]$Name, [string[]]$Objects) {
    $exe = Join-Path $outDir "$Name.exe"
    & "$toolsDir\link.exe" /NOLOGO /WX /Brepro /MACHINE:X64 /SUBSYSTEM:CONSOLE /ENTRY:entry_point /NODEFAULTLIB /INCREMENTAL:NO /DYNAMICBASE /HIGHENTROPYVA /NXCOMPAT /LARGEADDRESSAWARE /OPT:REF "/OUT:$exe" $Objects $kernel32
    if ($LASTEXITCODE -ne 0) { throw "Link failed for $Name" }
    Write-Host "Built $exe"
}

$core = @(
    Build-AsmObject 'src\storage.asm'
    Build-AsmObject 'src\platform.asm'
    Build-AsmObject 'src\topology.asm'
    Build-AsmObject 'src\console.asm'
)
$loader = @(
    Build-AsmObject 'src\json.asm'
    Build-AsmObject 'src\config.asm'
    Build-AsmObject 'src\schema.asm'
    Build-AsmObject 'src\safetensors.asm'
    Build-AsmObject 'src\model.asm'
)
$tokenizer = @(
    Build-AsmObject 'src\token_index.asm'
    Build-AsmObject 'src\token_loader.asm'
    Build-AsmObject 'src\bpe.asm'
    Build-AsmObject 'src\detokenize.asm'
    Build-AsmObject 'src\chat_template.asm'
    Build-AsmObject 'src\stream.asm'
)
$blocks = @(
    Build-AsmObject 'src\linear.asm'
    Build-AsmObject 'src\activations.asm'
    Build-AsmObject 'src\rope.asm'
    Build-AsmObject 'src\attention.asm'
    Build-AsmObject 'src\block.asm'
    Build-AsmObject 'src\forward.asm'
    Build-AsmObject 'src\kv.asm'
    Build-AsmObject 'src\cached_generation.asm'
)
$selection = @(
    Build-AsmObject 'src\argmax.asm'
    Build-AsmObject 'src\generation.asm'
)
$head = @(
    Build-AsmObject 'src\projection.asm'
    Build-AsmObject 'src\projection_pool.asm'
)
$cli = @(
    Build-AsmObject 'src\token_cli.asm'
    Build-AsmObject 'src\layer_cli.asm'
    Build-AsmObject 'src\ask.asm'
    Build-AsmObject 'src\chat.asm'
    Build-AsmObject 'src\chat_log.asm'
    Build-AsmObject 'src\summary.asm'
    Build-AsmObject 'src\chat_cancel.asm'
    Build-AsmObject 'src\chat_cli.asm'
)
$main = Build-AsmObject 'src\main.asm'
$inference = $loader + $tokenizer + $blocks + $head + $selection
if ($Bench -eq 'release') { Build-AsmProgram 'gemma' ($core + $inference + $cli + $main) }
if ($Test -or $Bench -ne 'release') {
    # Expose exactly the same native inference objects to the test bridge.
    $dll = Join-Path $outDir 'projection_test.dll'
    $exports = '/EXPORT:project_logits', '/EXPORT:gemma_project_scalar', '/EXPORT:gemma_project_rows', '/EXPORT:cpu_features'
    $exports += '/EXPORT:model_open', '/EXPORT:model_close', '/EXPORT:model_read_f32'
    $exports += '/EXPORT:tok_open', '/EXPORT:tok_close', '/EXPORT:tok_encode', '/EXPORT:tok_decode', '/EXPORT:tok_decode_clean', '/EXPORT:tok_chat'
    $exports += '/EXPORT:linear_f32', '/EXPORT:rms_norm', '/EXPORT:gelu_tanh', '/EXPORT:softmax_f32', '/EXPORT:rope_prepare', '/EXPORT:rope_apply'
    $exports += '/EXPORT:attention_f32', '/EXPORT:gemma_block', '/EXPORT:gemma_forward'
    $exports += '/EXPORT:attention_suffix', '/EXPORT:gate_avx2'
    $exports += '/EXPORT:greedy_pick', '/EXPORT:gemma_generate'
    $exports += '/EXPORT:kv_open', '/EXPORT:kv_sync', '/EXPORT:kv_append', '/EXPORT:kv_clear', '/EXPORT:kv_close'
    $exports += '/EXPORT:gemma_generate_cached', '/EXPORT:stream_decode'
    if ($Bench -like 'profile*') { $exports += '/EXPORT:bench_ticks,DATA' }
    if ($Bench -eq 'tune') { $exports += '/EXPORT:linear_schedule,DATA' }
    if ($Bench -ne 'release') { $exports += '/EXPORT:kv_tune', '/EXPORT:query_topology' }
    $runtime = 'platform.obj','topology.obj','storage.obj' | ForEach-Object { Join-Path $outDir $_ }
    & "$toolsDir\link.exe" /NOLOGO /WX /MACHINE:X64 /DLL /NOENTRY /NODEFAULTLIB /INCREMENTAL:NO /DYNAMICBASE /NXCOMPAT /HIGHENTROPYVA "/OUT:$dll" $exports $inference $runtime $kernel32
    if ($LASTEXITCODE -ne 0) { throw 'Test DLL link failed.' }
    if ($Bench -ne 'release') { return }
    $checks = Build-AsmObject 'tests\runtime_tests.asm'
    Build-AsmProgram 'runtime_tests' ($core + $checks)
    # Only the isolated test programs substitute scripted scores.
    $stops = Build-AsmObject 'tests\generation_tests.asm'
    Build-AsmProgram 'generation_tests' ($selection + $runtime + $stops)
    $cachedStops = Build-AsmObject 'tests\cached_generation_tests.asm'
    $cachedRuntime = 'cached_generation.obj','argmax.obj','storage.obj' | ForEach-Object { Join-Path $outDir $_ }
    Build-AsmProgram 'cached_generation_tests' ($cachedRuntime + $cachedStops)
    $summaryTests = Build-AsmObject 'tests\summary_tests.asm'
    $summaryRuntime = 'summary.obj','chat_log.obj','storage.obj' | ForEach-Object { Join-Path $outDir $_ }
    Build-AsmProgram 'summary_tests' ($summaryRuntime + $summaryTests)
    & (Join-Path $PSScriptRoot 'tests\smoke.ps1') -BuildDir $outDir -Dumpbin "$toolsDir\dumpbin.exe"
    & (Join-Path $PSScriptRoot 'tests\topology.ps1') -BuildDir $outDir
}
