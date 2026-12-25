[CmdletBinding()]
param(
    [Parameter(Mandatory)][string] $BuildDir,
    [Parameter(Mandatory)][string] $Dumpbin
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$exe = Join-Path $BuildDir 'gemma.exe'
$utf8 = [Text.UTF8Encoding]::new($false, $true)

function Assert-Test([bool]$Condition, [string]$Case) {
    if (-not $Condition) { throw "Failed: $Case" }
}

# Read stdout concurrently so echo tests larger than a pipe buffer cannot deadlock.
function Invoke-Diagnostic([string]$Arguments, [string]$Text = '', [int]$ExpectedExit = 0) {
    $proc = [Diagnostics.Process]::new()
    $info = $proc.StartInfo
    $info.FileName = $exe
    $info.Arguments = $Arguments
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardInput = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.StandardOutputEncoding = $utf8
    $info.StandardErrorEncoding = $utf8
    try {
        [void]$proc.Start()
        $outputTask = $proc.StandardOutput.ReadToEndAsync()
        $errorTask = $proc.StandardError.ReadToEndAsync()
        $bytes = $utf8.GetBytes($Text)
        $stdin = $proc.StandardInput.BaseStream
        if (-not $stdin.WriteAsync($bytes, 0, $bytes.Length).Wait(10000)) {
            $proc.Kill()
            throw "stdin timeout: $Arguments"
        }
        $stdin.Close()
        if (-not $proc.WaitForExit(10000)) {
            $proc.Kill()
            throw "Timeout: $Arguments"
        }
        $out = $outputTask.GetAwaiter().GetResult()
        $err = $errorTask.GetAwaiter().GetResult()
        Assert-Test ($proc.ExitCode -eq $ExpectedExit) "$Arguments exit $($proc.ExitCode). $err"
        if ($ExpectedExit -eq 0) {
            Assert-Test ($err.Length -eq 0) "$Arguments unexpected stderr: $err"
            return $out
        }
        Assert-Test ($out.Length -eq 0 -and $err.Length -gt 0) "$Arguments error stream"
        return $err
    }
    finally {
        $proc.Dispose()
    }
}

& (Join-Path $BuildDir 'runtime_tests.exe')
Assert-Test ($LASTEXITCODE -eq 0) "ASM test group $LASTEXITCODE (see tests/runtime_tests.asm)"
Write-Host 'OK  Win64 timer, memory, mapping, release and 128 handle checks'
& (Join-Path $BuildDir 'generation_tests.exe')
Assert-Test ($LASTEXITCODE -eq 0) "Generation test $LASTEXITCODE (see tests/generation_tests.asm)"
Write-Host 'OK  14 scripted tests for EOS, turn, context, length, errors and prefix handling'
& (Join-Path $BuildDir 'cached_generation_tests.exe')
Assert-Test ($LASTEXITCODE -eq 0) "Cached generation test $LASTEXITCODE (see tests/cached_generation_tests.asm)"
Write-Host 'OK  16 cached generation tests for stop priority, final token, callbacks and errors'
& (Join-Path $BuildDir 'summary_tests.exe')
Assert-Test ($LASTEXITCODE -eq 0) "Summary test $LASTEXITCODE (see tests/summary_tests.asm)"
Write-Host 'OK  summary transaction, token budgets, cancellation and rollback'

foreach ($image in $exe, (Join-Path $BuildDir 'projection_test.dll')) {
    $imports = & $Dumpbin /NOLOGO /IMPORTS $image
    Assert-Test ($LASTEXITCODE -eq 0) 'dumpbin /IMPORTS'
    $dlls = @($imports | ForEach-Object { if ($_ -match '^\s*(\S+\.dll)\s*$') { $Matches[1] } })
    Assert-Test ($dlls.Count -eq 1 -and $dlls[0] -ieq 'kernel32.dll') "$image imports: $dlls"
}
Write-Host 'OK  only KERNEL32.dll imported by gemma.exe and projection_test.dll'

$help = Invoke-Diagnostic ''
Assert-Test ($help.Contains('Диагностика') -and $help.Contains('--probe') -and $help.Contains('--model')) 'UTF-8 help'
Assert-Test ($help.Contains('--ask') -and $help.Contains('--max-tokens') -and $help.Contains('--stats')) 'generation help'
Assert-Test ($help.Contains('--chat') -and $help.Contains('/clear') -and $help.Contains('/exit')) 'chat help'
Assert-Test ($help.Contains('--context') -and $help.Contains('/compact') -and $help.Contains('/summary') -and $help.Contains('/history')) 'summary help'
Assert-Test ((Invoke-Diagnostic '--help') -ceq $help) 'default command'
foreach ($bad in '--other', '--echo unexpected', '--probe', '--probe ""', '--probe a b', '--probe "open',
                  '--model', '--model ""', '--model a b', '--model "open',
                  '--encode', '--prompt ""', '--decode a b', '--encode "open',
                  '--layers', '--layers ""', '--layers a b', '--ask', '--ask ""', '--ask --stats',
                  '--chat', '--chat ""', '--chat --stats', '--chat a --max-tokens 0', '--chat a --max-tokens 32769',
                  '--chat a --max-tokens 1 --max-tokens 2', '--chat a --stats --stats', '--chat a --other',
                  '--chat a --context 255', '--chat a --context 32769', '--chat a --context',
                  '--chat a --context 256 --context 256', '--ask a --context 512',
                  '--chat a --max-tokens 256 --context 256', '--chat a --context 256 --max-tokens 512',
                  '--ask a --max-tokens', '--ask a --max-tokens ""', '--ask a --max-tokens +2',
                  '--ask a --max-tokens -1', '--ask a --max-tokens 0', '--ask a --max-tokens 32769',
                  '--ask a --max-tokens 4294967297', '--ask a --max-tokens 3.5', '--ask a --other',
                  '--ask a --stats --stats', '--ask a --max-tokens 1 --max-tokens 2') {
    Assert-Test ((Invoke-Diagnostic $bad -ExpectedExit 2) -ceq $help) "usage: $bad"
}
$absent = '--model "' + (Join-Path $BuildDir ([guid]::NewGuid().ToString('N'))) + '"'
Assert-Test ((Invoke-Diagnostic $absent -ExpectedExit 1).Trim() -eq 'model: Win32 error 3') 'absent model folder'
Assert-Test ((Invoke-Diagnostic ($absent.Replace('--model','--chat')) -ExpectedExit 1).Trim() -eq 'chat: Win32 error 3') 'absent chat folder'
Write-Host 'OK  command-line arguments, exit codes and stderr'

$diag = Invoke-Diagnostic '--self-test'
$values = ConvertFrom-StringData -StringData $diag
Assert-Test ($values['self_test'] -ceq 'ok' -and $values['memory_bytes'] -eq '1048576') 'self-test'
Assert-Test ([long]$values['timer_hz'] -gt 0 -and [long]$values['elapsed_ticks'] -gt 0) 'clock'
foreach ($feature in 'Avx','Avx2','Fma') {
    Assert-Test ($values[$feature] -match '^[01]$') "$feature bit"
    $intrinsic = "System.Runtime.Intrinsics.X86.$feature" -as [type]
    if ($intrinsic) {
        Assert-Test ([int]$values[$feature] -eq [int]$intrinsic::IsSupported) "$feature OS support"
    }
}
Write-Host 'OK  CPU flags and page self-test'

foreach ($sample in @('', "Русский текст Ёё é 😀`r`n`r`nПривет`n", "до`0после", ('a' * 2559 + '🚀' + "ЯЁ`r`n🦔" * 30000))) {
    $result = Invoke-Diagnostic '--echo' -Text $sample
    Assert-Test ([string]::Equals($result, $sample, [StringComparison]::Ordinal)) "echo of $($sample.Length) chars"
}
Write-Host 'OK  redirected UTF-8, CRLF, NUL, empty input and split Unicode'

$fixture = Join-Path $BuildDir ("Тест чтения " + [guid]::NewGuid().ToString('N') + '.bin')
$probe = '--probe "' + $fixture + '"'
$missing = Invoke-Diagnostic $probe -ExpectedExit 1
Assert-Test ($missing.Trim() -eq 'probe: Win32 error 2') 'missing file'
$file = [IO.File]::Open($fixture, [IO.FileMode]::CreateNew)
$file.Dispose()
try {
    Assert-Test ((Invoke-Diagnostic $probe) -ceq "size_bytes=0`r`n") 'empty file'
    [IO.File]::WriteAllBytes($fixture, [byte[]](23,0,9,201))
    Assert-Test ((Invoke-Diagnostic $probe) -ceq "size_bytes=4`r`nfirst_byte=23`r`nlast_byte=201`r`n") 'file contents'
    $locked = [IO.File]::Open($fixture, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::None)
    try {
        $failure = Invoke-Diagnostic $probe -ExpectedExit 1
        Assert-Test ($failure.Trim() -eq 'probe: Win32 error 32') 'sharing violation'
    }
    finally { $locked.Dispose() }
    Write-Host 'OK  Unicode path, missing, empty, nonempty and locked files'

    # Never extend a real allocation by 4 GiB. The optional test needs a sparse file.
    & "$env:SystemRoot\System32\fsutil.exe" sparse setflag $fixture | Out-Null
    if ([IO.File]::GetAttributes($fixture) -band [IO.FileAttributes]::SparseFile) {
        $file = [IO.File]::OpenWrite($fixture)
        try {
            $file.Position = 4GB
            $file.WriteByte(211)
        }
        finally { $file.Dispose() }
        $result = Invoke-Diagnostic $probe
        Assert-Test ($result -ceq "size_bytes=4294967297`r`nfirst_byte=23`r`nlast_byte=211`r`n") '64-bit file mapping'
        Write-Host 'OK  sparse file of 4 GiB + 1 byte'
    }
    else { Write-Warning 'Sparse files unavailable. Skipped 64-bit probe.' }
}
finally { Remove-Item -LiteralPath $fixture -Force }
