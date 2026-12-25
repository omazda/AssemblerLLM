[CmdletBinding()]
param([Parameter(Mandatory)][string] $BuildDir)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath (Join-Path $BuildDir 'gemma.exe')).Path
$shell = if ($PSVersionTable.PSEdition -eq 'Core') { 'pwsh.exe' } else { 'powershell.exe' }
$shellPath = Join-Path $PSHOME $shell

function Get-TestProcessMask {
    $process = [Diagnostics.Process]::GetCurrentProcess()
    try {
        # Preserve bit 63 when converting a signed IntPtr to the CLI's QWORD.
        return [BitConverter]::ToUInt64([BitConverter]::GetBytes($process.ProcessorAffinity.ToInt64()), 0)
    }
    finally { $process.Dispose() }
}

function Get-BitCount([uint64]$Mask) {
    $count = 0
    while ($Mask -ne 0) {
        $count += [int]($Mask -band [uint64]1)
        $Mask = $Mask -shr 1
    }
    return $count
}

function Read-TestTopology([string[]]$Lines, [uint64]$ExpectedMask) {
    $fields = 'logical_cpus', 'physical_cores', 'l3_count', 'l3_bytes', 'process_mask', 'core_mask'
    $values = @{}
    foreach ($line in $Lines) {
        if ($line -cnotmatch '^([a-z0-9_]+)=([0-9]+)$') { throw "Malformed --cpu output: $line" }
        $name = $Matches[1]
        if ($values.ContainsKey($name)) { throw "Duplicate --cpu field: $name" }
        $values[$name] = [uint64]::Parse($Matches[2])
    }
    foreach ($field in $fields) {
        if (-not $values.ContainsKey($field)) { throw "Missing --cpu field: $field" }
    }
    if ($values.process_mask -ne $ExpectedMask -or $ExpectedMask -eq 0) {
        throw "Process mask mismatch: expected $ExpectedMask, got $($values.process_mask)"
    }
    if ($values.logical_cpus -ne (Get-BitCount $ExpectedMask)) { throw 'Logical CPU count mismatch' }
    if ($values.core_mask -eq 0 -or ($values.core_mask -band $ExpectedMask) -ne $values.core_mask) {
        throw 'Core mask must be a nonempty subset of the process mask'
    }
    if ($values.physical_cores -ne (Get-BitCount $values.core_mask)) { throw 'Core count mismatch' }
    if (($values.l3_count -eq 0) -ne ($values.l3_bytes -eq 0)) { throw 'Inconsistent L3 count and size' }
    return $values
}

function Invoke-RestrictedTopology([uint64]$Mask) {
    # Only this child shell changes its own affinity. The diagnostic inherits it.
    $worker = {
        param($Program, $SignedMask)
        $ErrorActionPreference = 'Stop'
        $self = [Diagnostics.Process]::GetCurrentProcess()
        $self.ProcessorAffinity = [IntPtr]([int64]$SignedMask)
        & $Program --cpu
        exit $LASTEXITCODE
    }
    $signed = [BitConverter]::ToInt64([BitConverter]::GetBytes($Mask), 0)
    $lines = & $shellPath -NoLogo -NoProfile -NonInteractive -Command $worker -Args $exe,$signed
    if ($LASTEXITCODE -ne 0) { throw "Restricted --cpu failed for mask $Mask" }
    return Read-TestTopology $lines $Mask
}

$original = Get-TestProcessMask
$outputLines = & $exe --cpu
if ($LASTEXITCODE -ne 0) { throw "Initial --cpu failed with exit code $LASTEXITCODE" }
$all = Read-TestTopology $outputLines $original

# Keeping one sibling per core must preserve access to every visible L3.
$cores = Invoke-RestrictedTopology $all.core_mask
if ($cores.physical_cores -ne $all.physical_cores -or $cores.logical_cpus -ne $cores.physical_cores) {
    throw 'One CPU per core changed the number of visible cores'
}
if ($cores.l3_count -ne $all.l3_count -or $cores.l3_bytes -ne $all.l3_bytes) {
    throw 'One CPU per core changed the visible L3 caches'
}

# Prefer a sibling that was not selected for the original core mask.
$candidates = $original -bxor $all.core_mask
if ($candidates -eq 0) { $candidates = $original }
$bit = [uint64]1
while (($bit -band $candidates) -eq 0) { $bit = $bit -shl 1 }
$single = Invoke-RestrictedTopology $bit
if ($single.logical_cpus -ne 1 -or $single.physical_cores -ne 1 -or $single.core_mask -ne $bit) {
    throw 'Single-CPU affinity must expose exactly one core and one logical CPU'
}
if ($single.l3_count -gt $all.l3_count -or $single.l3_bytes -gt $all.l3_bytes) {
    throw 'Restricting affinity increased the visible L3 cache'
}
if ((Get-TestProcessMask) -ne $original) { throw 'The parent affinity mask changed' }
Write-Host "OK  CPU topology: $($all.logical_cpus) logical, $($all.physical_cores) cores, $($all.l3_count) L3 caches. Child masks $($all.core_mask) and $bit."
