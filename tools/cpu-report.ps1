#Requires -Version 5.1
# Read-only benchmark context. No admin privileges, driver changes or power tweaks.
[CmdletBinding()]
param([ValidateNotNullOrEmpty()][string] $OutFile)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-ActivePowerScheme {
    # Win32_PowerPlan can require elevated access. Parse only the invariant GUID.
    $line = & "$env:SystemRoot\System32\powercfg.exe" /getactivescheme
    if ($LASTEXITCODE -ne 0 -or $line -notmatch '[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}') {
        throw 'Could not read the active power scheme.'
    }
    $id = $Matches[0].ToLowerInvariant()
    $name = switch ($id) {
        '381b4222-f694-41f0-9685-ff5bb260df2e' { 'Balanced' }
        '8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c' { 'High performance' }
        'a1841308-3541-4fab-bc81-f71556f20b4a' { 'Power saver' }
        'e9a42b02-d5df-448d-aa00-03f14749eb61' { 'Ultimate performance' }
        default { 'Custom' } # Avoid printing a user-defined plan name.
    }
    [ordered]@{ Name = $name; Guid = $id }
}

function Get-PlatformDrivers {
    # Match installed INF metadata to present PnP devices and active services.
    # Device IDs are used only for the join and must not appear in the report.
    $devices = @{}
    Get-CimInstance Win32_PnPEntity -Property DeviceID,Service,ConfigManagerErrorCode,Present |
        Where-Object { $_.Present -and $_.DeviceID } |
        ForEach-Object { $devices[$_.DeviceID] = $_ }
    $states = @{}
    Get-CimInstance Win32_SystemDriver -Property Name,State |
        ForEach-Object { $states[$_.Name] = $_.State }

    $classes = 'SYSTEM','SECURITYDEVICES','HDC','SCSIADAPTER','USB'
    $fields = 'DeviceID','DeviceClass','DeviceName','DriverProviderName','DriverVersion','InfName'
    $rows = foreach ($driver in Get-CimInstance Win32_PnPSignedDriver -Property $fields) {
        if (-not $driver.DeviceID) { continue }
        $device = $devices[$driver.DeviceID]
        if (-not $device) { continue }
        $amd = $driver.DeviceID -match '^(PCI\\VEN_1022|ACPI\\AMD)' -or
               $driver.DriverProviderName -match '^(AMD\b|Advanced Micro Devices)'
        if ($driver.DeviceClass -ne 'PROCESSOR' -and
            -not ($amd -and $driver.DeviceClass -in $classes)) { continue }

        [pscustomobject]@{
            Class       = $driver.DeviceClass
            Device      = $driver.DeviceName
            Provider    = $driver.DriverProviderName
            Version     = $driver.DriverVersion
            Inf         = $driver.InfName
            Service     = $device.Service
            State       = $states[[string]$device.Service]
            ProblemCode = $device.ConfigManagerErrorCode
        }
    }
    # For example, 24 logical CPUs can all use the same processor driver.
    $rows | Group-Object Class,Device,Provider,Version,Inf,Service,State,ProblemCode |
        Sort-Object Name | ForEach-Object {
            $row = $_.Group[0]
            $row | Add-Member -NotePropertyName Count -NotePropertyValue $_.Count -PassThru
        }
}

$os = Get-CimInstance Win32_OperatingSystem -Property Caption,Version,TotalVisibleMemorySize,FreePhysicalMemory
$win = Get-ItemProperty -LiteralPath 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
$memory = @(Get-CimInstance Win32_PhysicalMemory -Property Capacity,SMBIOSMemoryType,ConfiguredClockSpeed)
$report = [ordered]@{
    CapturedUtc = [DateTime]::UtcNow.ToString('o')
    Windows = [ordered]@{
        Edition        = $os.Caption
        DisplayVersion = $win.DisplayVersion
        Version        = "$($os.Version).$($win.UBR)"
    }
    Board = @(Get-CimInstance Win32_BaseBoard -Property Manufacturer,Product |
        Select-Object Manufacturer,Product)
    Processors = @(Get-CimInstance Win32_Processor | ForEach-Object {
        [ordered]@{
            Model = $_.Name.Trim()
            Cores = $_.NumberOfCores
            Threads = $_.NumberOfLogicalProcessors
            L2KiB = $_.L2CacheSize
            L3KiB = $_.L3CacheSize
        }
    })
    Memory = [ordered]@{
        InstalledGiB = ($memory | Measure-Object Capacity -Sum).Sum / 1GB
        VisibleGiB = [Math]::Round($os.TotalVisibleMemorySize / 1MB, 2) # CIM returns KiB.
        AvailableGiB = [Math]::Round($os.FreePhysicalMemory / 1MB, 2)
        Modules = @($memory | Select-Object Capacity,SMBIOSMemoryType,ConfiguredClockSpeed)
    }
    PowerScheme = Get-ActivePowerScheme
    Drivers = @(Get-PlatformDrivers)
}

$json = $report | ConvertTo-Json -Depth 6
if ($PSBoundParameters.ContainsKey('OutFile')) {
    $target = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutFile)
    [IO.File]::WriteAllText($target, $json + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
}
$json
