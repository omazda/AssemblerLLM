#Requires -Version 5.1
# Verify a clean rebuild in both modes. Only the local mode runs the chat.
[CmdletBinding()]
param([switch] $Probe, [switch] $NoModel)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not [Environment]::Is64BitProcess -or $env:OS -ne 'Windows_NT') {
    throw 'Run in 64-bit Windows PowerShell 5.1 or PowerShell 7.'
}
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root 'build'
$outputDir = if ($Probe) { Join-Path $build 'release-probe' } else { Join-Path $root 'dist' }
$version = '1.0.0'
$binaryZip = "GemmaASM-$version-win-x64.zip"
$sourceZip = "GemmaASM-$version-source.zip"
$modelDir = 'models\gemma-3-1b-it'
$required = 'config.json','model.safetensors','tokenizer.json'
$utf8 = [Text.UTF8Encoding]::new($false, $true)

function Get-ReleaseHash([string] $Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Read-ModelHashes([string] $Path) {
    # Never interpret the contents of the checksum file as arbitrary paths.
    $hashes = @{}
    foreach ($line in [IO.File]::ReadAllLines($Path, $utf8)) {
        if ($line -cnotmatch '\A([0-9a-f]{64})  (config\.json|model\.safetensors|tokenizer\.json)\z') {
            throw 'Malformed model.sha256 entry.'
        }
        if ($hashes.ContainsKey($Matches[2])) { throw 'Duplicate model.sha256 entry.' }
        $hashes.Add($Matches[2], $Matches[1])
    }
    if ($hashes.Count -ne $required.Count) { throw 'Incomplete model.sha256.' }
    return $hashes
}

function Get-PublicSources {
    # Exact names only. No recursion, wildcard expansion or local test artifacts.
    $requiredFiles = 'README.md','build.ps1','.gitignore','docs/release.md','docs/model.sha256',
                     'tools/release.ps1','tools/cpu-report.ps1','reference/check_kernels.py'
    $optional = 'CONTRIBUTING.md','SECURITY.md','.gitattributes','LICENSE','CHANGELOG.md'
    $modules = @(
        'activations.asm','argmax.asm','ask.asm','attention.asm','block.asm','blocks.inc','bpe.asm',
        'cached_generation.asm','cached_generation.inc','chat.asm','chat.inc','chat_cancel.asm',
        'chat_cli.asm','chat_log.asm','chat_template.asm','config.asm','console.asm','detokenize.asm',
        'forward.asm','generation.asm','generation.inc','json.asm','kv.asm','kv.inc','layer_cli.asm',
        'linear.asm','main.asm','model.asm','model.inc','platform.asm','profile.inc','projection.asm',
        'projection_pool.asm','rope.asm','safetensors.asm','schema.asm','storage.asm','stream.asm',
        'summary.asm','token_cli.asm','token_index.asm','token_loader.asm','tokenizer.inc','topology.asm'
    )
    $tests = @(
        'cached_generation_tests.asm','generation_tests.asm','runtime_tests.asm','summary_tests.asm',
        'smoke.ps1','topology.ps1'
    )
    foreach ($name in $modules) { $requiredFiles += "src/$name" }
    foreach ($name in $tests) { $requiredFiles += "tests/$name" }
    foreach ($dir in 'docs','src','tests','tools','reference') {
        $item = Get-Item -LiteralPath (Join-Path $root $dir) -Force
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked folder: $dir" }
    }
    $files = @{}
    foreach ($name in $requiredFiles + $optional) {
        $path = Join-Path $root $name
        if ($name -in $optional -and -not (Test-Path -LiteralPath $path)) { continue }
        $item = Get-Item -LiteralPath $path -Force
        if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Expected a regular source file: $name"
        }
        if ($item.Length -gt 4MB) { throw "Oversize source file: $name" }
        $text = [IO.File]::ReadAllText($path, $utf8)
        # Fail closed on local paths, private planning links and embedded secrets.
        if ($text.Contains([char]0) -or $text -match '(?i)[a-z]:[\\/]+Users[\\/]|https?://[^/ ]+/(?:space/page_|c/[0-9a-f]{8}-)' -or
            $text -match '-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|(?:github_pat_|gh[pousr]_)[a-zA-Z0-9_]{30,}') {
            throw "Review potentially private content before packaging: $name"
        }
        $files.Add($name, $path)
    }
    return $files
}

function New-CheckedZip([string] $Name, [hashtable] $Files, [string] $Unpack) {
    # Use stable entry order, slash separators and a fixed DOS timestamp.
    $file = Join-Path $stage $Name
    [string[]]$names = @($Files.Keys)
    [Array]::Sort($names, [StringComparer]::Ordinal)
    $zip = [IO.Compression.ZipFile]::Open($file, 'Create')
    try {
        foreach ($key in $names) {
            $entry = $zip.CreateEntry($key)
            $entry.LastWriteTime = [DateTimeOffset]::new(2000, 1, 1, 0, 0, 0, [TimeSpan]::Zero)
            $src = [IO.File]::OpenRead($Files[$key])
            try {
                $dst = $entry.Open()
                try { $src.CopyTo($dst) } finally { $dst.Dispose() }
            } finally { $src.Dispose() }
        }
    } finally { $zip.Dispose() }
    $zip = [IO.Compression.ZipFile]::OpenRead($file)
    try {
        if ($zip.Entries.Count -ne $names.Length) { throw "Unexpected ZIP size: $Name" }
        for ($i = 0; $i -lt $names.Length; $i++) {
            if ($zip.Entries[$i].FullName -cne $names[$i]) { throw "Unexpected ZIP entry: $Name" }
        }
    } finally { $zip.Dispose() }
    [IO.Compression.ZipFile]::ExtractToDirectory($file, $Unpack)
    foreach ($key in $names) {
        if ((Get-ReleaseHash (Join-Path $Unpack $key)) -ne (Get-ReleaseHash $Files[$key])) {
            throw "Extracted file differs: $key"
        }
    }
    Write-Host "OK  $Name ($($names.Length) files, verified after extraction)"
}

# PowerShell test harness only. Create a unique temporary AppContainer profile.
# Grant it access to temporary copies only, never to the source model.
if (-not $NoModel -and -not ('GemmaPackageProbe' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Security.Principal;
using System.Text;

public static class GemmaPackageProbe {
    [StructLayout(LayoutKind.Explicit, Size=112)]
    struct Startup {
        [FieldOffset(0)] public int size;
        [FieldOffset(60)] public int flags;
        [FieldOffset(80)] public IntPtr stdin;
        [FieldOffset(88)] public IntPtr stdout;
        [FieldOffset(96)] public IntPtr stderr;
        [FieldOffset(104)] public IntPtr attributes;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct ProcessInfo { public IntPtr process, thread; public int pid, tid; }
    [DllImport("userenv.dll", CharSet=CharSet.Unicode, ExactSpelling=true)]
    static extern int CreateAppContainerProfile(string name, string displayName, string description,
                                                IntPtr capabilities, int count, out IntPtr sid);
    [DllImport("userenv.dll", CharSet=CharSet.Unicode, ExactSpelling=true)]
    static extern int DeleteAppContainerProfile(string name);
    [DllImport("advapi32.dll")] static extern IntPtr FreeSid(IntPtr sid);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool InitializeProcThreadAttributeList(IntPtr list, int count, int flags, ref IntPtr size);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool UpdateProcThreadAttribute(IntPtr list, int flags, IntPtr key, IntPtr value,
                                                 IntPtr bytes, IntPtr previous, IntPtr returned);
    [DllImport("kernel32.dll")] static extern void DeleteProcThreadAttributeList(IntPtr list);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern bool CreateProcess(string app, StringBuilder command, IntPtr process, IntPtr thread,
        bool inherit, int flags, IntPtr env, string cwd, ref Startup start, out ProcessInfo info);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
    [DllImport("advapi32.dll", SetLastError=true)]
    static extern bool OpenProcessToken(IntPtr process, int access, out IntPtr token);
    [DllImport("advapi32.dll", SetLastError=true)]
    static extern bool GetTokenInformation(IntPtr token, int kind, [Out] byte[] data, int size, out int needed);

    public static SecurityIdentifier Create(string name) {
        IntPtr sid;
        int hr = CreateAppContainerProfile(name, name, "Temporary GemmaASM release test", IntPtr.Zero, 0, out sid);
        Marshal.ThrowExceptionForHR(hr);
        try { return new SecurityIdentifier(sid); }
        catch { Delete(name); throw; }
        finally { FreeSid(sid); }
    }
    public static void Delete(string name) { Marshal.ThrowExceptionForHR(DeleteAppContainerProfile(name)); }
    static void Check(bool ok) {
        if (!ok) throw new Win32Exception(Marshal.GetLastWin32Error());
    }
    public static void VerifyToken(IntPtr process) {
        IntPtr token;
        Check(OpenProcessToken(process, 8, out token)); // TOKEN_QUERY
        try {
            int needed;
            byte[] data = new byte[32];
            Check(GetTokenInformation(token, 29, data, data.Length, out needed)); // TokenIsAppContainer
            if (BitConverter.ToInt32(data, 0) != 1) throw new InvalidOperationException("No AppContainer");
            Check(GetTokenInformation(token, 30, data, data.Length, out needed)); // TokenCapabilities
            if (BitConverter.ToInt32(data, 0) != 0) throw new InvalidOperationException("Unexpected capabilities");
        } finally { CloseHandle(token); }
    }
    public static int Launch(string cwd, string args, SecurityIdentifier sid, IntPtr input, IntPtr output) {
        // SECURITY_CAPABILITIES has a package SID and zero capabilities.
        // Inherit just the two anonymous pipes. The child has an empty PATH.
        byte[] bytes = new byte[sid.BinaryLength];
        sid.GetBinaryForm(bytes, 0);
        IntPtr size = IntPtr.Zero;
        InitializeProcThreadAttributeList(IntPtr.Zero, 2, 0, ref size);
        IntPtr list = Marshal.AllocHGlobal(size);
        IntPtr block = Marshal.AllocHGlobal(40 + bytes.Length);
        string win = Environment.GetFolderPath(Environment.SpecialFolder.Windows);
        string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string temp = local + @"\Temp";
        IntPtr env = Marshal.StringToHGlobalUni(
            "APPDATA=" + Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData) +
            "\0LOCALAPPDATA=" + local + "\0PATH=\0SystemRoot=" + win + "\0TEMP=" + temp + "\0TMP=" + temp +
            "\0USERPROFILE=" + Environment.GetFolderPath(Environment.SpecialFolder.UserProfile) +
            "\0WINDIR=" + win + "\0");
        bool initialized = false;
        try {
            Check(InitializeProcThreadAttributeList(list, 2, 0, ref size));
            initialized = true;
            Marshal.Copy(bytes, 0, block + 40, bytes.Length);
            Marshal.WriteIntPtr(block, block + 40);
            Marshal.WriteInt64(block, 8, 0);
            Marshal.WriteInt64(block, 16, 0);
            Marshal.WriteIntPtr(block, 24, input);
            Marshal.WriteIntPtr(block, 32, output);
            Check(UpdateProcThreadAttribute(list, 0, (IntPtr)0x20009, block, (IntPtr)24, IntPtr.Zero, IntPtr.Zero));
            Check(UpdateProcThreadAttribute(list, 0, (IntPtr)0x20002, block + 24, (IntPtr)16, IntPtr.Zero, IntPtr.Zero));
            Startup start = new Startup { size=112, flags=0x100, stdin=input, stdout=output,
                                          stderr=output, attributes=list };
            ProcessInfo info;
            string exe = cwd + @"\gemma.exe";
            Check(CreateProcess(exe, new StringBuilder("\"" + exe + "\" " + args),
                IntPtr.Zero, IntPtr.Zero, true, 0x08080400, env, cwd, ref start, out info));
            CloseHandle(info.thread);
            CloseHandle(info.process);
            return info.pid;
        } finally {
            if (initialized) DeleteProcThreadAttributeList(list);
            Marshal.FreeHGlobal(list);
            Marshal.FreeHGlobal(block);
            Marshal.FreeHGlobal(env);
        }
    }
}
'@
}

function Test-IsolatedChat([string] $Directory, [Security.Principal.SecurityIdentifier] $Sid) {
    $acl = Get-Acl -LiteralPath $Directory
    $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
        $sid, 'ReadAndExecute', 'ContainerInherit, ObjectInherit', 'None', 'Allow'))
    Set-Acl -LiteralPath $Directory -AclObject $acl
    $question = 'Назови столицу Франции одним словом.'
    $expected = 'Париж.'
    $send = [IO.Pipes.AnonymousPipeServerStream]::new('Out', 'Inheritable')
    $recv = [IO.Pipes.AnonymousPipeServerStream]::new('In', 'Inheritable')
    $child = $null
    try {
        $arguments = "--chat .\$modelDir"
        $childId = [GemmaPackageProbe]::Launch($Directory, $arguments, $sid,
            $send.ClientSafePipeHandle.DangerousGetHandle(), $recv.ClientSafePipeHandle.DangerousGetHandle())
        $child = [Diagnostics.Process]::GetProcessById($childId)
        # Keep a handle open so ExitCode is still queryable after /exit.
        [GemmaPackageProbe]::VerifyToken($child.Handle)
        $send.DisposeLocalCopyOfClientHandle()
        $recv.DisposeLocalCopyOfClientHandle()
        $reader = [IO.StreamReader]::new($recv, $utf8)
        $request = $utf8.GetBytes($question + [char]10)
        $send.Write($request, 0, $request.Length)
        $line = $reader.ReadLineAsync()
        if (-not $line.Wait(60000)) { throw 'No reply within 60 seconds.' }
        if ($line.Result -cne $expected) { throw "Unexpected offline reply: $($line.Result)" }
        $child.Refresh()
        $loaded = @($child.Modules)
        $system = [Environment]::SystemDirectory
        $exe = Join-Path $Directory 'gemma.exe'
        if ($exe -notin $loaded.FileName -or 'kernel32.dll' -notin $loaded.ModuleName) {
            throw "Incomplete module snapshot: $($loaded.FileName)"
        }
        foreach ($module in $loaded) {
            if ($module.FileName -eq $exe) { continue }
            if ([IO.Path]::GetDirectoryName($module.FileName) -ne $system -or
                $module.ModuleName -notin 'ntdll.dll','kernel32.dll','kernelbase.dll','apphelp.dll') {
                throw "Unexpected loaded module: $($module.FileName). Snapshot: $($loaded.ModuleName)"
            }
        }
        $request = $utf8.GetBytes('/exit' + [char]10)
        $send.Write($request, 0, $request.Length)
        if (-not $child.WaitForExit(10000)) { throw 'Chat exit timeout.' }
        if ($child.ExitCode -ne 0) { throw "Chat exited with status $($child.ExitCode)" }
        Write-Host "OK  Offline AppContainer, empty PATH, reply=$expected, loaded=$($loaded.ModuleName -join ', ')"
    } finally {
        if ($child) {
            if (-not $child.HasExited) { $child.Kill(); $child.WaitForExit() }
            $child.Dispose()
        }
        $send.Dispose()
        $recv.Dispose()
    }
}

$source = Get-PublicSources
$modelHashes = Read-ModelHashes $source['docs/model.sha256']
if (-not (Test-Path -LiteralPath (Join-Path $build 'gemma.exe') -PathType Leaf)) {
    & (Join-Path $root 'build.ps1')
}
$stage = Join-Path $build ("release-work-" + [Guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($stage)
try {
    $binary = @{
        'gemma.exe' = Join-Path $build 'gemma.exe'
        'README.md' = $source['docs/release.md']
        'model.sha256' = $source['docs/model.sha256']
    }
    $unpacked = Join-Path $stage 'binary'
    New-CheckedZip $binaryZip $binary $unpacked
    New-CheckedZip $sourceZip $source (Join-Path $stage 'source')

    # Rebuild the unpacked archive in a different path. A stale EXE or
    # missing build input must prevent publication of inconsistent ZIPs.
    $rebuild = Join-Path $stage 'source'
    & (Join-Path $rebuild 'build.ps1')
    $exeHash = Get-ReleaseHash (Join-Path $unpacked 'gemma.exe')
    if ((Get-ReleaseHash (Join-Path $rebuild 'build\gemma.exe')) -ne $exeHash) {
        throw 'Rebuilding from the source archive produced a different EXE.'
    }
    Write-Host "OK  source archive rebuild, gemma.exe SHA-256=$exeHash"

    if ($NoModel) {
        Write-Host 'NoModel: skipped model files, inference and AppContainer.'
    } else {
        $runtime = Join-Path $stage 'isolated'
        $model = Join-Path $runtime $modelDir
        [void][IO.Directory]::CreateDirectory($model)
        [IO.File]::Copy((Join-Path $unpacked 'gemma.exe'), (Join-Path $runtime 'gemma.exe'))
        foreach ($name in $required) {
            $copy = Join-Path $model $name
            [IO.File]::Copy((Join-Path (Join-Path $root $modelDir) $name), $copy)
            if ((Get-ReleaseHash $copy) -cne $modelHashes[$name]) { throw "Model mismatch: $name" }
        }
        $container = 'GemmaASM.Probe.' + [Guid]::NewGuid().ToString('N')
        $sid = [GemmaPackageProbe]::Create($container)
        try { Test-IsolatedChat $runtime $sid }
        finally { [GemmaPackageProbe]::Delete($container) }
    }
    $sums = foreach ($name in $binaryZip,$sourceZip) {
        "$(Get-ReleaseHash (Join-Path $stage $name))  $name"
    }
    [IO.File]::WriteAllLines((Join-Path $stage 'SHA256SUMS.txt'), [string[]]$sums, $utf8)
    [void][IO.Directory]::CreateDirectory($outputDir)
    foreach ($name in $binaryZip,$sourceZip,'SHA256SUMS.txt') {
        $target = Join-Path $outputDir $name
        [IO.File]::Copy((Join-Path $stage $name), $target, $true)
        if ((Get-ReleaseHash $target) -ne (Get-ReleaseHash (Join-Path $stage $name))) {
            throw "Copy failed: $name"
        }
    }
    Write-Host "Verified $outputDir"
    $sums
} finally {
    $resolved = (Resolve-Path -LiteralPath $stage).ProviderPath
    if ([IO.Path]::GetDirectoryName($resolved) -eq [IO.Path]::GetFullPath($build) -and
        [IO.Path]::GetFileName($resolved) -match '^release-work-[a-f0-9]{32}$') {
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
