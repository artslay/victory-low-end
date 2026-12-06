[CmdletBinding()]
param(
    [string]$Branch = 'main',
    [string]$ArchiveName = 'VIctory-Windows-x64.zip',
    [string]$AgilityVersion = '1.620.2',
    [switch]$SkipGitPull
)

$ErrorActionPreference = 'Stop'
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))

function Invoke-Checked {
    param(
        [Parameter(Mandatory)][string]$File,
        [Parameter(Mandatory)][string[]]$Arguments
    )

    Write-Host ([Environment]::NewLine + '> ' + $File + ' ' + ($Arguments -join ' ')) -ForegroundColor Cyan
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$File failed with exit code $LASTEXITCODE."
    }
}

function Assert-MsvcEnvironment {
    $linkCommand = Get-Command 'link.exe' -ErrorAction SilentlyContinue
    $clCommand = Get-Command 'cl.exe' -ErrorAction SilentlyContinue

    if (-not $linkCommand -or
        $linkCommand.Source -notmatch '(?i)\\VC\\Tools\\MSVC\\[^\\]+\\bin\\Hostx64\\x64\\link\.exe$' -or
        -not $clCommand -or
        $clCommand.Source -notmatch '(?i)\\VC\\Tools\\MSVC\\[^\\]+\\bin\\Hostx64\\x64\\cl\.exe$') {
        throw @"
MSVC x64 environment is not loaded.
Open CMD and run:
  call "F:\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
Then, in that same CMD, run:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "scripts\build-zip.ps1"
"@
    }

    if ([string]::IsNullOrWhiteSpace($env:WindowsSdkDir) -or
        [string]::IsNullOrWhiteSpace($env:WindowsSDKVersion)) {
        throw 'Windows SDK environment is missing. Run vcvars64.bat first.'
    }

    $sdkVersion = $env:WindowsSDKVersion.TrimEnd('\')
    $sdkLib = Join-Path $env:WindowsSdkDir "Lib\$sdkVersion"
    $umLib = Join-Path $sdkLib 'um\x64'
    $ucrtLib = Join-Path $sdkLib 'ucrt\x64'

    foreach ($required in @(
        (Join-Path $umLib 'kernel32.lib'),
        (Join-Path $ucrtLib 'ucrt.lib')
    )) {
        if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
            throw "Required Windows SDK library was not found: $required"
        }
    }

    $libEntries = @($env:LIB -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    foreach ($requiredDirectory in @($ucrtLib, $umLib)) {
        if (-not ($libEntries | Where-Object {
            $_.TrimEnd('\') -ieq $requiredDirectory.TrimEnd('\')
        })) {
            $libEntries = @($requiredDirectory) + $libEntries
        }
    }
    $env:LIB = $libEntries -join ';'

    Write-Host "MSVC: $($linkCommand.Source)" -ForegroundColor Green
    Write-Host "Windows SDK: $sdkVersion" -ForegroundColor Green
}

Push-Location $repoRoot
try {
    if ([IO.Path]::GetFileName($ArchiveName) -ne $ArchiveName -or
        [IO.Path]::GetExtension($ArchiveName) -ine '.zip') {
        throw 'ArchiveName must be a ZIP file name without a directory.'
    }
    if ($AgilityVersion -notmatch '^1\.620\.\d+$') {
        throw "AgilityVersion must be 1.620.x because apps/victory exports D3D12SDKVersion=620. Supplied: $AgilityVersion"
    }

    foreach ($tool in @('git', 'rustup', 'cargo', 'curl.exe')) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            throw "Required tool '$tool' was not found."
        }
    }

    $currentBranch = (& git rev-parse --abbrev-ref HEAD).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw 'The current directory is not a valid Git repository.'
    }
    if ($currentBranch -ne $Branch) {
        throw "Current branch is '$currentBranch'; this script is configured for '$Branch'. Switch branches or pass -Branch '$currentBranch'."
    }

    $trackedChanges = @(& git status --porcelain --untracked-files=no)
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not inspect the Git working tree.'
    }
    if ($trackedChanges.Count -gt 0) {
        throw "Tracked files have local changes. Commit or stash them before pulling: $([Environment]::NewLine)$($trackedChanges -join [Environment]::NewLine)"
    }

    if ($SkipGitPull) {
        $commit = (& git rev-parse --short HEAD).Trim()
        Write-Host "Using current commit: $commit" -ForegroundColor Green
    }
    else {
        $before = (& git rev-parse HEAD).Trim()
        if ($LASTEXITCODE -ne 0) {
            throw 'Could not determine the current Git commit.'
        }

        Write-Host "Updating branch '$Branch'..." -ForegroundColor Yellow
        Invoke-Checked 'git' @('pull', '--ff-only', 'origin', $Branch)

        $after = (& git rev-parse HEAD).Trim()
        if ($LASTEXITCODE -ne 0) {
            throw 'Could not determine the Git commit after updating.'
        }
        if ($after -ne $before) {
            Write-Host 'The branch changed. Restarting with the updated build script...' -ForegroundColor Yellow
            $hostExecutable = (Get-Process -Id $PID -ErrorAction Stop).Path
            if ([string]::IsNullOrWhiteSpace($hostExecutable)) {
                throw 'Could not locate the current PowerShell executable.'
            }
            $restartArguments = @(
                '-NoProfile', '-ExecutionPolicy', 'Bypass',
                '-File', $PSCommandPath,
                '-Branch', $Branch,
                '-ArchiveName', $ArchiveName,
                '-AgilityVersion', $AgilityVersion,
                '-SkipGitPull'
            )
            & $hostExecutable @restartArguments
            if ($LASTEXITCODE -ne 0) {
                throw "Updated build script failed with exit code $LASTEXITCODE."
            }
            return
        }

        $commit = $after.Substring(0, 7)
        Write-Host "Building commit: $commit" -ForegroundColor Green
    }

    Assert-MsvcEnvironment

    Write-Host 'Installing the Rust toolchain pinned by rust-toolchain.toml...' -ForegroundColor Yellow
    Invoke-Checked 'rustup' @('toolchain', 'install', '1.98.1')

    Write-Host 'Building the diagnostics runtime...' -ForegroundColor Yellow
    Invoke-Checked 'cargo' @(
        'build', '--locked', '--profile', 'diag',
        '-p', 'victory', '--features', 'diagnostics'
    )

    Write-Host 'Building the minimal native Rust launcher...' -ForegroundColor Yellow
    Invoke-Checked 'cargo' @('build', '--locked', '--release', '-p', 'victory-launcher')

    $runtimeExe = Join-Path $repoRoot 'target\diag\victory.exe'
    $launcherExe = Join-Path $repoRoot 'target\release\VIctoryLauncher.exe'
    foreach ($required in @($runtimeExe, $launcherExe)) {
        if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
            throw "Build completed without the expected executable: $required"
        }
    }

    Write-Host 'Checking the runtime Agility SDK exports...' -ForegroundColor Yellow
    # Use .NET process redirection instead of PowerShell's native-command
    # stderr stream. Windows PowerShell can promote native stderr records to
    # NativeCommandError when ErrorActionPreference is Stop, even with 2>&1.
    $inspectInfo = New-Object System.Diagnostics.ProcessStartInfo
    $inspectInfo.FileName = $runtimeExe
    $inspectInfo.Arguments = 'inspect "' + $runtimeExe + '" --exports'
    $inspectInfo.UseShellExecute = $false
    $inspectInfo.CreateNoWindow = $true
    $inspectInfo.RedirectStandardOutput = $true
    $inspectInfo.RedirectStandardError = $true

    $inspectProcess = New-Object System.Diagnostics.Process
    $inspectProcess.StartInfo = $inspectInfo
    try {
        if (-not $inspectProcess.Start()) {
            throw 'Could not start the runtime export inspection process.'
        }

        # Drain both redirected streams concurrently to avoid pipe deadlocks.
        $inspectStdoutTask = $inspectProcess.StandardOutput.ReadToEndAsync()
        $inspectStderrTask = $inspectProcess.StandardError.ReadToEndAsync()
        $inspectProcess.WaitForExit()
        $inspectExitCode = $inspectProcess.ExitCode
        $inspectStdoutText = $inspectStdoutTask.GetAwaiter().GetResult()
        $inspectStderrText = $inspectStderrTask.GetAwaiter().GetResult()

        $exportOutput = $inspectStdoutText
        if (-not [string]::IsNullOrWhiteSpace($inspectStderrText)) {
            if (-not [string]::IsNullOrWhiteSpace($exportOutput)) {
                $exportOutput += [Environment]::NewLine
            }
            $exportOutput += $inspectStderrText
        }
    }
    finally {
        $inspectProcess.Dispose()
    }

    if ($inspectExitCode -ne 0) {
        throw "Could not inspect runtime exports (exit code $inspectExitCode):$([Environment]::NewLine)$exportOutput"
    }
    if ($exportOutput -notmatch '(?m)\bD3D12SDKVersion\b' -or
        $exportOutput -notmatch '(?m)\bD3D12SDKPath\b') {
        throw "Runtime is missing required DirectX 12 Agility SDK exports:$([Environment]::NewLine)$exportOutput"
    }

    Write-Host 'Validating PowerShell scripts...' -ForegroundColor Yellow
    $scriptFiles = @(Get-ChildItem -LiteralPath (Join-Path $repoRoot 'scripts') -Filter '*.ps1' -File -Recurse)
    foreach ($scriptFile in $scriptFiles) {
        $tokens = $null
        $parseErrors = $null
        [System.Management.Automation.Language.Parser]::ParseFile(
            $scriptFile.FullName,
            [ref]$tokens,
            [ref]$parseErrors
        ) | Out-Null
        if ($parseErrors.Count -gt 0) {
            $details = $parseErrors | ForEach-Object { $_.ToString() }
            throw "PowerShell syntax error in $($scriptFile.FullName):$([Environment]::NewLine)$($details -join [Environment]::NewLine)"
        }
    }

    Write-Host "Preparing DirectX 12 Agility SDK $AgilityVersion..." -ForegroundColor Yellow
    $package = Join-Path $env:TEMP "Microsoft.Direct3D.D3D12.$AgilityVersion.nupkg"
    $packageZip = Join-Path $env:TEMP "Microsoft.Direct3D.D3D12.$AgilityVersion.expand.zip"
    $extract = Join-Path $env:TEMP "victory-agility-$AgilityVersion"
    $packageUrl = "https://www.nuget.org/api/v2/package/Microsoft.Direct3D.D3D12/$AgilityVersion"

    if (-not (Test-Path -LiteralPath $package -PathType Leaf) -or
        (Get-Item -LiteralPath $package).Length -lt 1000000) {
        Invoke-Checked 'curl.exe' @(
            '--fail', '--location', '--retry', '3', '--retry-delay', '2',
            '--output', $package, $packageUrl
        )
    }
    if ((Get-Item -LiteralPath $package).Length -lt 1000000) {
        throw 'The downloaded Agility SDK NuGet package is unexpectedly small.'
    }

    if (Test-Path -LiteralPath $extract) {
        Remove-Item -LiteralPath $extract -Recurse -Force
    }
    try {
        Copy-Item -LiteralPath $package -Destination $packageZip -Force
        Expand-Archive -LiteralPath $packageZip -DestinationPath $extract -Force
    }
    finally {
        Remove-Item -LiteralPath $packageZip -Force -ErrorAction SilentlyContinue
    }

    $sdkBin = Join-Path $extract 'build\native\bin\x64'
    $sdkFiles = @(
        (Join-Path $sdkBin 'D3D12Core.dll'),
        (Join-Path $sdkBin 'd3d12SDKLayers.dll'),
        (Join-Path $extract 'LICENSE.txt')
    )
    foreach ($file in $sdkFiles) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
            throw "Agility SDK package is missing required file: $file"
        }
    }

    # The local play script launches target\diag\victory.exe, so keep the
    # exact same Agility runtime beside that executable as in the ZIP.
    $runtimeAgility = Join-Path (Split-Path -Parent $runtimeExe) 'D3D12'
    New-Item -ItemType Directory -Force -Path $runtimeAgility | Out-Null
    Copy-Item -LiteralPath @($sdkFiles[0], $sdkFiles[1]) -Destination $runtimeAgility -Force

    $stagingRoot = Join-Path $repoRoot 'dist\zip-staging'
    $bundleRoot = Join-Path (Join-Path $stagingRoot 'content') 'victory'
    $bundleDiag = Join-Path $bundleRoot 'target\diag'
    $bundleAgility = Join-Path $bundleDiag 'D3D12'
    $bundleScripts = Join-Path $bundleRoot 'scripts'
    if (Test-Path -LiteralPath $stagingRoot) {
        Remove-Item -LiteralPath $stagingRoot -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $bundleAgility, $bundleScripts | Out-Null

    Copy-Item -LiteralPath $runtimeExe -Destination (Join-Path $bundleDiag 'victory.exe') -Force
    Copy-Item -LiteralPath $launcherExe -Destination (Join-Path $bundleRoot 'VIctoryLauncher.exe') -Force
    Copy-Item -LiteralPath $sdkFiles -Destination $bundleAgility -Force
    Copy-Item -LiteralPath (Join-Path $repoRoot '.victory-root') -Destination $bundleRoot -Force

    foreach ($name in @('play.ps1', 'play-low-end.cmd', 'bindings.example.txt')) {
        $source = Join-Path (Join-Path $repoRoot 'scripts') $name
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
            throw "Required runtime script is missing: $source"
        }
        Copy-Item -LiteralPath $source -Destination $bundleScripts -Force
    }

    $zipPath = Join-Path $repoRoot $ArchiveName
    $partialZip = Join-Path $repoRoot ([IO.Path]::ChangeExtension($ArchiveName, '.partial.zip'))
    if (Test-Path -LiteralPath $partialZip) {
        Remove-Item -LiteralPath $partialZip -Force
    }

    Write-Host 'Creating distributable ZIP...' -ForegroundColor Yellow
    Compress-Archive -Path $bundleRoot -DestinationPath $partialZip -CompressionLevel Optimal -Force
    if (-not (Test-Path -LiteralPath $partialZip -PathType Leaf) -or
        (Get-Item -LiteralPath $partialZip).Length -eq 0) {
        throw "ZIP archive was not created: $partialZip"
    }
    if (Test-Path -LiteralPath $zipPath -PathType Container) {
        throw "Archive destination is a directory, not a file: $zipPath"
    }

    $backupZip = $null
    if (Test-Path -LiteralPath $zipPath -PathType Leaf) {
        $backupZip = Join-Path $repoRoot ($ArchiveName + '.' + [Guid]::NewGuid().ToString('N') + '.bak')
        [IO.File]::Move($zipPath, $backupZip)
    }
    try {
        [IO.File]::Move($partialZip, $zipPath)
    }
    catch {
        if ($backupZip -and (Test-Path -LiteralPath $backupZip -PathType Leaf) -and
            -not (Test-Path -LiteralPath $zipPath)) {
            [IO.File]::Move($backupZip, $zipPath)
        }
        throw
    }

    if ($backupZip -and (Test-Path -LiteralPath $backupZip -PathType Leaf)) {
        Remove-Item -LiteralPath $backupZip -Force
    }
    Remove-Item -LiteralPath $stagingRoot -Recurse -Force

    $archive = Get-Item -LiteralPath $zipPath
    Write-Host ([Environment]::NewLine + 'Build and packaging completed.') -ForegroundColor Green
    Write-Host "Git commit : $commit"
    Write-Host "Runtime    : $runtimeExe"
    Write-Host "Launcher   : $launcherExe"
    Write-Host "Archive    : $zipPath"
    Write-Host ("ZIP size   : {0:N1} MiB" -f ($archive.Length / 1MB))
    Write-Host "Included: runtime, Agility SDK $AgilityVersion, minimal launcher and required runtime scripts."
    Write-Host 'Game files and user-specific cache/data/config are not included.'
}
finally {
    Pop-Location
}
