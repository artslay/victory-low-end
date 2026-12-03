[CmdletBinding()]
param(
    [string]$BundleDirectory,
    [string]$AgilityVersion = '1.619.6',
    [string]$Branch = 'main',
    [string]$ArchiveName = 'VIctory-Windows-x64.zip',
    [switch]$SkipGitPull
)

$ErrorActionPreference = 'Stop'
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
if ([string]::IsNullOrWhiteSpace($BundleDirectory)) {
    $BundleDirectory = Join-Path (Split-Path -Parent $repoRoot) 'VIctory-local'
}
$bundle = [IO.Path]::GetFullPath($BundleDirectory)
$repoPrefix = $repoRoot.TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar

if ($bundle.Equals($repoRoot, [StringComparison]::OrdinalIgnoreCase) -or
    $bundle.StartsWith($repoPrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw "BundleDirectory must be outside the source repository. Current path: $bundle"
}
if ([IO.Path]::GetFileName($ArchiveName) -ne $ArchiveName -or
    [IO.Path]::GetExtension($ArchiveName) -ine '.zip') {
    throw 'ArchiveName must be a ZIP file name without a directory.'
}

$buildScript = Join-Path $PSScriptRoot 'build-zip.ps1'
if (-not (Test-Path -LiteralPath $buildScript -PathType Leaf)) {
    throw "Build script is missing: $buildScript"
}

Push-Location $repoRoot
$staging = Join-Path $env:TEMP ('victory-local-bundle-' + [Guid]::NewGuid().ToString('N'))
try {
    $buildArguments = @{
        Branch = $Branch
        ArchiveName = $ArchiveName
        AgilityVersion = $AgilityVersion
    }
    if ($SkipGitPull) {
        $buildArguments.SkipGitPull = $true
    }

    Write-Host 'Building the runtime/launcher and creating the clean ZIP...' -ForegroundColor Yellow
    & $buildScript @buildArguments

    $zipPath = Join-Path $repoRoot $ArchiveName
    if (-not (Test-Path -LiteralPath $zipPath -PathType Leaf)) {
        throw "Build did not produce the expected archive: $zipPath"
    }

    Expand-Archive -LiteralPath $zipPath -DestinationPath $staging -Force
    $packageRoot = Join-Path $staging 'victory'
    if (-not (Test-Path -LiteralPath $packageRoot -PathType Container)) {
        throw "The ZIP has an unexpected layout; missing: $packageRoot"
    }

    New-Item -ItemType Directory -Force -Path $bundle | Out-Null
    # Merge only build/runtime files. Existing local game files, cache, data,
    # logs and victory.toml are preserved.
    Get-ChildItem -LiteralPath $packageRoot -Force | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $bundle -Recurse -Force
    }

    foreach ($required in @(
        (Join-Path $bundle 'VIctoryLauncher.exe'),
        (Join-Path $bundle 'target\diag\victory.exe'),
        (Join-Path $bundle 'target\diag\D3D12\D3D12Core.dll')
    )) {
        if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
            throw "Portable bundle is incomplete; missing: $required"
        }
    }

    Write-Host ([Environment]::NewLine + 'Local bundle update completed.') -ForegroundColor Green
    Write-Host "Launcher : $(Join-Path $bundle 'VIctoryLauncher.exe')"
    Write-Host "Runtime  : $(Join-Path $bundle 'target\diag\victory.exe')"
    Write-Host "Bundle   : $bundle"
    Write-Host "ZIP      : $zipPath"
    Write-Host 'Existing cache/data/logs/victory.toml and game files were preserved.'
}
finally {
    if (Test-Path -LiteralPath $staging) {
        Remove-Item -LiteralPath $staging -Recurse -Force
    }
    Pop-Location
}
