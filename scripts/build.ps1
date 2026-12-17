#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Reproducible release build script for leaves binaries and WASM bundle.
#>
[CmdletBinding()]
param(
    [string]$OutDir = "dist",
    [string]$Version = $env:LEAVES_VERSION,
    [string]$Commit = $env:LEAVES_COMMIT,
    [string]$BuildDate = $env:LEAVES_BUILD_DATE
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

if ([string]::IsNullOrWhiteSpace($Commit)) {
    try {
        $Commit = (git rev-parse --short HEAD 2>$null).Trim()
    } catch {
        $Commit = "unknown"
    }
    if ([string]::IsNullOrWhiteSpace($Commit)) { $Commit = "unknown" }
}

$dirty = ""
try {
    $porcelain = (git status --porcelain 2>$null)
    if ($porcelain) { $dirty = "-dirty" }
} catch {
    $dirty = ""
}

if ([string]::IsNullOrWhiteSpace($Version)) {
    try {
        $Version = (git describe --tags --exact-match 2>$null).Trim()
    } catch {
        $Version = ""
    }
    if ([string]::IsNullOrWhiteSpace($Version)) {
        $Version = "dev-$Commit"
    }
    $Version = "$Version$dirty"
}

if ([string]::IsNullOrWhiteSpace($BuildDate)) {
    if (-not [string]::IsNullOrWhiteSpace($env:SOURCE_DATE_EPOCH)) {
        $epochSec = [int64]$env:SOURCE_DATE_EPOCH
        $BuildDate = [DateTimeOffset]::FromUnixTimeSeconds($epochSec).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    } else {
        try {
            $gitDate = (git show -s --format=%cI HEAD 2>$null).Trim()
            if (-not [string]::IsNullOrWhiteSpace($gitDate)) {
                $BuildDate = [DateTimeOffset]::Parse($gitDate).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
            }
        } catch {
            $BuildDate = ""
        }
    }
    if ([string]::IsNullOrWhiteSpace($BuildDate)) {
        $BuildDate = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    }
}

$OutPath = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $RepoRoot $OutDir }
New-Item -ItemType Directory -Force -Path $OutPath | Out-Null

$targetGOOS = (& go env GOOS).Trim()
$exeExt = if ($targetGOOS -eq "windows") { ".exe" } else { "" }
$baseLdflags = "-s -w -buildid="
$cliLdflags = "$baseLdflags -X main.Version=$Version -X main.Commit=$Commit -X main.BuildDate=$BuildDate"
$prevCGO = $env:CGO_ENABLED
$env:CGO_ENABLED = "0"
try {

Write-Host "==> Building leaves CLI ($Version / $Commit)..."
$leavesOut = Join-Path $OutPath "leaves$exeExt"
& go build -trimpath -ldflags $cliLdflags -o $leavesOut ./cmd/leaves
if ($LASTEXITCODE -ne 0) { throw "go build ./cmd/leaves failed ($LASTEXITCODE)" }

Write-Host "==> Building recsys-control CLI ($Version / $Commit)..."
$controlOut = Join-Path $OutPath "recsys-control$exeExt"
& go build -trimpath -ldflags $cliLdflags -o $controlOut ./recsys/cmd/control
if ($LASTEXITCODE -ne 0) { throw "go build ./recsys/cmd/control failed ($LASTEXITCODE)" }

Write-Host "==> Building leaves-serving ($Version / $Commit)..."
$servingOut = Join-Path $OutPath "leaves-serving$exeExt"
Push-Location (Join-Path $RepoRoot "examples/serving-template")
try {
    & go build -trimpath -ldflags $cliLdflags -o $servingOut .
    if ($LASTEXITCODE -ne 0) { throw "go build examples/serving-template failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}

Write-Host "==> Building leaves.wasm (js/wasm)..."
$wasmOut = Join-Path $OutPath "leaves.wasm"
$prevGOOS = $env:GOOS
$prevGOARCH = $env:GOARCH
try {
    $env:GOOS = "js"
    $env:GOARCH = "wasm"
    & go build -trimpath -ldflags $baseLdflags -o $wasmOut ./examples/wasm
    if ($LASTEXITCODE -ne 0) { throw "go build ./examples/wasm failed ($LASTEXITCODE)" }
} finally {
    if ($null -eq $prevGOOS) { Remove-Item Env:GOOS -ErrorAction SilentlyContinue } else { $env:GOOS = $prevGOOS }
    if ($null -eq $prevGOARCH) { Remove-Item Env:GOARCH -ErrorAction SilentlyContinue } else { $env:GOARCH = $prevGOARCH }
}
} finally {
    if ($null -eq $prevCGO) { Remove-Item Env:CGO_ENABLED -ErrorAction SilentlyContinue } else { $env:CGO_ENABLED = $prevCGO }
}

$wasmLimit = 16 * 1024 * 1024
$wasmSize = (Get-Item $wasmOut).Length
if ($wasmSize -gt $wasmLimit) {
    throw "WASM size gate failed: $wasmSize bytes > $wasmLimit bytes (16 MiB)"
}

Write-Host "==> Generating SHA256SUMS.txt..."
$artifacts = @(
    "leaves$exeExt",
    "recsys-control$exeExt",
    "leaves-serving$exeExt",
    "leaves.wasm"
)
$sumLines = New-Object System.Collections.Generic.List[string]
foreach ($name in $artifacts) {
    $full = Join-Path $OutPath $name
    $hash = (Get-FileHash -Algorithm SHA256 -Path $full).Hash.ToLowerInvariant()
    $sumLines.Add("$hash  $name")
}
$sumsPath = Join-Path $OutPath "SHA256SUMS.txt"
[System.IO.File]::WriteAllText($sumsPath, ($sumLines -join "`n") + "`n", (New-Object System.Text.UTF8Encoding($false)))

Write-Host "Build completed successfully in $OutPath"
Get-Content $sumsPath | ForEach-Object { Write-Host "  $_" }
