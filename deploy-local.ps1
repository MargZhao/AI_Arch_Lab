param(
    [switch]$Serve,
    [ValidateRange(1, 65535)]
    [int]$Port = 4173
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    & npm.cmd run build
    if ($LASTEXITCODE -ne 0) {
        throw "Build failed (exit code $LASTEXITCODE)."
    }

    $output = Join-Path $PSScriptRoot 'artifacts'
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $bundle = Join-Path $output "ai-architecture-lab-local-$stamp"
    $site = Join-Path $bundle 'site'
    New-Item -ItemType Directory -Path $site -Force | Out-Null
    Copy-Item -Path (Join-Path $PSScriptRoot 'dist\*') -Destination $site -Recurse
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'scripts\serve-local.mjs') -Destination $bundle
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'start-local.cmd') -Destination $bundle
    Compress-Archive -LiteralPath $bundle -DestinationPath "$bundle.zip"

    Write-Host "Folder: $bundle"
    Write-Host "ZIP:    $bundle.zip"
    if ($Serve) {
        & node (Join-Path $bundle 'serve-local.mjs') $Port
        if ($LASTEXITCODE -ne 0) {
            throw "Local server exited with code $LASTEXITCODE."
        }
    }
} finally {
    Pop-Location
}
