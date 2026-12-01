# Put `tuar` on your PATH (Windows), tracking this checkout's release build.
#
#   powershell -ExecutionPolicy Bypass -File tools\install.ps1 [-Dir <install dir>]
#
# Copies target\release\tuar.exe to <Dir> (default %LOCALAPPDATA%\Programs\Tuar\bin), records the
# build's path in <Dir>\tuar.source, and adds <Dir> to the user PATH. From then on `tuar` updates
# itself on launch whenever the build has changed (see crates/tuar-cli/src/install.rs), so a new
# `cargo build --release` is picked up by the next `tuar` you start. Terminals already open keep
# their old PATH: open a new one (in VS Code, restart VS Code).
#
# Run it again to repair; `-Uninstall` removes <Dir> and the PATH entry.
param(
    [string]$Dir = (Join-Path $env:LOCALAPPDATA "Programs\Tuar\bin"),
    [switch]$Uninstall
)
$ErrorActionPreference = "Stop"

# the user PATH as stored (unexpanded %VARS% kept), so rewriting it changes nothing else
$key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Environment", $true)
$raw = [string]$key.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
$parts = @($raw -split ";" | Where-Object { $_ -ne "" })
$same = { param($p) [Environment]::ExpandEnvironmentVariables($p).TrimEnd("\") -ieq $Dir.TrimEnd("\") }
$onPath = @($parts | Where-Object { & $same $_ }).Count -gt 0

function Set-UserPath([string[]]$entries) {
    $backup = Join-Path (Split-Path -Parent $Dir) "user-path-backup.txt"
    New-Item -ItemType Directory -Force (Split-Path -Parent $backup) | Out-Null
    [IO.File]::WriteAllText($backup, $raw)
    $key.SetValue("Path", ($entries -join ";"), [Microsoft.Win32.RegistryValueKind]::ExpandString)
    # tell Explorer (and so new terminals) that the environment changed
    [Environment]::SetEnvironmentVariable("TUAR_INSTALL_NOTIFY", "1", "User")
    [Environment]::SetEnvironmentVariable("TUAR_INSTALL_NOTIFY", $null, "User")
    Write-Host "Previous user PATH saved to $backup"
}

if ($Uninstall) {
    if (Test-Path $Dir) { Remove-Item -Recurse -Force $Dir }
    if ($onPath) { Set-UserPath @($parts | Where-Object { -not (& $same $_) }) }
    Write-Host "Removed $Dir and its PATH entry."
    exit 0
}

$repo = Split-Path -Parent $PSScriptRoot
$build = Join-Path $repo "target\release\tuar.exe"
if (-not (Test-Path $build)) {
    Write-Error "No build at $build. Run 'cargo build --release' first."
}

New-Item -ItemType Directory -Force $Dir | Out-Null
Copy-Item -Force $build (Join-Path $Dir "tuar.exe")
[IO.File]::WriteAllText((Join-Path $Dir "tuar.source"), $build)

if (-not $onPath) {
    Set-UserPath ($parts + $Dir)
    Write-Host "Added $Dir to your user PATH. Open a new terminal to use it."
}
Write-Host "Installed $Dir\tuar.exe, following $build"
