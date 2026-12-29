# Dry check by default. -Start delegates only to the canonical loopback launcher.
[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$ApiPort = 8081,
    [ValidateSet("laptop")]
    [string]$RuntimeProfile = "laptop",
    [switch]$RequireDresConfig,
    [switch]$Start
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$Python = if ($env:OS -eq "Windows_NT") {
    Join-Path $ProjectRoot ".venv-runtime/Scripts/python.exe"
} else {
    Join-Path $ProjectRoot ".venv-runtime/bin/python"
}
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Missing competition runtime. Run scripts/bootstrap_runtime.ps1 -Profile laptop."
}

$Flags = @{
    AIC_PROFILE = $RuntimeProfile
    AIC_BATCH_ID = "vbs-v3c"
    AIC_VBS_ALL_BATCHES = "1"
    AIC_VBS_INCLUDE_LHE = "1"
    AIC_VBS_MVK1_VISIONE = "1"
    AIC_LOCAL_VLM = "off"
    AIC_VIDEO_REVIEW = "1"
    AIC_VIDEO_SEARCH = "1"
    DRES_PROFILE = "vbs2027"
    HF_HUB_OFFLINE = "1"
    PYTHONUTF8 = "1"
}
$Previous = @{}
Push-Location -LiteralPath $ProjectRoot
try {
    foreach ($Name in $Flags.Keys) {
        $Previous[$Name] = [Environment]::GetEnvironmentVariable($Name, "Process")
        [Environment]::SetEnvironmentVariable($Name, $Flags[$Name], "Process")
    }
    $Check = @("-B", "scripts/preflight_vbs_competition.py", "--api-port", [string]$ApiPort)
    if ($RequireDresConfig) { $Check += "--require-dres-config" }
    & $Python @Check
    if ($LASTEXITCODE -ne 0) {
        throw "VBS preflight blocked. Check the reason codes above. No service was started."
    }
    if ($Start) {
        # Isolate run_app's additional launch identity and PATH changes from the caller.
        $Shell = if ($PSVersionTable.PSEdition -eq "Desktop") {
            Join-Path $PSHOME "powershell.exe"
        } else {
            Join-Path $PSHOME "pwsh"
        }
        & $Shell -NoProfile -File (Join-Path $PSScriptRoot "run_app.ps1") -RuntimeProfile $RuntimeProfile -BatchId vbs-v3c -ApiPort $ApiPort
        if ($LASTEXITCODE -ne 0) { throw "Canonical VBS launcher failed." }
    }
}
finally {
    foreach ($Name in $Previous.Keys) {
        [Environment]::SetEnvironmentVariable($Name, $Previous[$Name], "Process")
    }
    Pop-Location
}
