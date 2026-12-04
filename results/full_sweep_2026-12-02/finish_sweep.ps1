# Validate and plot this experiment once its checkpoint reports the complete grid.
param([string]$OutputDirectory = $PSScriptRoot)

$ErrorActionPreference = 'Stop'
$experimentDirectory = (Resolve-Path -LiteralPath $OutputDirectory).Path
$pythonExecutable = 'C:\Program Files\Blender Foundation\Blender 3.6\3.6\python\bin\python.exe'
$rExecutable = 'C:\Program Files\R\R-4.3.1\bin\Rscript.exe'
$statusPath = Join-Path $experimentDirectory 'report_status.json'
$logPath = Join-Path $experimentDirectory 'report.log'
$env:LC_ALL = 'C'
$env:LANG = 'C'

# Wait outside the training process so completed raw results survive report failures.
@{ status = 'waiting_for_training'; worker_pid = $PID; updated_utc = [DateTime]::UtcNow.ToString('o') } |
    ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding UTF8
try {
    while ($true) {
        $progressPath = Join-Path $experimentDirectory 'progress.json'
        if (Test-Path -LiteralPath $progressPath) {
            $progress = Get-Content -LiteralPath $progressPath -Raw | ConvertFrom-Json
            if ($progress.status -eq 'complete') { break }
        }
        Start-Sleep -Seconds 30
    }

    @{ status = 'validating'; updated_utc = [DateTime]::UtcNow.ToString('o') } |
        ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding UTF8
    & $pythonExecutable (Join-Path $experimentDirectory 'analyze_results.py') *>> $logPath
    if ($LASTEXITCODE -ne 0) { throw "Analysis exited with code $LASTEXITCODE" }

    @{ status = 'plotting'; updated_utc = [DateTime]::UtcNow.ToString('o') } |
        ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding UTF8
    $previousErrorPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $rExecutable (Join-Path $experimentDirectory 'plot_results.R') $experimentDirectory *>> $logPath
    $plotExitCode = $LASTEXITCODE
    $ErrorActionPreference = $previousErrorPreference
    if ($plotExitCode -ne 0) { throw "Plotting exited with code $plotExitCode" }

    @{ status = 'complete'; completed_runs = 5400; configurations = 180; seeds_per_setting = 30;
       updated_utc = [DateTime]::UtcNow.ToString('o') } |
        ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding UTF8
}
catch {
    @{ status = 'failed'; error = $_.Exception.Message; updated_utc = [DateTime]::UtcNow.ToString('o') } |
        ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding UTF8
    $_ | Out-String | Add-Content -LiteralPath $logPath
    exit 1
}
