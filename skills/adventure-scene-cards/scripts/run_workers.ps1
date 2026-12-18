param(
    [Parameter(Mandatory=$true)][string]$Root,
    [int]$Workers = 0,
    [int]$Timeout = 600,
    [int]$RetryLimit = 1
)

$ErrorActionPreference = 'Stop'
$scriptDir = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $scriptDir '..\..\..')).Path
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "project python not found: $python" }

if ([System.IO.Path]::IsPathRooted($Root)) {
    $rootAbs = (Resolve-Path -LiteralPath $Root).Path
} else {
    $rootAbs = (Resolve-Path -LiteralPath (Join-Path $repo $Root)).Path
}
$jobsDir = Join-Path $rootAbs 'jobs'
$plans = Get-ChildItem -LiteralPath $jobsDir -Filter 'worker_*.json' |
    Where-Object { $_.Name -match '^worker_\d+\.json$' } |
    Sort-Object { [int]($_.BaseName -replace 'worker_', '') }
if (-not $plans) { throw "no worker_*.json found in $jobsDir; run plan_adventure.py first" }
if ($Workers -gt 0) { $plans = @($plans | Select-Object -First $Workers) }

$t0 = Get-Date
$procs = @()
foreach ($p in $plans) {
    $idx = ($p.BaseName -replace 'worker_', '')
    $out = Join-Path $jobsDir "worker_${idx}.out.json"
    $err = Join-Path $jobsDir "worker_${idx}.err.log"
    $argList = @('tools/nano_banana_gen.py', '--plan', "`"$($p.FullName)`"", '--timeout', "$Timeout", '--retry-limit', "$RetryLimit")
    $proc = Start-Process -FilePath $python -ArgumentList $argList -WorkingDirectory $repo `
        -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
    $procs += [pscustomobject]@{ Index = $idx; Process = $proc; Out = $out; Err = $err }
    Write-Host "worker_${idx} started pid=$($proc.Id)"
}
foreach ($w in $procs) { $w.Process | Wait-Process }
Write-Host ("all workers finished in {0}s" -f [math]::Round(((Get-Date) - $t0).TotalSeconds))

$totalFail = 0
$anyParseError = $false
foreach ($w in $procs) {
    $msg = 'no output file'
    $f = 0
    if (Test-Path -LiteralPath $w.Out) {
        try {
            $j = Get-Content -LiteralPath $w.Out -Raw -Encoding UTF8 | ConvertFrom-Json
            $f = [int]$j.failures
            $totalFail += $f
            $saved = @($j.saved_files).Count
            $msg = "failures=$f saved=$saved"
        } catch {
            $anyParseError = $true
            $msg = "parse error: $($_.Exception.Message)"
        }
    }
    Write-Host "worker_$($w.Index): $msg"
}
if ($totalFail -gt 0 -or $anyParseError) { exit 1 }
exit 0
