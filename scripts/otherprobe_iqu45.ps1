# PROBE-ONLY (branch gvd/swarm2-otherprobe, never merged). Live other_s sub-block probe on IQU45.
#
# What it does: for each leg (1, 4, 8 cameras) it starts BeamNG.tech itself, runs the recorder exactly like the
# 2026-12-02 loopprof sweep (same args as /workspace/gvd-bench/loopprof_2026-12-02/x/8cam/*.launch.bat: west_coast_usa,
# sbr, --no-excursions --weave-guard --traffic 2, --cam-fetch parallel, --attach-only/--cameras/--rates all 10 Hz,
# repo config/cameras.yaml unchanged) PLUS --profile-stages --other-probe, closes ONLY the BeamNG it started, then
# prints per-block mean/p95/n per cam count and names the first block that grows with cam count.
#
# Live queue rules (same as orch4_ntfs64k.ps1 / iqu45_lane.md):
#   - Refuses (exit 3, STATE BLOCKED) if any BeamNG* process or any collect/train/run_vision python is already
#     running, or if a testlane pytest/suite job is running (timing would be invalid). It never kills those.
#   - Kills nothing but the collector python whose command line contains this leg's own out folder, and only
#     after the STOP file + grace period expired. BeamNG is closed with CloseMainWindow on the pids it started
#     (never force-killed; "STILL RUNNING" is reported instead).
#   - Deletes nothing. Out folders and the staged worktree stay.
#
# Run ONE at a time, alone, with BeamNG not running:
#   powershell -NoProfile -ExecutionPolicy Bypass -File <repo>\scripts\otherprobe_iqu45.ps1 -Tag tracer-otherprobe-<sha7> -Ref <sha7>
# (the code under test must be PUSHED; the script stages it from the lane clone E:\GVD_data\testlane\repo with
#  git fetch + a detached worktree, so no manual copy is needed.)
#
# Output: E:\GVD_data\bench\<Tag>\  (RESULT.txt, SUMMARY.txt, <leg>\ticks.jsonl + stdout/stderr, beamng logs)
# Wall time: about 3 x (BeamNG boot ~1-2 min + 45 s settle + run) + closes: expect ~25-30 min with the defaults.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $Tag,
    [string] $Ref = 'gvd/swarm2-otherprobe',
    [string] $ExpectSha = '',
    [string] $Legs = '1,4,8',
    [double] $Minutes8 = 3,
    [double] $Minutes4 = 2,
    [double] $Minutes1 = 2,
    [switch] $GilLeg,
    [string] $Python = 'C:\Users\MBeck\AppData\Local\Programs\Python\Python312\python.exe',
    [string] $BngExe = 'D:\BeamNG.tech\BeamNG.tech.v0.39.4.0\BeamNG.tech.exe',
    [string] $LaneRepo = 'E:\GVD_data\testlane\repo',
    [string] $Scratch = 'C:\Users\MBeck\GVD_scratch\otherprobe',
    [string] $Bench = 'E:\GVD_data\bench'
)
$ErrorActionPreference = 'Continue'
if ($Tag -notmatch '^[A-Za-z0-9._-]+$') { throw 'Tag: letters, digits, . _ - only' }
$Root = Join-Path $Bench $Tag
$Result = Join-Path $Root 'RESULT.txt'
$Summary = Join-Path $Root 'SUMMARY.txt'
if (Test-Path $Root) { Write-Output "BLOCKED: $Root exists (tags are unique, pick a new one)"; exit 4 }
New-Item -ItemType Directory -Force $Root | Out-Null
$Log = Join-Path $Root 'orch.log'
function L($m) { $line = "$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ss') $m"; $line | Out-File -Append -Encoding utf8 $Log; Write-Output $line }
function Finish($state, $rc, $extra) {
    @("STATE $state", "tag $Tag", "sha $script:Sha", "ref $Ref", "exit $rc", "finished $(Get-Date -Format 'yyyy-MM-ddTHH:mm:ss')") + $extra |
        Out-File -Encoding utf8 $Result
    L "STATE $state exit=$rc"
    exit $rc
}

# 1) stage the pushed code (detached worktree off the lane clone; never touches the lane's own worktrees)
$script:Sha = 'unknown'
New-Item -ItemType Directory -Force $Scratch | Out-Null
& git -C $LaneRepo fetch origin --quiet 2>&1 | Out-Null
$full = (& git -C $LaneRepo rev-parse --verify --quiet "origin/$Ref^{commit}" 2>$null)
if (-not $full) { $full = (& git -C $LaneRepo rev-parse --verify --quiet "$Ref^{commit}" 2>$null) }
if (-not $full) { Write-Output "ERROR: cannot resolve Ref $Ref in $LaneRepo"; Finish 'ERROR' 2 @("reason: cannot resolve $Ref") }
$script:Sha = $full.Trim()
$Code = Join-Path $Scratch $Tag
& git -C $LaneRepo worktree add --detach $Code $script:Sha 2>&1 | Out-Null
$have = (& git -C $Code rev-parse HEAD 2>$null)
# ---- header: tag + git SHA first, so every log starts with them
L "TAG $Tag"
L "GIT_SHA $have (ref $Ref)"
L "host $env:COMPUTERNAME user $env:USERNAME legs=$Legs minutes 1cam=$Minutes1 4cam=$Minutes4 8cam=$Minutes8 gil_leg=$($GilLeg.IsPresent)"
if (-not $have -or $have.Trim() -ne $script:Sha) { Finish 'ERROR' 2 @("reason: worktree HEAD $have != $script:Sha") }
if ($ExpectSha -and -not $script:Sha.StartsWith($ExpectSha)) { Finish 'ERROR' 2 @("reason: sha $script:Sha does not start with ExpectSha $ExpectSha") }
if (-not (Test-Path (Join-Path $Code 'scripts\otherprobe_summary.py'))) { Finish 'ERROR' 2 @('reason: ref has no scripts\otherprobe_summary.py (not the probe branch?)') }

# 2) lane rules: never run over a live BeamNG, a GVD python, or a testlane job
function Busy-Reason {
    $bng = Get-Process -Name 'BeamNG*' -ErrorAction SilentlyContinue
    if ($bng) { return "BeamNG running pids $($bng.Id -join ',')" }
    $py = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match 'collect_scene_lanes|run_vision|train|run_subset|run_offline_suite|pytest' }
    if ($py) { return "python busy pids $(($py | ForEach-Object { $_.ProcessId }) -join ',')" }
    return ''
}
$busy = Busy-Reason
if ($busy) { L "BLOCKED: $busy"; Finish 'BLOCKED' 3 @("reason: $busy") }
$vol = Get-Volume E -ErrorAction SilentlyContinue
if ($vol) { L "E: fs=$($vol.FileSystem) alloc=$($vol.AllocationUnitSize) free_gb=$([int]($vol.SizeRemaining/1GB))" }
if ($vol -and $vol.SizeRemaining -lt 40GB) { Finish 'ERROR' 5 @('reason: E: free space < 40 GB') }

# 3) legs
$CamSets = @{
    '1' = 'main'
    '4' = 'main,narrow,wide,pillarL'
    '8' = 'narrow,main,wide,pillarL,pillarR,repeatL,repeatR,rear'
}
$Mins = @{ '1' = $Minutes1; '4' = $Minutes4; '8' = $Minutes8 }
$legList = @()
foreach ($n in ($Legs -split ',')) { $n = $n.Trim(); if ($CamSets.ContainsKey($n)) { $legList += ,@($n, "${n}cam", $false) } }
if ($GilLeg) { $legList += ,@('8', '8cam_gil', $true) }
if ($legList.Count -eq 0) { Finish 'ERROR' 2 @('reason: no legs') }
$legOut = [ordered]@{}
$anyFail = $false

foreach ($leg in $legList) {
    $n = $leg[0]; $label = $leg[1]; $gil = $leg[2]
    $busy = Busy-Reason
    if ($busy) { L "BLOCKED before ${label}: $busy"; $anyFail = $true; break }
    $cams = $CamSets[$n]
    $rates = (($cams -split ',') | ForEach-Object { "$_=10" }) -join ','
    $legDir = Join-Path $Root $label
    New-Item -ItemType Directory -Force $legDir | Out-Null
    $OUT = Join-Path $legDir 'rec'
    L "== leg $label cams=$cams minutes=$($Mins[$n]) gil=$gil"
    $sam = $null
    $t0 = Get-Date
    $bng = Start-Process -FilePath $BngExe -ArgumentList '-tcom -console -gfx vk' -WorkingDirectory (Split-Path $BngExe) -PassThru
    L "bng launcher pid=$($bng.Id)"
    $up = $false
    while (((Get-Date) - $t0).TotalSeconds -lt 300) {
        if (Get-NetTCPConnection -LocalPort 25252 -State Listen -ErrorAction SilentlyContinue) { $up = $true; break }
        Start-Sleep 5
    }
    L "port25252 up=$up after $([int]((Get-Date)-$t0).TotalSeconds)s"
    # only processes that started after we launched: the ones we may close later
    $ours = @(Get-Process -Name 'BeamNG*' -ErrorAction SilentlyContinue | Where-Object { $_.StartTime -ge $t0.AddSeconds(-5) } | ForEach-Object { $_.Id })
    L "our bng pids=$($ours -join ',')"
    $legFailed = $false
    if ($up) {
        Start-Sleep 45
        New-Item -ItemType Directory -Force $OUT | Out-Null
        $bat = Join-Path $legDir 'launch.bat'
        $gilLine = if ($gil) { 'set GVD_OTHERPROBE_GIL=1' } else { 'rem no gil gauge' }
        $argLine = "scripts\collect_scene_lanes.py --map west_coast_usa --ego-model sbr --no-vary-env --weave-guard --no-excursions --traffic 2 --minutes $($Mins[$n]) --smoke-s 60 --data-dir E:\GVD_data --out `"$OUT`" --profile-stages --other-probe --cam-fetch parallel --attach-only $cams --cameras $cams --rates $rates"
        @('@echo off', 'set GVD_PROFILE_STAGES=1', 'set GVD_OTHERPROBE=1', $gilLine, "cd /d $Code",
          "`"$Python`" -u $argLine > `"$legDir\stdout.txt`" 2> `"$legDir\stderr.txt`"",
          "echo EXITCODE=%ERRORLEVEL% > `"$legDir\exit.txt`"") | Out-File -Encoding ascii $bat
        L "collect start bat=$bat"
        L "collect args $argLine"
        $p = Start-Process -FilePath 'cmd.exe' -ArgumentList "/c `"$bat`"" -WindowStyle Hidden -PassThru
        L "collect cmd pid=$($p.Id)"
        $s0 = Get-Date; $stopped = $false
        $capMin = [double]$Mins[$n] + 10.0
        while (-not $p.HasExited) {
            Start-Sleep 10
            $el = ((Get-Date) - $s0).TotalMinutes
            if (-not $stopped -and $el -gt $capMin) { New-Item -ItemType File -Force (Join-Path $OUT 'STOP') | Out-Null; $stopped = $true; L "cap $capMin min: STOP file" }
            if ($stopped -and $el -gt ($capMin + 3)) {
                # only OUR collector: its command line carries this leg's out folder
                Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match [regex]::Escape($OUT) } |
                    ForEach-Object { Stop-Process -Id $_.ProcessId -Force; L "killed our collector pid=$($_.ProcessId)" }
                $legFailed = $true
                break
            }
        }
        $exitTxt = (Get-Content (Join-Path $legDir 'exit.txt') -ErrorAction SilentlyContinue)
        L "collect done after $([math]::Round(((Get-Date)-$s0).TotalMinutes,1)) min; $exitTxt"
        if ($exitTxt -notmatch 'EXITCODE=0') { $legFailed = $true }
        Copy-Item 'E:\GVD_data\status\collect.json' (Join-Path $legDir 'status_collect.json') -ErrorAction SilentlyContinue
        Copy-Item (Join-Path $OUT 'ticks.jsonl') (Join-Path $legDir 'ticks.jsonl') -ErrorAction SilentlyContinue
    } else {
        $legFailed = $true
    }
    # graceful close of the BeamNG we started (never force-killed)
    foreach ($id in $ours) {
        $pr = Get-Process -Id $id -ErrorAction SilentlyContinue
        if ($pr -and $pr.MainWindowHandle -ne 0) { L "CloseMainWindow pid=$id sent=$($pr.CloseMainWindow())" }
    }
    $w0 = Get-Date
    while ($ours.Count -gt 0 -and ((Get-Date)-$w0).TotalSeconds -lt 120 -and (Get-Process -Id $ours -ErrorAction SilentlyContinue)) { Start-Sleep 5 }
    $left = if ($ours.Count -gt 0) { Get-Process -Id $ours -ErrorAction SilentlyContinue } else { $null }
    if ($left) { L "bng STILL RUNNING pids=$($left.Id -join ',') (not force-killed); stopping the sweep"; $legFailed = $true }
    else { L 'bng closed' }
    Get-ChildItem 'C:\Users\MBeck\AppData\Local\BeamNG\BeamNG.tech\current\beamng.log' -ErrorAction SilentlyContinue |
        ForEach-Object { Copy-Item $_.FullName (Join-Path $legDir 'beamng.log') }
    if (Test-Path (Join-Path $legDir 'ticks.jsonl')) { $legOut[$label] = Join-Path $legDir 'ticks.jsonl' }
    if ($legFailed) { $anyFail = $true }
    if ($left) { break }
    Start-Sleep 10
}

# 4) summary (stdlib python, no torch/beamngpy needed): growth is computed over the non-gil legs in cam order
$sumArgs = @()
foreach ($k in $legOut.Keys) { if ($k -notmatch 'gil') { $sumArgs += "$k=$($legOut[$k])" } }
if ($sumArgs.Count -ge 1) {
    & $Python (Join-Path $Code 'scripts\otherprobe_summary.py') --json (Join-Path $Root 'summary.json') @sumArgs 2>&1 | Out-File -Encoding utf8 $Summary
    foreach ($k in $legOut.Keys) {
        if ($k -match 'gil') {
            "`n== GIL-gauge leg $k (watchdog thread on; compare with 8cam, expect small perturbation)" | Out-File -Append -Encoding utf8 $Summary
            & $Python (Join-Path $Code 'scripts\otherprobe_summary.py') "$k=$($legOut[$k])" 2>&1 | Out-File -Append -Encoding utf8 $Summary
        }
    }
    $body = Get-Content $Summary -Raw
    $header = "TAG $Tag`nGIT_SHA $($script:Sha)`n`n"
    ($header + $body) | Out-File -Encoding utf8 $Summary
    Get-Content $Summary | ForEach-Object { Write-Output $_ }
} else { L 'no ticks.jsonl from any leg: no summary' }
$extra = @("summary $Summary", "legs_with_ticks $($legOut.Keys -join ',')", 'note: timing is only valid if nothing else used the PC during the run (check resources/other jobs).')
if ($anyFail -or $sumArgs.Count -eq 0) { Finish 'FAIL' 1 $extra }
Finish 'PASS' 0 $extra
