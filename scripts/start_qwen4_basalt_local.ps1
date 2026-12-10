[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)]
    [int]$Port = 9950,
    # The server binary and its engine; override to bench another build.
    [string]$Server = 'C:/AI/tools/basalt-qwen4-n1x',
    [string]$Model = 'C:/AI/models/qwen4-basalt-072/Qwen4-35B-A3B-NVFP4.basalt',
    [ValidateRange(8192, 262144)]
    [int]$Context = 131072,
    # Measured on 5 December 2026: 16 slots with -RamReserveMiB 4096 give 223-229 tok/s
    # aggregate at 16 clients, keep the 131072 context, and survive four 2k-token sessions.
    # -MaxRunning 4 -RamReserveMiB 2048 is the conservative profile.
    [ValidateRange(1, 64)]
    [int]$MaxRunning = 16,
    # Four measured/ready regimes:
    # 'agents'      : 16 slots at 131072 INT8, DFlash2 (default short/fleet profile).
    # 'long'        : 4 slots at 262144 with the NVFP4 KV pool (29.5 GiB), validated on 8 December 2026.
    # 'fast-decode' : 4 slots at 131072 INT8 with the Dec-7 MTP drafter (+9..18% single-stream greedy decode).
    # 'precision'   : 4 slots at 131072 FP16 KV with Qwen4-35B-A3B-MXFP8.basalt (maximum precision).
    # A profile wins over -MaxRunning; explicit -Model, -Context, -Kv or -Drafter still override it.
    [ValidateSet('agents', 'long', 'fast-decode', 'precision')]
    [string]$Profile,
    # dflash2 or mtp: the pack carries both drafters and dflash2 is the one-card default.
    [ValidateSet('dflash2', 'mtp')]
    [string]$Drafter = 'dflash2',
    # 0 disables speculation: the greedy oracle of the campaign.
    [ValidateRange(0, 16)]
    [int]$Spec = 8,
    [ValidateSet('int8', 'fp16', 'k8v5', 'q4_0', 'k8v4', 'nvfp4')]
    [string]$Kv = 'int8',
    # KiB of VRAM kept clear of the planner; the windows' graphs and the head live there.
    [ValidateRange(256, 4096)]
    [int]$VramReserveMiB = 700,
    # MiB of host RAM kept free of the planner. On this N1X only ~30.5 GiB of RAM is visible to
    # Windows, so four slots of 131072 pin enough (experts + prompt buffers) to starve the slot
    # state allocation; raising this budget makes the planner pin less.
    [ValidateRange(512, 16384)]
    [int]$RamReserveMiB = 4096,
    # Batched prompt processing chunk. Measured on 5 December 2026 on main 0a603b55: the auto
    # choice (65536) and an explicit 65536 both fail at 64K depth (staging allocation, then
    # elastic KV out of memory), while 49152 reads 64K at 4540 tok/s, 32768 at 4375 and 16384
    # at 4255. 0 keeps the engine's own choice.
    [ValidateRange(0, 65536)]
    [int]$PrefillChunk = 49152,
    # Share of the streamed prompt experts the CPU pool computes instead of the GPU. Measured on
    # 5 December 2026: 0 gives 4076 tok/s at 16K against 3954 at the default 0.6.
    [ValidateRange(0.0, 1.0)]
    [double]$PrefillCpuShare = 0.0,
    # Wait strategy for GPU sync (0.7.1-turbo N1X): 'auto' yields +1% higher throughput on 64/64; 'lazy' lowers host CPU use.
    [ValidateSet('auto', 'spin', 'yield', 'block', 'lazy')]
    [string]$GpuWait = 'auto',
    # Per-layer n-gram embedding source: 'auto' (RAM if experts in VRAM/RAM and headroom holds), 'direct' (SSD unbuffered), or 'ram' (locked in RAM).
    [ValidateSet('auto', 'direct', 'ram')]
    [string]$PleIo = 'auto',
    # Release virtual commit charge of unused mmap/VRAM arenas on Windows when supported (PR #1614).
    [switch]$ReleaseVramCommit = $true,
    # Optional experimental Basalt flags (comma-separated NAME=VALUE, e.g. 'gdn_fold=1,tile_min=9').
    # Default on promoted v0.7.3-n1x (05f3039c04): 'gdn_fold=1' for multi-slot text serving without --vision
    # (bit-exact 0/1110 diff, +11..18% C=2, +6.6% C=4, 90.9 MiB VRAM). Pass -Exp '' to disable.
    [string]$Exp,
    # Optional runtime FP32 Layer-39 Q/V Pi-LoRA adapter binary (e.g. C:/AI/models/qwen4-pi-lora/pilora_l39.bin).
    [string]$PiLora,
    # Tokens kept back for closing the reasoning and writing the answer. -1 leaves the server's
    # default, which is 'auto' (a quarter of the cap, at least 512): measured 8 December 2026,
    # that reserve is what saves a tool call at a 128-token cap (6/6 calls against 3/8 with
    # reasoning_effort 'none', where there is no reasoning block to close and nothing is kept).
    [ValidateRange(0, 65536)]
    [int]$AnswerRoom = -1,
    [ValidateRange(0, 65536)]
    [int]$ThinkingLoopTokens = -1,
    [ValidateRange(0, 128)]
    [int]$PromptCache = 32,
    # Page-locked RAM every slot's conversation checkpoints share (engine default 4096). At 4 slots
    # and 256K, 4096 holds 63 checkpoints of 63.1 MiB for 32 requested per slot.
    [ValidateRange(1024, 32768)]
    [int]$CheckpointPoolMiB = 4096,
    [ValidateRange(0, 32768)]
    [int]$ConversationCacheMiB = 16384,
    [ValidateRange(1, 64)]
    [int]$ConversationCacheSlots = 16,
    [ValidateRange(512, 16384)]
    [int]$ConversationCacheMinFreeMiB = 4096,
    [ValidateRange(0, 65536)]
    [int]$ConversationCacheDiskMiB = 16384,
    [ValidateRange(-1, 65536)]
    [int]$ReasoningBudgetTokens = 8192,
    [switch]$ForceCallOnReopen = $true,
    [ValidateRange(0.0, 1.0)]
    [double]$RelaxedDrafting = 0.0,
    [switch]$ProfileTiming,
    [switch]$EmbeddingGpu,
    [switch]$NoCapture,
    [switch]$AllowLowCommit,
    [switch]$Vision,
    [switch]$VisionFp8,
    # Pin host CUDA submission thread to Windows ARM64 P-cores (verified bit-exact, -1.9%..-6.1% median TTFT across C=1..16).
    [switch]$PinPCores = $true,
    [switch]$RefusalGuard,
    [ValidateSet('off', 'auto', 'ban-cjk')]
    [string]$ScriptFilter = 'off'
)

$ErrorActionPreference = 'Stop'
$python = 'C:/AI/tools/basalt-sdk/venv/Scripts/python.exe'
$engine = Join-Path $Server 'bin/basalt.exe'

# A named profile sets the slot count and overrides -MaxRunning. Explicit -Model, -Context,
# -Kv or -Drafter still win over profile defaults.
if ($Profile -eq 'agents') { $MaxRunning = 16 }
if ($Profile -eq 'long') {
    $MaxRunning = 4
    if (-not $PSBoundParameters.ContainsKey('Context')) { $Context = 262144 }
    if (-not $PSBoundParameters.ContainsKey('Kv'))      { $Kv = 'nvfp4' }
}
if ($Profile -eq 'fast-decode') {
    $MaxRunning = 4
    if (-not $PSBoundParameters.ContainsKey('Drafter')) { $Drafter = 'mtp' }
}
if ($Profile -eq 'precision') {
    $MaxRunning = 4
    if (-not $PSBoundParameters.ContainsKey('Kv'))    { $Kv = 'fp16' }
    if (-not $PSBoundParameters.ContainsKey('Model')) { $Model = 'C:/AI/models/qwen4-basalt-072/Qwen4-35B-A3B-MXFP8.basalt' }
    if (-not $PSBoundParameters.ContainsKey('PleIo')) { $PleIo = 'direct' }
    if (-not $PSBoundParameters.ContainsKey('ConversationCacheMiB')) { $ConversationCacheMiB = 4096 }
    if (-not $PSBoundParameters.ContainsKey('ConversationCacheSlots')) { $ConversationCacheSlots = 4 }
}
foreach ($file in @($python, $engine, $Model)) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Fichier indisponible : $file" }
}
if ($PiLora) {
    if (!(Test-Path -LiteralPath $PiLora -PathType Leaf)) { throw "Adaptateur Pi-LoRA indisponible : $PiLora" }
}

# The CUDA runtime DLLs live outside the build; the engine loads them itself.
$cuda = 'C:/AI/tools/basalt-sdk/cuda/bin/arm64'
$cuda2 = 'C:/AI/tools/basalt-sdk/cuda/bin'
$env:PATH = "$cuda;$cuda2;$env:PATH"

# The failure mode of the 4 December campaign: a second engine resident eats the Windows
# commit the GPU allocations are charged to, and the engine dies on its first growth step.
$os = Get-CimInstance Win32_OperatingSystem
$commitLimitGiB = $os.TotalVirtualMemorySize / 1MB
$commitFreeGiB = $os.FreeVirtualMemory / 1MB
$visibleGiB = $os.TotalVisibleMemorySize / 1MB
Write-Host ("commit {0:N1} GiB free of {1:N1} GiB, {2:N1} GiB of RAM visible" -f $commitFreeGiB, $commitLimitGiB, $visibleGiB)
if ($commitFreeGiB -lt 30 -and !$AllowLowCommit) {
    throw ("seulement {0:N1} GiB de commit libre : arrêter l'autre moteur (llama.cpp) ou passer -AllowLowCommit" -f $commitFreeGiB)
}

$engineArgs = @(
    '--model', $Model,
    '--kv', $Kv,
    '--max-context', "$Context",
    '--max-running', "$MaxRunning",
    '--drafter', $Drafter,
    '--spec', "$Spec",
    '--vram-reserve-mib', "$VramReserveMiB",
    '--ram-reserve-mib', "$RamReserveMiB",
    '--prefill-cpu-share', "$PrefillCpuShare"
)
if ($PrefillChunk -gt 0) { $engineArgs += @('--prefill', "$PrefillChunk") }
$helpText = $null
if ($EmbeddingGpu -or $ReleaseVramCommit -or $GpuWait -or $PleIo -or $PiLora -or $Vision -or $PinPCores -or $VisionFp8 -or ($ScriptFilter -ne 'off') -or ($PromptCache -ge 0) -or ($ConversationCacheMiB -gt 0) -or ($ConversationCacheDiskMiB -gt 0) -or ($RelaxedDrafting -gt 0.0) -or $PSBoundParameters.ContainsKey('CheckpointPoolMiB')) {
    $helpText = & {
        $ErrorActionPreference = 'Continue'
        $PSNativeCommandUseErrorActionPreference = $false
        (& $engine --help 2>&1) -join "`n"
    }
}
function Get-EngineOption {
    param(
        [Parameter(Mandatory)]
        [string]$Name,
        [string[]]$Values = @(),
        [switch]$Required
    )
    $pattern = '(?m)^\s*{0}(?=\s|[,=]|$)' -f [regex]::Escape($Name)
    if ($helpText -cmatch $pattern) { return @($Name) + @($Values) }
    $message = "Option $Name absente de $engine"
    if ($Required) { throw "$message : le réglage demandé n'est pas pris en charge." }
    Write-Warning "$message : le réglage par défaut n'est pas appliqué."
    return @()
}
if ($GpuWait) {
    $engineArgs += Get-EngineOption '--gpu-wait' @($GpuWait) -Required:($PSBoundParameters.ContainsKey('GpuWait'))
}
if ($PleIo) {
    $resolvedPleIo = $PleIo
    if ($resolvedPleIo -eq 'auto' -and $helpText -cnotmatch '--ple-io\s+[^\r\n]*auto') {
        $resolvedPleIo = if ($visibleGiB -ge 44) { 'ram' } else { 'direct' }
    }
    if ($helpText -cmatch '(?<!\S)--ple-io(?=\s|[,=]|$)') {
        $engineArgs += @('--ple-io', $resolvedPleIo)
    } elseif ($PSBoundParameters.ContainsKey('PleIo')) {
        $engineArgs += @('--ple-io', $resolvedPleIo)
    }
}
if (-not $PSBoundParameters.ContainsKey('Exp') -and -not $PSBoundParameters.ContainsKey('Server')) {
    $defaultExp = @('qsa_rg_v2=1', 'gdn_decay_clamp=1', 'prompt_end_ckpt=1')
    if ($MaxRunning -gt 1 -and $Spec -gt 0 -and -not $Vision -and ($Drafter -in @('dflash2', 'mtp')) -and ($Kv -in @('int8', 'fp16', 'k8v5', 'nvfp4', 'q4_0'))) {
        $defaultExp = @('gdn_fold=1') + $defaultExp
    }
    $Exp = $defaultExp -join ','
}
if ($Exp) { $engineArgs += @('--exp', $Exp) }
if ($PiLora) { $engineArgs += Get-EngineOption '--pilora' @($PiLora) -Required }
if ($AnswerRoom -ge 0) { $engineArgs += Get-EngineOption '--answer-room' @("$AnswerRoom") -Required }
if ($ThinkingLoopTokens -ge 0) { $engineArgs += Get-EngineOption '--thinking-loop-tokens' @("$ThinkingLoopTokens") -Required }
if ($ReasoningBudgetTokens -ge 0) {
    $engineArgs += Get-EngineOption '--reasoning-budget-tokens' @("$ReasoningBudgetTokens") -Required:($PSBoundParameters.ContainsKey('ReasoningBudgetTokens'))
}
if ($ForceCallOnReopen) {
    $engineArgs += Get-EngineOption '--force-call-on-reopen' -Required:($PSBoundParameters.ContainsKey('ForceCallOnReopen'))
}
if ($PromptCache -ge 0 -and $helpText -cmatch '(?<!\S)--prompt-cache(?=\s|[,=]|$)') {
    $engineArgs += @('--prompt-cache', "$PromptCache")
}
if ($PSBoundParameters.ContainsKey('CheckpointPoolMiB')) {
    if ($helpText -cmatch '(?<!\S)--checkpoint-pool-mib(?=\s|[,=]|$)') {
        $engineArgs += @('--checkpoint-pool-mib', "$CheckpointPoolMiB")
    } else {
        Write-Warning "Option --checkpoint-pool-mib absente de $engine : ignoree."
    }
}
if ($ConversationCacheMiB -gt 0 -and $helpText -cmatch '(?<!\S)--conversation-cache-mib(?=\s|[,=]|$)') {
    $engineArgs += @(
        '--conversation-cache-mib', "$ConversationCacheMiB",
        '--conversation-cache-slots', "$ConversationCacheSlots",
        '--conversation-cache-min-free-mib', "$ConversationCacheMinFreeMiB"
    )
}
if ($ConversationCacheDiskMiB -gt 0 -and $helpText -cmatch '(?<!\S)--conversation-cache-disk-mib(?=\s|[,=]|$)') {
    $engineArgs += @('--conversation-cache-disk-mib', "$ConversationCacheDiskMiB")
}
if ($RelaxedDrafting -gt 0.0 -and $helpText -cmatch '(?<!\S)--relaxed-drafting(?=\s|[,=]|$)') {
    $engineArgs += @('--relaxed-drafting', "$RelaxedDrafting")
}
if ($ProfileTiming) { $engineArgs += '--profile' }
if ($EmbeddingGpu) {
    if ($helpText -cmatch '(?<!\S)--embedding-gpu(?=\s|[,=]|$)') {
        $engineArgs += '--embedding-gpu'
    } else {
        Write-Warning "Option --embedding-gpu absente de $engine (specifique Emerald qwen35) : ignoree."
    }
}
if ($ReleaseVramCommit) {
    $engineArgs += Get-EngineOption '--release-vram-commit' -Required:($PSBoundParameters.ContainsKey('ReleaseVramCommit'))
}
if ($PinPCores) {
    $engineArgs += Get-EngineOption '--pin-pcores' -Required:($PSBoundParameters.ContainsKey('PinPCores'))
}
if ($VisionFp8) {
    $engineArgs += Get-EngineOption '--vision-fp8' -Required
}
$reasoningBudgetDisplay = if ($ReasoningBudgetTokens -lt 0) {
    'auto'
} elseif ($helpText -cmatch '(?m)^\s*--reasoning-budget-tokens(?=\s|[,=]|$)') {
    "$ReasoningBudgetTokens"
} else {
    'engine-default'
}
if ($NoCapture) { $engineArgs += '--no-capture' }
if ($Vision) {
    $engineArgs += @('--vision', 'dynamic')
}
if ($ScriptFilter -ne 'off') {
    if ($helpText -cmatch '(?<!\S)--script-filter(?=\s|[,=]|$)') {
        $engineArgs += @('--script-filter', $ScriptFilter)
    } else {
        Write-Warning "Option --script-filter absente de $engine : ignoree."
    }
}

$serverArgs = @('-m', 'serve.server', '--model', $Model, '--engine-bin', $engine,
                '--host', '127.0.0.1', '--port', "$Port") + $engineArgs
if ($RefusalGuard) { $serverArgs += '--refusal-guard' }

Write-Host ("starting basalt {0} on :{1} ctx={2} kv={3} drafter={4} spec={5} max-running={6} ram-reserve={7}MiB prefill={8} ple={9} pcache={10} conv-cache={11}MiB disk-cache={12}MiB rbudget={13} relaxed={14} vision={15} exp={16} profile={17}" -f `
    $Server, $Port, $Context, $Kv, $Drafter, $Spec, $MaxRunning, $RamReserveMiB, $PrefillChunk, $(if ($resolvedPleIo) { $resolvedPleIo } else { $PleIo }), $PromptCache, $ConversationCacheMiB, $ConversationCacheDiskMiB, $reasoningBudgetDisplay, $RelaxedDrafting, $(if ($Vision) { 'on' } else { 'off' }), $(if ($Exp) { $Exp } else { 'none' }), $(if ($Profile) { $Profile } else { 'custom' }))
$env:PYTHONPATH = "$Server;$Server/tools;$env:PYTHONPATH"
Push-Location $Server
try {
    & $python @serverArgs
} finally {
    Pop-Location
}
exit $LASTEXITCODE
