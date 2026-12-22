# Control the batch loop. All forward, gradient and update calculations live in Excel.
param([Parameter(Mandatory=$true)][string]$RunDir)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
# Read little-endian float64 matrices in one block each.
$spec = Get-Content -LiteralPath (Join-Path $RunDir 'job.json') -Raw | ConvertFrom-Json
$h = [int]$spec.hidden
$n = [int]$spec.batch
$p = [int]$spec.width
$inputCount = [int]$spec.inputs
$outputCount = [int]$spec.outputs
# One output row for the sigmoid detector, one per class for a softmax readout.
$classes = 1
if ($spec.PSObject.Properties.Name -contains 'classes') { $classes = [int]$spec.classes }
function Read-Block([IO.BinaryReader]$stream, [int]$rows, [int]$cols) {
    $size = $rows * $cols * 8
    $bytes = $stream.ReadBytes($size)
    if ($bytes.Length -ne $size) { throw "Truncated training data" }
    $matrix = [double[,]]::new($rows, $cols)
    [Buffer]::BlockCopy($bytes, 0, $matrix, 0, $size)
    return ,$matrix
}

# Only the bundled template is opened, never a workbook from the corpus.
$excel = New-Object -ComObject Excel.Application
$book = $null
$stream = $null
try {
    $excel.Visible = $false
    $excel.DisplayAlerts = $false
    $excel.EnableEvents = $false
    $excel.AutomationSecurity = 3
    $excel.ScreenUpdating = $false
    $book = $excel.Workbooks.Open((Join-Path $PSScriptRoot $spec.template),0,$true)
    $excel.Calculation = -4135
    $stats = $book.Worksheets.Item('Training')
    $batch = $book.Worksheets.Item('Batch').Range('B5').Resize($n,($inputCount+2))
    $w = $book.Worksheets.Item('Weights')
    $next = $book.Worksheets.Item('Next')
    $inputWeights = $w.Range('B5').Resize($h,($p+1))
    $outputWeights = $w.Range('B'+($h+8)).Resize($classes,($outputCount+1))
    $inputNext = $next.Range('B5').Resize($h,($p+1))
    $outputNext = $next.Range('B'+($h+8)).Resize($classes,($outputCount+1))
    $loss = $book.Worksheets.Item('Gradients').Range('B1')
    $stream = [IO.BinaryReader]::new([IO.File]::OpenRead((Join-Path $RunDir 'numeric.bin')))
    $inputWeights.Value2 = Read-Block $stream $h ($p+1)
    $outputWeights.Value2 = Read-Block $stream $classes ($outputCount+1)
    $stats.Range('D6').Value2 = [double]$spec.rate
    $chunks = @{}
    for ($i=0; $i -lt $spec.chunks; $i++) {
        $chunks[$i] = Read-Block $stream $n ($inputCount+2)
    }
    $batch.Value2 = $chunks[0]
    $excel.CalculateFullRebuild()
    if ($stats.Range('H6').Value2 -ne ($h*($p+1)+$classes*($outputCount+1))) {throw 'Template shape mismatch'}
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $updates = 0
    for ($epoch=0; $epoch -lt $spec.epochs; $epoch++) {
        $total = 0.0
        foreach ($i in $spec.order[$epoch]) {
            $batch.Value2 = $chunks[[int]$i]
            $excel.Calculate()
            $value = $loss.Value2
            if ($value -isnot [double] -or $value -lt 0) {throw 'Invalid loss in Gradients!B1'}
            $total += $value
            # Snapshot both blocks BEFORE changing either side of the network.
            $a = $inputNext.Value2
            $b = $outputNext.Value2
            $inputWeights.Value2 = $a
            $outputWeights.Value2 = $b
            $updates++
        }
        $row = 11+$epoch
        $stats.Range("B$row").Value2 = [double]($epoch+1)
        $stats.Range("C$row").Value2 = [double]($total/$spec.chunks)
        $stats.Range("D$row").Value2 = [double]$updates
        $stats.Range("E$row").Value2 = [double]$timer.Elapsed.TotalSeconds
    }
    $excel.Calculation = -4105
    $excel.CalculateFullRebuild()
    $book.SaveAs((Join-Path $RunDir 'Miscell.xlsx'),51)
} finally {
    if ($null -ne $stream) { $stream.Dispose() }
    try { if ($null -ne $book) { $book.Close($false) } }
    finally {
        $excel.Quit()
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($excel)
    }
}
