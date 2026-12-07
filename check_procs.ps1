$processes = Get-Process | Where-Object ProcessName -like "*python*"
if ($processes) {
    $processes | Format-Table Id, ProcessName, StartTime -AutoSize
} else {
    Write-Output "No python processes running"
}
