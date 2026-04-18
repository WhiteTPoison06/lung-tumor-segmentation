$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPythonw = Join-Path $projectRoot ".venv\Scripts\pythonw.exe"
$cudaPath = [Environment]::GetEnvironmentVariable("CUDA_PATH", "Machine")

if (-not (Test-Path $venvPythonw)) {
    Write-Error "pythonw.exe was not found in the project virtual environment."
    exit 1
}

if ($cudaPath) {
    $cudaBin = Join-Path $cudaPath "bin"
    foreach ($entry in @($cudaPath, $cudaBin)) {
        if ($entry -and (($env:Path -split ";") -notcontains $entry)) {
            $env:Path = "$entry;$env:Path"
        }
    }
    $env:CUDA_PATH = $cudaPath
}

$env:DISABLE_TRAINING_GUI = "1"
$env:RESUME_TRAINING = "1"
$env:TRAIN_EPOCHS = "10"
$env:VOXEL_SPACING = "1.5,1.5,1.5"
$env:PYTHONUNBUFFERED = "1"

Start-Process -FilePath $venvPythonw -ArgumentList "major_runner.py" -WorkingDirectory $projectRoot -WindowStyle Hidden | Out-Null

Write-Host "Background training launched." -ForegroundColor Green
Write-Host "Log: $projectRoot\\train.log"
