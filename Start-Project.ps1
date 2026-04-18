$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvActivate = Join-Path $projectRoot ".venv\Scripts\Activate.ps1"
$pythonExe = Join-Path $projectRoot ".venv\Scripts\python.exe"
$cudaPath = [Environment]::GetEnvironmentVariable("CUDA_PATH", "Machine")

if (-not (Test-Path $venvActivate)) {
    Write-Error "Project virtual environment was not found at $venvActivate"
    exit 1
}

if ($cudaPath) {
    $cudaBin = Join-Path $cudaPath "bin"
    $pathParts = $env:Path -split ";"
    foreach ($entry in @($cudaPath, $cudaBin)) {
        if ($entry -and ($pathParts -notcontains $entry)) {
            $env:Path = "$entry;$env:Path"
        }
    }
    $env:CUDA_PATH = $cudaPath
}

. $venvActivate

Write-Host "Project environment activated." -ForegroundColor Green
& $pythonExe --version
& $pythonExe -c "import torch; print('Torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
