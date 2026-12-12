param([string]$Repo=(Get-Location).Path,[string]$Out="$env:LOCALAPPDATA\HydrogenBrush\synthetic\win1",[int]$Count=10,[int]$Start=0)
$ErrorActionPreference='Stop'
$Python=(Get-Command python -ErrorAction Stop).Source
New-Item -ItemType Directory -Force -Path $Out|Out-Null
Push-Location $Repo
try { & $Python -m training.synthetic.generate --out $Out --count $Count --start $Start --size 64 --seed 260612; if($LASTEXITCODE){throw "generator exited $LASTEXITCODE"}; & $Python -m training.synthetic.validate $Out; if($LASTEXITCODE){throw "validation failed"} } finally { Pop-Location }
