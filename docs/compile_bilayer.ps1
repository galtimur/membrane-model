$ErrorActionPreference = 'Stop'

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$source = Join-Path $scriptDir 'bilayer_numerical_scheme.tex'
$xelatex = (Get-Command xelatex -ErrorAction Stop).Source

Push-Location $scriptDir
try {
    $arguments = @(
        '-interaction=nonstopmode'
        '-halt-on-error'
        '-file-line-error'
        '-synctex=1'
        (Split-Path -Leaf $source)
    )

    # Two passes resolve labels and equation references.
    & $xelatex @arguments
    if ($LASTEXITCODE -ne 0) { throw "xelatex failed with exit code $LASTEXITCODE" }

    & $xelatex @arguments
    if ($LASTEXITCODE -ne 0) { throw "xelatex failed with exit code $LASTEXITCODE" }

    Write-Host "Built: $([IO.Path]::ChangeExtension($source, '.pdf'))"
}
finally {
    Pop-Location
}
