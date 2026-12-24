# Set ASRUF_SERVER to user@host on your own computer. Never commit it.
param([Parameter(Mandatory)][long]$RunId, [string]$Server = $env:ASRUF_SERVER)
$ErrorActionPreference = "Stop"
if (-not $Server) { throw "Set the ASRUF_SERVER environment variable to user@host." }
$run = gh run view $RunId --repo Fikresilase/ASRuf --json headSha,headBranch,conclusion,event,workflowName | ConvertFrom-Json
if ($run.conclusion -ne "success" -or $run.event -ne "push" -or $run.headBranch -ne "main" -or $run.workflowName -ne "ASRuf" -or $run.headSha -ne (git rev-parse HEAD)) {
    throw "Expected a successful ASRuf main push matching this checkout."
}
$folder = New-Item -ItemType Directory -Path (Join-Path $env:TEMP "asruf-$RunId-$(New-Guid)")
gh run download $RunId --repo Fikresilase/ASRuf --name spark --dir $folder.FullName
if ($LASTEXITCODE) { throw "Artifact download failed" }
$archive = Join-Path $folder.FullName "spark.tar"
scp $archive "${Server}:asruf/release-$RunId.tar"
if ($LASTEXITCODE) { throw "Transfer failed" }
ssh $Server "cd ~/asruf && test -f .env && tar xf release-$RunId.tar && docker compose build api model-init && docker compose up -d --no-build --wait && docker compose restart gateway"
if ($LASTEXITCODE) { throw "Spark deployment failed" }
