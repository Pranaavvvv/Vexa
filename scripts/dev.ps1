# Run a command inside the Vexa dev container (D001). PowerShell equivalent of dev.sh.
#   .\scripts\dev.ps1                         interactive shell
#   .\scripts\dev.ps1 scripts/check.sh        quality gate
$root = Resolve-Path (Join-Path $PSScriptRoot '..')
docker image inspect vexa-dev *> $null
if ($LASTEXITCODE -ne 0) {
    docker build -t vexa-dev -f (Join-Path $root 'docker/dev.Dockerfile') (Join-Path $root 'docker')
}
$cmd = if ($args.Count -gt 0) { $args } else { @('bash') }
docker run --rm -it `
  -v "${root}:/work" `
  -v vexa-target:/work/target `
  -v vexa-cargo-registry:/usr/local/cargo/registry `
  -w /work vexa-dev @cmd
