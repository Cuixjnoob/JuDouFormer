# GitHub Publishing Checklist

## Repository Contents

Commit these files/directories:

```text
.github/
configs/
data/sample/
docs/
judou/
models/
release/
reports/
scripts/
tests/
.gitignore
AUTODL_RUN_COMMANDS.md
CHANGELOG.md
MODEL_CARD.md
README.md
package_for_autodl.sh
requirements.txt
run_smoke.ps1
run_smoke.sh
```

Do not commit:

```text
results/
outputs/
logs/
*.pt
*.tar.gz
*.zip
__pycache__/
.pytest_cache/
```

## Release Asset

Upload the checkpoint from AutoDL:

```text
/root/autodl-tmp/judou_leximemory_scrf/release/v0.1.0/tinyjudou-leximemory-scrf-v0.1.0.pt
```

Verify:

```bash
cd /root/autodl-tmp/judou_leximemory_scrf/release/v0.1.0
sha256sum -c tinyjudou-leximemory-scrf-v0.1.0.pt.sha256
```

## Git Commands

Run these after choosing the final GitHub repository:

```bash
git init
git add .
git status --short
git commit -m "Prepare TinyJudou LexiMemory-SCRF v0.1.0"
git branch -M main
git remote add origin <github-repo-url>
git push -u origin main
git tag v0.1.0
git push origin v0.1.0
```

Then create a GitHub Release for `v0.1.0`, paste
`release/GITHUB_RELEASE_BODY_v0.1.0.md`, and attach:

```text
tinyjudou-leximemory-scrf-v0.1.0.pt
tinyjudou-leximemory-scrf-v0.1.0.pt.sha256
checkpoint_manifest.json
```

## Before Public Release

- Choose and add a `LICENSE` file.
- Decide whether training/evaluation datasets are private or separately
  published.
- Confirm that model weights are allowed to be published.
