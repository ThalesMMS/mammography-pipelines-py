# Release checklist

Mammography Pipelines is research software. Use a GitHub prerelease for
`1.1.0a1`. Its tag is `v1.1.0a1`. Update the version in `pyproject.toml`,
`CITATION.cff`, installation examples and the changelog together for future releases.

## Prepare a candidate

- Review the proposed commit, including example inputs and its Git history
  if the repository is becoming public. Never include private datasets,
  patient identifiers, experiment caches or weights without redistribution rights.
- Describe user-visible changes, known limitations and the exact scope of validation
  in `CHANGELOG.md`. Specify Python, platform and any GPU requirements.
- Build from a clean checkout. Inspect the source archive and wheel, including
  the YAML presets. Keep the build directory free of older releases.

```bash
uv lock --check
uv build --no-sources
```

The [workflow](https://github.com/ThalesMMS/mammography-pipelines-py/blob/main/.github/workflows/release.yml) runs on pull requests, pushes to
`main` and manual dispatch. Download the `python-distributions` artifact to
review the source archive, wheel and `SHA256SUMS.txt` before publishing.
GitHub also creates repository archives from the tag. These contain the tracked
tree and differ from the Python source distribution.

## Validate before a stable release

1. Build both distributions and install the wheel into a fresh virtual environment.
   From outside the checkout, run `mammography --help` and
   `mammography --dry-run train-density --dataset archive`.
2. Run the relevant [tests](TESTING.md) and exercise each advertised workflow
   with suitable non-sensitive inputs. Record failures and skips.
3. Document the supported environments, hardware and limitations. Retain the
   research-only scope. Use a prerelease while validation remains incomplete.

## Publish on GitHub

1. Select the reviewed commit and matching tag. Mark alpha, beta and release
   candidate versions as prereleases. Review the generated notes and add the
   installation instructions and validation summary.
2. Publish the release. The workflow checks the release version, builds from
   the tag and attaches the Python distributions and checksums. Only the
   attachment job has write access. The workflow does not publish to PyPI.
3. Download all three assets into a clean folder. Use `sha256sum -c SHA256SUMS.txt`
   on Linux or compare `Get-FileHash -Algorithm SHA256 *.whl,*.tar.gz` with
   `SHA256SUMS.txt` in PowerShell. Confirm that the downloaded wheel installs.
