# Package Publication Channels

Audience: Switchyard maintainers deciding which release path to use.

Prerequisites: Know whether the artifact is intended for public PyPI or internal NVIDIA
Artifactory. If the artifact is internal, do not use GitHub release infrastructure.

Switchyard has two package publication channels. Keep them separate:

| Channel | Tag namespace | CI owner | Destination | Runbook |
|---|---|---|---|---|
| Public | `vX.Y.Z` | GitHub Actions | Public PyPI and GitHub Release | [Public Package Release](public_package_release.md) |
| Internal | `internal/vX.Y.Z[-alpha.N|-beta.N|-rc.N]` | GitLab mirror | Internal Artifactory | [Internal Package Release](internal_package_release.md) |

Internal releases are the normal path for private validation candidates. They must not create
GitHub Releases, publish to public PyPI, or expose Artifactory credentials to GitHub.

## Which Path To Use

Use the internal path when the package is for NVIDIA-internal testing, release candidates, nightly
validation, or anything that should stay behind VPN and Artifactory credentials.

Use the public path only when the package is ready for public PyPI and a public GitHub Release.

## Current Internal Status

As of June 2, 2026, the internal Python release flow has been validated end to end through GitLab
pipeline `53446185` on tag `internal/v0.1.1-alpha.2026060208`. The verified Artifactory package
version was `0.1.1a2026060208`.

The next operational step is not another ad hoc test tag. The next step is to merge PR #148, wait
for the GitLab mirror to sync `main`, then create a fresh protected `internal/v*` tag for the real
internal candidate. Follow [Internal Package Release](internal_package_release.md).

## Staleness Risks

This index changes when release ownership, tag namespaces, or publication destinations change.
Current pipeline IDs and test package versions are intentionally date-bound; update this section
after the next release process change.
