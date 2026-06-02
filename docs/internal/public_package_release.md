# Public Package Release Runbook

Audience: Switchyard maintainers publishing public packages.

Prerequisites: The release is approved for public PyPI and a public GitHub Release. Internal-only
validation candidates do not use this runbook.

Public package publication is owned by GitHub Actions. Use root `v*` tags only when the artifact is
intended to be public.

## Release Path

```bash
git tag vX.Y.Z <sha>
git push origin vX.Y.Z
```

The GitHub workflow `.github/workflows/publish.yml` then:

1. Runs lint and tests.
2. Builds the Python distribution.
3. Publishes to public PyPI.
4. Creates a public GitHub Release with `dist/*`.

## Guardrails

- Do not use root `v*` tags for internal candidates.
- Do not put Artifactory credentials in GitHub.
- Do not create a public GitHub Release for internal Artifactory artifacts.
- Keep the public release tag protected in GitHub.

## Relation To Internal Releases

Internal releases use protected GitLab-only `internal/v*` tags and publish to Artifactory. Follow
[Internal Package Release](internal_package_release.md) for that path.

## Staleness Risks

Update this runbook when `.github/workflows/publish.yml`, public PyPI ownership, or public release
tag rules change.
