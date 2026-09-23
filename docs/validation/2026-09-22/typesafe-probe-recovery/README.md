# Corrected judged run: startup transport failure

The Drive status for the corrected `484b37b` full profile records a failure at
2026-09-23 00:13:46 UTC, before any checkpoint observations or result reports:
`HTTPError: HTTP Error 403: Forbidden`. Its mirrored log is empty. The source-bound
profiles continue independently.

`run_heldout` probes hosted model identity through `_live_typesafe_model` before
creating its manifest. That helper used `urllib`; the actual judgment provider
uses `httpx`. A local replay with the same model, payload, endpoint, and credential
produced:

| Client | Result |
| --- | --- |
| urllib | HTTP 403, response body `error code: 1010` |
| httpx | HTTP 200, reported model `jev-1.13.0` |

This isolates a client-dependent rejection in the local reproduction. The Colab
status did not retain its response body, so an identical upstream rule there is
an inference pending the repaired run. The successful local request establishes
that the local credential works; it does not inspect the Colab secret.

The repair uses `httpx` for model discovery and preserves HTTP failure handling,
the request's judgment semantics, and the reported-version provenance check.
The replacement bundle must bind the new commit and retain the old failed bundle
as evidence. No existing observation is reused under changed source identity.
The source-bound runners and their source bundles remain unchanged.

Verification: the repaired helper returned `jev-1.13.0` through the live API.
The focused probe, generation-setting, and Colab-runner tests passed: 36 tests
with `MNEMOS_AUTO_START=0` and `--basetemp=/tmp/mnemos-pytest-typesafe-probe`.
