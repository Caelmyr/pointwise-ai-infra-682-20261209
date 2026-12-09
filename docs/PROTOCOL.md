# Terminal operations

Use UTF-8 JSON Lines, objects only. Every response returns `ok`; a failed request returns an `error` and the terminal continues. Keys start with an ASCII letter and contain up to 40 letters, digits, underscores and hyphens. Scores, weights, margins and input feature values use exact signed JSON integers or rational strings. Responses use canonical reduced fraction strings. The program can hold 16 sites, 64 probes and 64 references per site, 32 training proposals per site, and 128 observations in a round. Request frames are limited to 128 KiB.

All operations except `list` include `site`.

| Operation | Other request fields | Result |
|---|---|---|
| `open` | `weights`, two exact numbers | Site at version 0. Same original weights replay; conflicting weights are refused. |
| `close` | None | Release site and its sessions. |
| `list` | None | Open site keys in order. |
| `add` | `side` (`probe` or `target`), `record` with `id`, two `features` | Add actual device or replay unchanged data. |
| `train` | `ticket`, `rows`, `capacity`, `margin`, `rate` | Train using the current version. Rows have `id`, `origin`, `probe`, `target`. Capacity 1–128. Rate is positive up to one. Mean loss, gradient, actual work counts and two tuning alternatives are returned. |
| `training` | `ticket` | Historical training receipt. |
| `training-witness` | `ticket`, optional list of `rows` | Original known matches and each original positive score. |
| `deploy` | `ticket`, `cases`, optional `required` and `allow` | Cases each have `id`, `probe`, `target`. Require specific case IDs or limit available axes when specified. Select one allowed tuning that qualifies all required cases and the largest nonzero total. Ties may select either. A held request can be repeated. |
| `read` | `ticket` | Actual installed version and all case measurements, as originally adopted. |
| `table` | `ticket`, optional `accepted_only` | CSV of actual adoption. |
| `search` | `side`, `device` | Search from the actual specified probe or reference using current weights. |
| `pair` | `probe`, `target` | Opposite live searches and whether these devices actually select each other. |
| `batch-search` | `lookups`, each with `id`, `side`, `device` | Up to 64 actual live searches in the requested order. |
| `state` | None | Current weights, site version and ledgers. |
| `registry` | Optional inclusive `start` and exclusive `stop` version | Actual adoption chronology. |

Use `--archive FILE` for a portable local append journal. It resumes only verified history and keeps the exact original proposal, installed versions and prior reads. A successful reply acknowledges the recorded command. Rejected operations and reads never extend the archive. A torn or invalid archive cannot accept work.
