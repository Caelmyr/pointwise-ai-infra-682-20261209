# Twin Match design

AI Infra 与底层算法

## 功能模块

| ID | Responsibility | Contract | Core | Tests |
|---|---|---|---|---|
| M1 | Measured observations | Exact input formats, keys and legal training rounds | `twinmatch/observations/models.py` `twinmatch/observations/encoding.py` | `tests/test_observations.py` |
| M2 | Numerical training | Initial weights, exact paired adjustment and witness | `twinmatch/training/kernel.py` `twinmatch/training/evidence.py` | `tests/test_training.py` |
| M3 | Actual installed model | Actual lookup, one installed model and its readings | `twinmatch/deployment/site.py` `twinmatch/deployment/catalog.py` `twinmatch/deployment/inspection.py` | `tests/test_deployment.py` |
| M4 | Live sites and history | NDJSON, isolation, committed history upon reopen | `twinmatch/session/terminal.py` `twinmatch/session/archive.py` | `tests/test_session.py` |

## 回归边界

| ID | User-visible boundary | Production location | Tests |
|---|---|---|---|
| TRAP-09 | Wide exact fractions survive historical decimal readback. | `twinmatch/observations/encoding.py` | `tests/test_observations.py` |
| TRAP-14 | Held release leaves live site and both allowed options unspent. | `twinmatch/deployment/site.py` | `tests/test_deployment.py` |
| TRAP-57 | A stale training proposal cannot overwrite a newer actual setting. | `twinmatch/deployment/site.py` | `tests/test_deployment.py` |
| TRAP-60 | Cold load retains committed adoption and supports the next operation. | `twinmatch/session/archive.py` | `tests/test_session.py` |
