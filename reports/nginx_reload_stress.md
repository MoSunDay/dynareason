# DynaReason v2 ORLM `nginx reload` Stress Report (16 Streams × 200 Ops)

- **All Gates Passed**: `True` | **Wall Time**: `18.33s` | **Concurrency**: `16` mixed streams

| Dimension | Metric | Measured Value | Target / Red Line |
| --- | --- | ---: | --- |
| Data Plane | Total / OK Requests | `99 / 99` | `100% OK` |
| Data Plane | HTTP 5xx / SSE Truncated | `0 / 0` | `0 / 0` |
| Data Plane | Request Latency P50 / P99 | `504.1 ms / 1201.8 ms` | Continuous serving |
| Control Plane | Full / Inc / Fault-Blocked / Rollback | `20 / 130 / 30 / 20` | `20 / 130 / 30 / 20` |
| Control Plane | `.dkwp` Switch P50 / P99 | `0.0000 ms / 0.0010 ms` | `P99 < 5.0 ms` |
| Control Plane | Rollback P50 / P99 | `0.0000 ms / 0.0010 ms` | `P99 < 5.0 ms` |
| CoW Efficiency | Mean CoW Shard Reuse | `93.73%` | `>= 90%` |
| Memory & Drain | VRAM Baseline / Peak / After / Drift | `4089 / 4181 / 3941 / -148 MiB` | `Drift <= 32 MiB` |
| Consistency | Rollback Output Consistency | `100.0%` | `100.0%` |
