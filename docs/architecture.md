# Architecture

```
       +---------------+
       | configs/*.yaml|
       +-------+-------+
               |
               v
       +-------+-------+        +------------------+
       |   RunConfig   | -----> | adapter registry |
       +-------+-------+        +--------+---------+
               |                         |
               v                         v
       +-------+-------+         +-------+--------+
       |     runner    | <-----> |  BaseAdapter   |
       +-------+-------+         +-------+--------+
               |                         |
               |             +-----------+-----------+
               |             | encodec / dac / mimi  |
               |             | wavtokenizer / ...    |
               |             +-----------------------+
               v
       +-------+-------+         +-------+--------+
       |    metrics    |  <--->  | reconstruction |
       |               |         | perceptual     |
       |               |         | codebook       |
       +-------+-------+         +----------------+
               |
               v
       +-------+-------+
       |    report     |  -->  summary.md + raw.json
       +---------------+
```

## Adding a new adapter

1. Subclass `BaseAdapter` in a new module under `src/sta/adapters/`.
2. Implement `encode`, `decode`, and `info`.
3. Register it in `sta.cli.ADAPTER_REGISTRY` or just import it in the yaml.

## Adding a new metric

Metrics are plain functions `(ref, recon) -> float`. Register them in the
metrics dict passed to `run()`. `nan` means "the metric declined to answer
for this sample" and will be filtered out of the aggregate.
