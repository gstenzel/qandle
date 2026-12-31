# Benchmarking Qandle and PennyLane

`qandle-benchmark` runs a reproducible parameter grid and stores every attempt in a
SQLite database. Each framework/configuration gets a fresh worker process. The
controller imports neither quantum framework, runs only one case at a time, and
continues after an individual worker runs out of memory, times out, or crashes.

Install the optional benchmark dependencies in the controller environment:

```bash
python -m pip install -e '.[benchmark]'
```

Use the PyTorch build appropriate for the machine. Optional PennyLane plugins,
including `lightning.gpu`, must be installed in the corresponding worker environment.
`python -m qandle_benchmarks` is equivalent to the `qandle-benchmark` command.

## Start with a small run

```bash
qandle-benchmark run \
  --database benchmark-results/small.sqlite \
  --qubits 2 4 --batch-sizes 1 4 --depths 1 2 \
  --devices cpu --dtypes float64 \
  --modes forward forward_backward \
  --warmup 1 --repeats 5 --threads 1
```

The default framework selection is `qandle pennylane`. Each case records its
configuration, source and package versions, hardware, timing samples, memory
measurements, output/gradient checksums, and terminal status. The command prints
the run ID and database location.

`--dry-run` prints the resolved manifest and resource limits without creating a
database or starting workers. Use it before a large Cartesian sweep:

```bash
qandle-benchmark run \
  --qubits 4 8 12 16 --batch-sizes 1 32 256 --depths 1 4 8 \
  --reuploads 1 3 --devices cpu cuda:0 --dtypes float64 \
  --modes forward forward_backward \
  --qandle-execution eager compiled \
  --timeout 180 --max-rss-gib 8 --dry-run
```

Remove `--dry-run` to execute the sweep. The timeout covers the entire worker,
including framework imports, model setup, compilation, warmup, and measurements.
The grid expands Qandle execution modes and PennyLane plugins independently;
requesting eager and compiled Qandle does not duplicate PennyLane cases.

### Sweep dimensions

| Option | Meaning |
| --- | --- |
| `--qubits` | Register sizes |
| `--batch-sizes` | Number of classical examples per call |
| `--depths` | Strongly entangling layers per encoding/ansatz block |
| `--reuploads` | Encoding/ansatz repetitions with independent weights |
| `--devices` | `cpu`, `cuda:0`, `cuda:1`, and so on |
| `--dtypes` | Input and raw-parameter precision: `float32` and/or `float64` |
| `--modes` | Inference forward calls and/or forward plus backward |
| `--qandle-execution` | Eager and/or default-Inductor compiled Qandle |
| `--pennylane-devices` | `default.qubit`, `lightning.qubit`, and/or `lightning.gpu` |

`--threads`, `--seed`, `--remapping`, `--warmup`, and `--repeats` set the common
policy for a sweep. Run separate sweeps to compare thread counts or remapping
policies. Defaults are one CPU thread, seed 42, `tanh` remapping, two warmup calls,
and five measured calls. The benchmark defaults to float64 inputs/weights so the
default Qandle and PennyLane comparison uses matching complex128 state precision;
Qandle's model API still defaults to float32. Leading dimensions, circuit architecture, differentiation,
and batching choices are retained in each case rather than inferred from a filename.

## Independent execution and matching workloads

Qandle and PennyLane are loaded in separate processes, even when both use the same
Python installation. You can also use separate Python environments:

```bash
qandle-benchmark run \
  --database benchmark-results/comparison.sqlite \
  --qandle-python /path/to/qandle-env/bin/python \
  --pennylane-python /path/to/pennylane-env/bin/python \
  --qubits 4 8 --batch-sizes 1 32 --depths 1 4 --devices cpu
```

The selected interpreter must contain that framework and its dependencies. The
benchmark worker script comes from the current Qandle checkout. Its Qandle branch
imports Qandle, and its PennyLane branch imports PennyLane; it does not load both
simulators into the same worker. Actual imported framework versions and source
paths are stored alongside installed-distribution versions.

For completely separate sessions, use `--frameworks qandle` or
`--frameworks pennylane`. Keep the workload dimensions, seed, remapping, timing
policy, and resource limits consistent across sessions.

The canonical circuit is Y-angle embedding, a strongly entangling ansatz, and one
local Z expectation per wire. Reuploading repeats that pair on the same continuing
state with independent trainable weights. Both implementations generate inputs
and raw weights using the same seeded CPU `torch.Generator`, then move them to the
selected device. Raw weights use uniform initialization in `[-0.1, 0.1)`; the
default physical angles are `pi * tanh(raw)`. `--remapping none` disables the map.
The PennyLane circuit and remapping are defined independently of Qandle's gates.

### Precision and backend comparisons

Inspect `environment.simulation_dtype` and `environment.output_dtype` as well as
`config.dtype`. With the tested `default.qubit` path, PennyLane uses complex128
state evolution even when its input/parameter dtype is float32. Qandle uses
complex64 for float32 inputs/weights. Therefore **`--dtypes float64` is the benchmark
default for a comparison with matching state-vector precision**. Use explicit
`--dtypes float32 float64` to explore both production precision settings. Lightning
devices receive an explicit complex64/complex128 setting matching the requested
input dtype. The recorded precision fields make these differences visible in
exports instead of hiding them behind one requested dtype label.

The automatic PennyLane policies are:

| Device | Differentiation | Batch method | Execution device |
| --- | --- | --- | --- |
| `default.qubit` | Backpropagation | Native broadcast | CPU or supported CUDA path |
| `lightning.qubit` | Adjoint | Explicit row loop | CPU |
| `lightning.gpu` | Adjoint | Explicit row loop | CUDA |

`--pennylane-diff-method` and `--pennylane-batch-method` can override those defaults.
Unsupported combinations are recorded as `skipped`, with the reason. A missing
GPU or plugin is also a skip; the runner never substitutes CPU execution for a
requested GPU case. `cuda:N` is interpreted within the caller's visible CUDA
devices, and the worker is restricted to that selected device.

Native batching and an explicit loop answer different throughput questions.
Likewise, autograd and adjoint differentiation have different memory behavior.
Compare and label these configurations explicitly. These benchmark controls do
not add backend-specific parameters to Qandle's public model API.

## What is timed

Each worker separates these phases:

1. `import_s`: selected framework imports and Torch thread/device initialization.
2. `setup_s`: seeded inputs/weights, model creation, and initial checksums.
3. `first_call_s`: first complete forward or forward/backward invocation. For
   compiled Qandle this includes lazy compilation and execution; it is **not a
   measurement of compiler time alone**.
4. `warmup_samples_s` / `warmup_s`: additional warmup calls, excluded from the
   steady-state statistics.
5. `samples_s`: every measured steady-state invocation, plus median, mean,
   standard deviation, p10, p90, min, max, and examples per second.

GPU timers synchronize before and after each sample. Wall-clock timings include
Python/framework dispatch and device work. `forward` executes under
`torch.no_grad()`. `forward_backward` includes clearing input/parameter gradients,
the forward call, `output.square().mean()`, and backward propagation into both
inputs and raw weights. It does not update an optimizer.

Compiled cases use `torch.compile(..., fullgraph=True)` with default Inductor and
fresh per-attempt Inductor/Triton disk-cache directories. Those temporary caches
are removed afterward. Cold first-call cost and steady-state timing remain separate;
a successful graph capture does not imply a measured speedup.

## Memory limits and failed workers

The controller commits an attempt before launching its process and commits its
terminal result before proceeding. It monitors aggregate worker/process-tree host
RSS and kills the worker tree when the configured budget or deadline is exceeded.
The default RSS budget is the smaller of 8 GiB and half the available host/cgroup
memory. An explicit `--max-rss-gib` overrides it. On resume, automatic budgets are
rechecked and may shrink; explicit budgets remain unchanged. Actual per-invocation
limits are saved in each attempt's `result.resource_limits`.

Memory lower bounds reject cases whose minimum required tensors already exceed
the host budget. CUDA cases also check their minimum state-vector allocation
against free device memory before allocating it. These are lower bounds: gates,
autograd, compilation, and simulator workspaces may require much more memory.
RSS monitoring is sampled and is not an operating-system hard allocation limit.
An abrupt system OOM can still terminate a controller, which is why durable
per-attempt results and restart support are part of the design.

Linux workers use a parent-death signal; other POSIX workers monitor their
controller to clean up their isolated process group if the controller disappears.
This supplements normal timeout/interruption cleanup. Host-wide failures and
platforms without those operating-system mechanisms still require restart from
the saved database; process cleanup cannot make the whole machine immune to OOM.

| Status | Meaning |
| --- | --- |
| `ok` | Measurements completed |
| `skipped` | Unsupported/unavailable configuration or a preflight memory bound |
| `oom` | Worker reported an allocation failure |
| `memory_limit` | Controller observed RSS above the host budget |
| `timeout` | Worker exceeded its complete-case deadline |
| `killed` | Worker terminated by a signal; SIGKILL is marked possible OOM, not confirmed OOM |
| `error` | Worker/setup/result failure with diagnostic details |
| `interrupted` | User interruption or an unfinished attempt recovered on resume |

Standard output and standard error are retained as a bounded log tail for each
attempt. Artifacts live next to the database under
`<database filename>.artifacts/<run>/<case>/<attempt>/`; stored log paths are
relative to the database directory. Completed samples are not kept only in a
controller's memory.

### Memory fields have different scopes

- `peak_process_tree_rss_bytes` is the controller's sampled sum of worker and
  descendant RSS. Shared pages can be counted in more than one process.
- `metrics.worker_peak_rss_bytes` is the worker's own lifetime high-water RSS
  when the platform provides it.
- `metrics.peak_torch_gpu_allocated_bytes` and
  `metrics.peak_torch_gpu_reserved_bytes` describe the Torch allocator during
  steady-state calls. Corresponding `initial_peak_torch_*` fields cover the
  first call and warmup.
- `metrics.peak_native_gpu_allocated_bytes` is null because native simulator
  allocations, including Lightning GPU allocations outside Torch, are not
  measured. A small Torch allocation must not be interpreted as the total GPU
  memory consumed by Lightning.

Unavailable measurements remain null, not zero. Device/hardware metadata and
`environment.gpu_memory_scope` accompany the values. Compare measurements under
comparable machine load; process isolation does not reserve a shared GPU.

## Resume and inspect results

```bash
qandle-benchmark list --database benchmark-results/comparison.sqlite

qandle-benchmark resume \
  --database benchmark-results/comparison.sqlite --run-id latest

qandle-benchmark resume \
  --database benchmark-results/comparison.sqlite --run-id latest --retry-failed
```

Default resume runs only missing or interrupted cases. Previously completed OOMs,
timeouts, and skips are retained without automatically retrying them. Use
`--retry-failed` after correcting the resource/plugin problem. Every retry gets a
new attempt row; prior results remain available. The original manifest, seed,
timing policy, and interpreter paths are reused. Each invocation also records
current controller/source metadata, so resuming from another checkout remains
visible in the attempt history.

Only one sweep controller may own a database at a time. Exit code 0 means all
latest attempts are successful or skipped, 1 means at least one latest attempt
failed, 130 means interrupted, and 2 means invalid configuration or a database/
controller error. A run marked `completed` means its planned cases were attempted;
individual failures still have their own statuses.

## Store once; export for analysis

SQLite is the canonical result format. Its versioned schema stores run manifests,
cases with stable SHA256 configuration identities, and complete attempt histories.
Writes use WAL mode and `synchronous=FULL`; each terminal result is its own
transaction. Raw timing samples and detailed metadata are retained as JSON.

```bash
qandle-benchmark export \
  --database benchmark-results/comparison.sqlite \
  --format csv --output benchmark-results/summary.csv --latest-only

qandle-benchmark export \
  --database benchmark-results/comparison.sqlite \
  --format jsonl --output benchmark-results/history.jsonl
```

CSV flattens fields with explicit prefixes such as `config.n_qubits`,
`metrics.median_s`, and `environment.simulation_dtype`. JSON columns retain full
results, settings, and run metadata. JSONL preserves the nested records directly.
Exports contain all attempts unless `--latest-only` is supplied, use a consistent
database snapshot even while a sweep runs, and replace their destination atomically.

For direct SQLite analysis, this query selects the latest successful attempts:

```sql
SELECT c.framework,
       json_extract(c.config_json, '$.n_qubits') AS qubits,
       json_extract(c.config_json, '$.batch_size') AS batch_size,
       json_extract(a.result_json, '$.environment.simulation_dtype') AS precision,
       json_extract(a.result_json, '$.metrics.median_s') AS median_seconds
FROM attempts AS a
JOIN cases AS c USING (run_id, case_id)
WHERE a.status = 'ok'
  AND a.attempt_number = (
      SELECT max(newer.attempt_number)
      FROM attempts AS newer
      WHERE newer.run_id = a.run_id AND newer.case_id = a.case_id
  );
```

Use SQLite's online backup API or the `sqlite3` command's `.backup` operation when
copying a database during an active run. Copying only the main file while WAL
writes are active can miss committed results. Keep the adjacent artifacts
directory when retaining worker logs. Benchmark outputs are ignored by Git by
default; the runner, schema, tests, and documentation remain version-controlled.
