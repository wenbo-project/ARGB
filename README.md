# ARGB: Agent Reasoning Graph Benchmark

**Graph datasets for heterogeneous agent reasoning and CPU/GPU scheduling.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](ARGB-S/pyproject.toml)
[![Code license](https://img.shields.io/badge/Code-MIT-green?style=flat-square)](LICENSE)
[![Preprint](https://img.shields.io/badge/Preprints.org-Wenbo-orange?style=flat-square)](https://www.preprints.org/manuscript/202611.0942)

[Wenbo system](https://github.com/wenbo-project/wenbo) · [Documentation](#documentation) · [Data licenses](ARGB-R/docs/DETAILS.md#data-licenses-and-attribution) · [Citation](#citation)

The Agent Reasoning Graph Benchmark (ARGB) combines graphs derived from public agent reasoning tasks (**ARGB-R**) with configurable synthetic workloads (**ARGB-S**) for controlled experiments and evaluation across task domains.

| Component | Data source | Primary use |
| --- | --- | --- |
| [**ARGB-R**](#argb-r-real-task-derived-dataset) | 55,372 graphs derived from StrategyQA, MuSiQue, ToolBench/ToolLLM, and ALFWorld | Evaluation on workloads derived from real tasks |
| [**ARGB-S**](#argb-s-synthetic-dataset) | Synthetic graphs with configurable structures and resource loads | Controlled experiments on graph structure and CPU/GPU resource composition |

## Repository Structure

```text
ARGB/
├── ARGB-R/      # Real-task-derived graphs, conversion tools, and dataset documentation
├── ARGB-S/      # Synthetic graph generator, configurations, examples, and tests
├── README.md
└── LICENSE
```

## ARGB-R: Real-Task-Derived Dataset

ARGB-R contains **55,372 directed acyclic graphs (DAGs)** derived from four public task datasets. Each graph pairs a workflow with resource estimates for its operations and dependencies.

### Dataset Statistics

Counts for [ARGB-R v1.1.0](ARGB-R/datasets/manifest.json) cover the released graphs after conversion.

| Dataset | Graphs | Nodes | Edges | GPU nodes | CPU nodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| [StrategyQA](https://github.com/eladsegal/strategyqa) | 2,061 | 7,642 | 6,090 | 5,623 | 2,019 |
| [MuSiQue](https://github.com/StonyBrookNLP/musique) | 19,938 | 95,044 | 85,668 | 54,497 | 40,547 |
| [ToolBench](https://github.com/OpenBMB/ToolBench) | 26,999 | 124,408 | 131,936 | 51,136 | 73,272 |
| [ALFWorld](https://github.com/alfworld/alfworld) | 6,374 | 76,455 | 79,065 | 33,908 | 42,547 |
| **Total** | **55,372** | **303,549** | **302,759** | **145,164** | **158,385** |

### Load a Graph and Its Resource Estimates

Run this Python example from the repository root. It uses only the standard library. Match the workflow in `dags.json` to its costs in `resources.json` by `dag_id`.

```python
import json
from pathlib import Path

folder = Path("ARGB-R/datasets/strategyqa")
graphs = json.loads((folder / "dags.json").read_text(encoding="utf-8"))
resources = json.loads((folder / "resources.json").read_text(encoding="utf-8"))
costs = {record["dag_id"]: record["estimated_cost"] for record in resources["dags"]}

graph = graphs[0]
print(graph["dag_id"], len(graph["nodes"]), len(graph["edges"]))
print(costs[graph["dag_id"]])
```

The first graph, `strategyqa_0001`, has four nodes and four edges. Use the same layout for MuSiQue and ALFWorld. For ToolBench, read both graph files in the order listed in [dags.index.json](ARGB-R/datasets/toolbench/dags.index.json). Both files share one `resources.json`.

### Source Datasets

| Dataset | Task domain | Information extracted |
| --- | --- | --- |
| StrategyQA | Factual reasoning | Questions and supporting facts |
| MuSiQue | Multi-hop evidence reasoning | Questions and evidence passages |
| ToolBench / ToolLLM | Tool use | Task descriptions, available tools, and invocation traces |
| ALFWorld | Embodied interaction | Goals, environment descriptions, and action sequences |

### Construction Pipeline

Reasoning graphs are not inherently subject to an acyclicity constraint. To simplify the experimental setup, we generate executable directed acyclic graphs (DAGs) as experimental instances.

1. **Extract task information.** Collect the dataset-specific information listed above and retain the source dataset for each task.
2. **Construct dependency graphs.** Provide the extracted information to `deepseek-v4-flash` and prompt it to construct a DAG representing the task's reasoning and execution dependencies. Subtasks become operation nodes, and directed edges encode prerequisite relationships.
3. **Normalize the graphs.** Convert the generated graphs into a unified JSON representation for consistent workload processing and scheduling across task domains.

### Resource Assignment and Representation

| Operation category | Resource label |
|---|---|
| LLM-intensive reasoning, planning, and answer generation | GPU |
| Tool invocations, environment interactions, and deterministic processing | CPU |

Each normalized graph records its source dataset. Each node contains an identifier, an execution prompt, and a CPU/GPU resource label. Each edge specifies its source and destination node identifiers.

The resource files report GPU token estimates, simulated CPU occupancy in milliseconds and edge data volumes in bytes. CPU estimates exclude external service and network latency. See the [ARGB-R guide](ARGB-R/docs/DETAILS.md) for conversion commands, cost assumptions and integrity checks, or inspect the [conversion script](ARGB-R/script/convert_dag.py).

## ARGB-S: Synthetic Dataset

ARGB-S generates synthetic layered dependency graphs using the `graph_generator` Python package. Nodes represent CPU or GPU operations with sampled execution times. GPU nodes also carry token counts. Directed edges represent dependencies between operations. TOML configuration controls graph shape, CPU/GPU sampling probabilities, and resource load distributions.

### Installation

Use Python 3.10 or later. From the repository root, install the generator and run the examples below from `ARGB-S/`.

```sh
cd ARGB-S
python -m pip install -e .
```

### Generate a Single Graph

```python
from graph_generator import generate_graph

graph = generate_graph(id="000001", seed=1)
print(len(graph.nodes()), len(graph.edges()))
```

This uses the packaged default configuration. Reuse the same configuration and random seed to reproduce the generated graph.

### Generate a Batch, Export, and Visualize

```python
from graph_generator import (
    RunConfig,
    load_config,
    visualize,
    generate_and_save,
)

run = RunConfig(
    graph_count=3,
    thread_count=1,
    base_seed=42,
    generator=load_config(),
)
graphs = generate_and_save(run)
visualize(
    input_path=run.output_path_with_layer,
    output_path="outputs/graph_view.html",
)
```

`load_config()` loads the default generator configuration. TOML files contain `[generator]` settings. Batch size, worker count, base seed, and output paths are set in `RunConfig`. When run from `ARGB-S/`, this batch configuration produces:

- `ARGB-S/outputs/generated_graphs.json`: a graph dataset with node layer information and the merged generator configuration.
- `ARGB-S/outputs/generated_graphs_no_layer.json`: the same dataset with node `layer` fields omitted.
- `ARGB-S/outputs/graph_view.html`: a standalone HTML visualization.

For large batches, use `generate_and_save(run, retain_graphs=False)` to stream the JSON output.

Packaged presets, custom TOML files, parameter overrides, and the `gpu_ratio` setting are covered in the [ARGB-S configuration guide](ARGB-S/docs/configuration.md).

## Documentation

- [ARGB-R dataset details](ARGB-R/docs/DETAILS.md): conversion setup and commands, source-specific details, release inventory, data loading, resource semantics, and integrity information.
- [ARGB-S configuration guide](ARGB-S/docs/configuration.md): presets, all parameters, sampling rules, and how graph shape controls interact.
- [ARGB-S technical reference](ARGB-S/docs/reference.md): generation steps, JSON format, public API, batch defaults, and streaming export.

## License

The ARGB code is released under the [MIT License](LICENSE). For ARGB-R, see the [source data licenses and attribution](ARGB-R/docs/DETAILS.md#data-licenses-and-attribution).

## Citation

If you use ARGB in your research, please cite the [Wenbo preprint](https://www.preprints.org/manuscript/202611.0942). For ARGB-R experiments, also cite the [original datasets](ARGB-R/docs/DETAILS.md#data-licenses-and-attribution) you use.

```bibtex
@article{chen2026wenbo,
  title   = {{Wenbo}: Scaling Agent Reasoning via Dynamic {DAG} Scheduling},
  author  = {Chen, Feiyang and Yang, Junqing and Zhang, Wentao and
             Wang, Zheng and Pan, Li and Li, Jianhua},
  journal = {Preprints},
  year    = {2026},
  month   = nov,
  doi     = {10.20944/preprints202611.0942.v1},
  url     = {https://doi.org/10.20944/preprints202611.0942.v1}
}
```
