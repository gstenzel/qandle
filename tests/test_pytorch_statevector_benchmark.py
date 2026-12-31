"""Checks for trustworthy local state-vector benchmark comparisons."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest


path = Path(__file__).resolve().parents[1] / "benchmarks" / "pytorch_statevector.py"
spec = importlib.util.spec_from_file_location("pytorch_statevector_benchmark", path)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def result(label):
    check = {"output_values": [0.2], "gradient_values": {"inputs": [0.1]}}
    mode = {"mean_seconds": 1.0, "sanity_check": check}
    return {
        "label": label,
        "schema_version": 1,
        "settings": {"dtype": "float32", "n_qubits": [1], "seed": 1},
        "metadata": {
            "source": {"benchmark_sha256": "script-hash"},
            "python_version": "python",
            "torch_version": "torch",
            "platform": "os",
            "processor": "cpu",
            "node": "machine",
            "device": "cpu",
            "torch_num_threads": 1,
            "torch_num_interop_threads": 1,
        },
        "configurations": [
            {
                "id": "1q",
                "seed": 1,
                "n_qubits": 1,
                "batch_shape": [],
                "depth": 1,
                "model": "model",
                "remapping": "tanh",
                "parameter_count": 1,
                "modes": {"inference": deepcopy(mode), "forward_backward": deepcopy(mode)},
            }
        ],
    }


@pytest.mark.parametrize("change", ["dtype", "seed", "machine", "script", "output", "gradient"])
def test_comparison_rejects_mismatches(tmp_path, change):
    baseline = result("baseline")
    candidate = result("candidate")
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline" / "results.json").write_text(json.dumps(baseline))
    if change == "dtype":
        candidate["settings"]["dtype"] = "float64"
    elif change == "seed":
        candidate["configurations"][0]["seed"] = 2
    elif change == "machine":
        candidate["metadata"]["node"] = "different"
    elif change == "script":
        candidate["metadata"]["source"]["benchmark_sha256"] = "different"
    elif change == "output":
        candidate["configurations"][0]["modes"]["inference"]["sanity_check"]["output_values"] = [
            0.5
        ]
    else:
        candidate["configurations"][0]["modes"]["forward_backward"]["sanity_check"][
            "gradient_values"
        ]["inputs"] = [0.5]
    with pytest.raises(ValueError):
        benchmark.write_comparison(tmp_path, candidate)
    assert not (tmp_path / "comparison.json").exists()


def test_comparison_accepts_matching_results(tmp_path):
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline" / "results.json").write_text(json.dumps(result("baseline")))
    benchmark.write_comparison(tmp_path, result("candidate"))
    assert (tmp_path / "comparison.md").exists()


def test_source_metadata_includes_staged_and_unstaged_files(monkeypatch):
    def fake_git(*args):
        if args == ("diff", "--name-only"):
            return "unstaged.py\nshared.py"
        if args == ("diff", "--cached", "--name-only"):
            return "staged.py\nshared.py"
        return "commit"

    monkeypatch.setattr(benchmark, "_git", fake_git)
    assert benchmark._source_metadata()["checkout_modified_files"] == [
        "shared.py",
        "staged.py",
        "unstaged.py",
    ]
