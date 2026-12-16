"""ope-bench: when naive importance sampling overstates a new policy, and a safer deploy gate."""

from ope_bench.benchmark import BenchmarkResult, BenchmarkSettings, run_benchmark
from ope_bench.scenarios import SCENARIOS, get_scenario
from ope_bench.simulator import BanditEnvironment, LoggedData, ScenarioConfig

__all__ = [
    "BanditEnvironment",
    "BenchmarkResult",
    "BenchmarkSettings",
    "LoggedData",
    "SCENARIOS",
    "ScenarioConfig",
    "get_scenario",
    "run_benchmark",
]
__version__ = "0.1.0"
