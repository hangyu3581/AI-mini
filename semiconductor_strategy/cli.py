from __future__ import annotations

from pathlib import Path

from semiconductor_strategy.agents import DEFAULT_QUERY, Supervisor
from semiconductor_strategy.config import load_env_file


def main() -> None:
    base_dir = Path(__file__).resolve().parents[1]
    load_env_file(base_dir / ".env")
    supervisor = Supervisor(reference_dir=base_dir / "reference")
    state, workflow_spec, retrieval_metrics = supervisor.run(DEFAULT_QUERY)
    output_dir = base_dir / "output"
    supervisor.save_outputs(state, workflow_spec, retrieval_metrics, output_dir)
    print(f"Saved report to: {output_dir / 'final_report.md'}")
    print(f"Saved PDF to: {output_dir / 'final_report.pdf'}")
    print(f"Saved state to: {output_dir / 'analysis_state.json'}")
    print(f"Saved workflow spec to: {output_dir / 'workflow_spec.json'}")
    print(f"Saved retrieval metrics to: {output_dir / 'retrieval_metrics.json'}")
