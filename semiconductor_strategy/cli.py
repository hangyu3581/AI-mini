from __future__ import annotations

from pathlib import Path

from semiconductor_strategy.agents import DEFAULT_QUERY, Supervisor
from semiconductor_strategy.config import load_env_file


def main() -> None:
    base_dir = Path(__file__).resolve().parents[1]
    load_env_file(base_dir / ".env")

    supervisor = Supervisor(
        design_pdf=base_dir / "AI_Agent를_이용한_반도체_RD_전략.pdf",
        report_pdf=base_dir / "보고서_목차.pdf",
        reference_dir=base_dir / "reference",
    )
    state, design_outline, report_outline = supervisor.run(DEFAULT_QUERY)
    output_dir = base_dir / "output"
    supervisor.save_outputs(state, design_outline, report_outline, output_dir)
    print(f"Saved report to: {output_dir / 'final_report.md'}")
    print(f"Saved PDF to: {output_dir / 'final_report.pdf'}")
    print(f"Saved state to: {output_dir / 'analysis_state.json'}")
    print(f"Saved design outline to: {output_dir / 'design_outline.json'}")
    print(f"Saved report outline to: {output_dir / 'report_outline.json'}")
    print(f"Saved retrieved chunks to: {output_dir / 'retrieved_chunks.json'}")
