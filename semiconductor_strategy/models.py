from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class RetrievedChunk:
    source_file: str
    page: int
    technology: str
    company: str
    score: float
    text: str


@dataclass
class Evidence:
    source: str
    company: str
    technology: str
    claim: str
    stance: str
    score: float
    detail: str


@dataclass
class CompanyAssessment:
    company: str
    technology: str
    maturity_score: float
    trl: str
    threat_level: str
    confidence: float
    summary: str
    evidence_summary: list[str] = field(default_factory=list)
    risk_summary: list[str] = field(default_factory=list)


@dataclass
class DesignOutline:
    workflow_goal: str
    success_criteria: list[str]
    tasks: list[str]
    control_strategy: list[str]
    structure: list[str]
    state_fields: list[str]
    graph_flow: list[str]


@dataclass
class ReportOutline:
    summary_rule: str
    major_sections: list[str]
    required_points: list[str]
    trl_notes: list[str]
    limitation_notes: list[str]


@dataclass
class AnalysisState:
    query: str
    keywords: list[str] = field(default_factory=list)
    retrieved_docs: list[dict] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    web_results: list[dict] = field(default_factory=list)
    evidence_pool: list[Evidence] = field(default_factory=list)
    conflicting_evidence: list[Evidence] = field(default_factory=list)
    validated_items: list[dict] = field(default_factory=list)
    hypothesis: list[str] = field(default_factory=list)
    counter_hypothesis: list[str] = field(default_factory=list)
    company_analysis: dict[str, dict[str, CompanyAssessment]] = field(default_factory=dict)
    report_draft: str = ""
    final_report: str = ""

    def to_json_dict(self) -> dict:
        company_analysis = {
            company: {technology: asdict(item) for technology, item in technologies.items()}
            for company, technologies in self.company_analysis.items()
        }
        return {
            "query": self.query,
            "keywords": self.keywords,
            "retrieved_docs": [asdict(item) for item in self.retrieved_chunks],
            "web_results": self.web_results,
            "evidence_pool": [asdict(item) for item in self.evidence_pool],
            "conflicting_evidence": [asdict(item) for item in self.conflicting_evidence],
            "validated_items": self.validated_items,
            "hypothesis": self.hypothesis,
            "counter_hypothesis": self.counter_hypothesis,
            "company_analysis": company_analysis,
            "report_draft": self.report_draft,
            "final_report": self.final_report,
        }
