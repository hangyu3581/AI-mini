from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class RetrievedChunk:
    source_file: str
    page: int
    technology: str
    company: str
    dense_score: float
    bm25_score: float
    hybrid_score: float
    rerank_score: float
    text: str


@dataclass
class Evidence:
    source: str
    company: str
    technology: str
    claim: str
    stance: str
    confidence: float
    detail: str
    source_type: str


@dataclass
class CompanyAssessment:
    company: str
    technology: str
    trl: str
    threat_level: str
    confidence_score: float
    evidence_count: int
    summary: str
    evidence_summary: list[str] = field(default_factory=list)
    risk_summary: list[str] = field(default_factory=list)


@dataclass
class WorkflowSpec:
    goal: str
    success_criteria: list[str]
    tasks: list[str]
    control_strategy: list[str]
    structure: list[str]
    state_schema: dict[str, str]
    graph_flow: list[str]
    embedding_model: str
    retrieval_technique: str


@dataclass
class AnalysisState:
    query: str
    keywords: list[str] = field(default_factory=list)
    retrieved_docs: list[dict] = field(default_factory=list)
    web_results: list[dict] = field(default_factory=list)
    validated_data: list[dict] = field(default_factory=list)
    hypothesis: list[str] = field(default_factory=list)
    counter_hypothesis: list[str] = field(default_factory=list)
    evidence_pool: list[Evidence] = field(default_factory=list)
    conflicting_evidence: list[Evidence] = field(default_factory=list)
    company_analysis: dict[str, dict[str, CompanyAssessment]] = field(default_factory=dict)
    trl_estimation: dict[str, dict[str, str]] = field(default_factory=dict)
    threat_level: dict[str, dict[str, str]] = field(default_factory=dict)
    confidence_score: dict[str, dict[str, float]] = field(default_factory=dict)
    supervisor_log: list[dict[str, str]] = field(default_factory=list)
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
            "retrieved_docs": self.retrieved_docs,
            "web_results": self.web_results,
            "validated_data": self.validated_data,
            "hypothesis": self.hypothesis,
            "counter_hypothesis": self.counter_hypothesis,
            "evidence_pool": [asdict(item) for item in self.evidence_pool],
            "conflicting_evidence": [asdict(item) for item in self.conflicting_evidence],
            "company_analysis": company_analysis,
            "trl_estimation": self.trl_estimation,
            "threat_level": self.threat_level,
            "confidence_score": self.confidence_score,
            "supervisor_log": self.supervisor_log,
            "report_draft": self.report_draft,
            "final_report": self.final_report,
        }
