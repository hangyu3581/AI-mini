from __future__ import annotations

from dataclasses import dataclass

from semiconductor_strategy.models import WorkflowSpec


@dataclass(frozen=True)
class CompanyConfig:
    name: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class TechnologyConfig:
    name: str
    aliases: tuple[str, ...]
    positive_terms: tuple[str, ...]
    negative_terms: tuple[str, ...]
    primary_companies: tuple[str, ...]


COMPANY_CONFIGS: tuple[CompanyConfig, ...] = (
    CompanyConfig("Samsung", ("samsung", "samsung electronics")),
    CompanyConfig("SK hynix", ("sk hynix", "skhynix", "hynix")),
    CompanyConfig("Micron", ("micron",)),
    CompanyConfig("Intel", ("intel",)),
    CompanyConfig("AMD", ("amd",)),
)

TECHNOLOGY_CONFIGS: tuple[TechnologyConfig, ...] = (
    TechnologyConfig(
        "HBM4",
        ("hbm4", "high bandwidth memory", "hbm"),
        ("shipment", "mass production", "sample", "verification", "stack", "bandwidth", "commercial"),
        ("issue", "delay", "yield", "thermal", "limitation", "bottleneck"),
        ("Samsung", "SK hynix", "Micron"),
    ),
    TechnologyConfig(
        "PIM",
        ("processing-in-memory", "processing in memory", "pim", "aim", "hbm-pim", "fimdram"),
        ("prototype", "architecture", "accelerator", "inference", "throughput", "commercial"),
        ("challenge", "overhead", "limitation", "software", "adoption", "cost"),
        ("Samsung", "SK hynix", "Micron"),
    ),
    TechnologyConfig(
        "CXL",
        ("compute express link", "cxl", "cxl.mem", "cxl.cache"),
        ("ecosystem", "controller", "memory pooling", "switch", "type-3", "expansion"),
        ("latency", "security", "scalability", "issue", "limitation", "demo"),
        ("Intel", "AMD", "Samsung", "SK hynix", "Micron"),
    ),
)

COMPANIES: tuple[str, ...] = tuple(item.name for item in COMPANY_CONFIGS)
TECHNOLOGIES: tuple[str, ...] = tuple(item.name for item in TECHNOLOGY_CONFIGS)

WORKFLOW_SPEC = WorkflowSpec(
    goal="HBM4, PIM, CXL 기술을 분석하여 경쟁사별 기술 수준과 위협도를 평가하고 전략 보고서를 생성한다.",
    success_criteria=[
        "최신 기술 동향 반영",
        "근거 기반 분석 수행",
        "TRL 기반 경쟁사 비교",
    ],
    tasks=[
        "기술 키워드 정의",
        "내부/외부 데이터 수집",
        "데이터 검증 및 필터링",
        "경쟁사 분석",
        "TRL 기반 기술 성숙도 추정",
        "위협 수준 평가",
        "보고서 생성 및 수정",
        "PDF 변환 및 최종 출력",
    ],
    control_strategy=[
        "다중 출처 기반 교차 검증",
        "반대 근거 탐색을 통한 편향 방지",
        "TRL 4~6 구간 추정 명시",
        "Supervisor 중심 검증 및 통제",
        "초안 반복 수정 루프 적용",
    ],
    structure=[
        "Supervisor: 전체 흐름 통제 및 검증",
        "RAG Agent: 내부 데이터 수집",
        "Web Search Agent: 외부 정보 수집",
        "Draft Generation Agent: 분석 및 보고서 생성",
        "Formatting Node: 결과 문서화",
    ],
    state_schema={
        "query": "str",
        "keywords": "list[str]",
        "retrieved_docs": "list[dict]",
        "web_results": "list[dict]",
        "validated_data": "list[dict]",
        "hypothesis": "list[str]",
        "counter_hypothesis": "list[str]",
        "evidence_pool": "list[Evidence]",
        "conflicting_evidence": "list[Evidence]",
        "company_analysis": "dict",
        "trl_estimation": "dict",
        "threat_level": "dict",
        "confidence_score": "dict",
        "supervisor_log": "list[dict[str, str]]",
        "report_draft": "str",
        "final_report": "str",
    },
    graph_flow=[
        "User Query",
        "Supervisor",
        "RAG Agent",
        "Supervisor",
        "Web Search Agent",
        "Supervisor",
        "Supervisor Validation",
        "Supervisor",
        "Draft Generation Agent",
        "Supervisor",
        "Formatting Node",
        "Supervisor 승인",
        "END",
    ],
    embedding_model="BAAI/bge-m3",
    retrieval_technique="Dense + BM25 Hybrid Retrieval 후 Cross-encoder Reranker 적용",
)
