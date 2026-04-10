from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from semiconductor_strategy.models import DesignOutline, ReportOutline


def _read_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _collect_after_label(text: str, label: str, stop_labels: tuple[str, ...]) -> list[str]:
    capture = False
    items: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip().replace("\x00", "")
        if not line:
            continue
        if line.startswith(label):
            capture = True
            continue
        if capture and any(line.startswith(stop) for stop in stop_labels):
            break
        if capture:
            items.append(line)
    return items


def parse_design_outline(pdf_path: Path) -> DesignOutline:
    text = _read_pdf_text(pdf_path)
    success_criteria = _collect_after_label(text, "Success Criteria", ("Task", "Control Strategy"))
    tasks = _collect_after_label(text, "Task", ("Control Strategy", "Structure"))
    control_strategy = _collect_after_label(text, "Control Strategy", ("Structure", "2. 개별"))
    structure = _collect_after_label(text, "Structure", ("2. 개별", "Supervisor Agent"))
    return DesignOutline(
        workflow_goal="HBM4, PIM, CXL 기술을 분석하여 경쟁사별 기술 수준과 위협도를 평가하고 전략 보고서를 생성한다.",
        success_criteria=success_criteria or [
            "최신 기술 동향 반영",
            "근거 기반 분석 수행",
            "경쟁사 비교 가능 구조",
            "TRL 기반 성숙도 제시",
            "보고서 활용 가능성 확보",
        ],
        tasks=tasks or [
            "기술 키워드 정의",
            "내부/외부 데이터 수집",
            "데이터 검증 및 필터링",
            "경쟁사 분석",
            "TRL 기반 기술 성숙도 추정",
            "위협 수준 평가",
            "보고서 생성 및 수정",
            "PDF 변환 및 최종 출력",
        ],
        control_strategy=control_strategy or [
            "다중 출처 기반 교차 검증",
            "반대 근거 탐색을 통한 편향 방지",
            "TRL 4~6 구간 추정 명시",
            "Supervisor 중심 검증 및 통제",
            "초안 반복 수정 루프 적용",
        ],
        structure=structure or [
            "Supervisor: 전체 흐름 통제 및 검증",
            "RAG Agent: 내부 데이터 수집",
            "Web Search Agent: 외부 정보 수집",
            "Draft Generation Agent: 분석 및 보고서 생성",
            "Formatting Node: 결과 문서화",
        ],
        state_fields=[
            "query",
            "keywords",
            "retrieved_docs",
            "web_results",
            "evidence_pool",
            "counter_hypothesis",
            "company_analysis",
            "report_draft",
            "final_report",
        ],
        graph_flow=[
            "Query Planner",
            "RAG Agent",
            "Web Search Agent",
            "Validation Agent",
            "Strategy Analyst",
            "Draft Generation Agent",
            "Formatting Node",
        ],
    )


def parse_report_outline(pdf_path: Path) -> ReportOutline:
    text = _read_pdf_text(pdf_path).replace("\x00", "")
    return ReportOutline(
        summary_rule="SUMMARY는 보고서 전체 핵심 내용 요약이며 1/2 페이지 이내로 유지한다.",
        major_sections=[
            "1. 분석 배경",
            "2. 분석 대상 기술 현황",
            "3. 경쟁사 동향 분석",
            "4. 전략적 시사점",
            "REFERENCE",
        ],
        required_points=[
            "왜 특정 기술에 집중해야 하는지",
            "경쟁사별 기술 성숙도와 위협 수준 비교",
            "종합 시사점",
        ],
        trl_notes=[
            "TRL은 기술의 현재 개발 단계를 1~9단계로 표현하는 절대적 지표다.",
            "반도체 산업에서는 논문, 특허, 시제품, 샘플 공급, 양산 발표를 근거로 성숙도를 추정할 수 있다.",
            "TRL 4~6 구간은 공개 정보가 부족해 추정 영역임을 명시해야 한다.",
        ],
        limitation_notes=[
            "특허 출원 패턴, 학회 발표 빈도 변화, 채용 공고 키워드 같은 간접 지표를 함께 활용한다.",
            "수율, 공정 파라미터, 실제 성능 수치는 공개되지 않는 경우가 많다.",
            "TRL 4~6 구간 평가는 보수적으로 해석한다.",
        ],
    )
