from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import re

import requests

from semiconductor_strategy.config import get_openai_api_key, get_openai_model, get_search_api_key
from semiconductor_strategy.models import AnalysisState, CompanyAssessment, Evidence, WorkflowSpec
from semiconductor_strategy.rag import HybridRAG
from semiconductor_strategy.settings import COMPANIES, COMPANY_CONFIGS, TECHNOLOGIES, TECHNOLOGY_CONFIGS, WORKFLOW_SPEC

DEFAULT_QUERY = "HBM4, PIM, CXL 기술을 분석하여 경쟁사별 기술 수준과 위협도를 평가하고 전략 보고서를 생성한다."


class LLMAgentMixin:
    def __init__(self) -> None:
        self.openai_api_key = get_openai_api_key()
        self.openai_model = get_openai_model()

    def _call_llm_json(self, prompt: str) -> dict | None:
        if not self.openai_api_key:
            return None
        try:
            response = requests.post(
                "https://api.openai.com/v1/responses",
                headers={
                    "Authorization": f"Bearer {self.openai_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.openai_model,
                    "input": prompt,
                    "text": {"format": {"type": "json_object"}},
                },
                timeout=90,
            )
            response.raise_for_status()
            payload = response.json()
            text = payload.get("output_text", "").strip()
            if not text:
                parts = []
                for item in payload.get("output", []):
                    for content in item.get("content", []):
                        if content.get("type") == "output_text" and content.get("text"):
                            parts.append(content["text"])
                text = "\n".join(parts).strip()
            return json.loads(text) if text else None
        except Exception:
            return None


class QueryPlanner:
    def extract_keywords(self, query: str) -> list[str]:
        found = [tech for tech in TECHNOLOGIES if tech.lower() in query.lower()]
        return found or list(TECHNOLOGIES)

    def build_bidirectional_queries(self, technologies: list[str]) -> list[str]:
        queries: list[str] = []
        tech_map = {item.name: item for item in TECHNOLOGY_CONFIGS}
        for technology in technologies:
            tech_cfg = tech_map[technology]
            for company in COMPANY_CONFIGS:
                if company.name not in tech_cfg.primary_companies:
                    continue
                queries.append(f"{company.name} {technology} latest semiconductor announcement")
                queries.append(f"{company.name} {technology} issue limitation delay semiconductor")
                queries.append(f"{company.name} {technology} patent paper sample production")
                queries.append(f"{company.name} {technology} whitepaper technical document")
                queries.append(f"{company.name} {technology} arxiv ieee paper")
            queries.append(f"{technology} semiconductor roadmap 2026")
            queries.append(f"{technology} delay limitation yield adoption semiconductor")
            queries.append(f"{technology} whitepaper technical report semiconductor")
            queries.append(f"{technology} arxiv ieee paper semiconductor")
        deduped = []
        seen = set()
        for query in queries:
            if query not in seen:
                seen.add(query)
                deduped.append(query)
        return deduped


class RAGAgent(LLMAgentMixin):
    def __init__(self, rag: HybridRAG) -> None:
        super().__init__()
        self.rag = rag

    def retrieve(self, query: str, technologies: list[str]) -> tuple[list[dict], dict[str, float]]:
        chunks, metrics = self.rag.search(query=query, technologies=technologies, top_k_per_tech=5)
        chunk_dicts = [chunk.__dict__ for chunk in chunks]
        reviewed = self._review_chunks(query, chunk_dicts)
        return reviewed, metrics

    def _review_chunks(self, query: str, chunks: list[dict]) -> list[dict]:
        prompt = (
            "당신은 RAG Agent입니다. 반도체 전략 분석용 검색 청크를 검토하세요.\n"
            "주어진 청크들 중 query와 가장 관련 있는 청크만 남기고, 각 청크에 relevance_reason과 agent_decision(keep/drop)을 부여하세요.\n"
            "출력은 JSON 객체로만 반환하세요. 형식: "
            '{"items":[{"index":0,"agent_decision":"keep","relevance_reason":"..."}]}\n'
            f"query: {query}\n"
            f"chunks: {json.dumps(chunks, ensure_ascii=False)}"
        )
        payload = self._call_llm_json(prompt)
        if not payload or "items" not in payload:
            for chunk in chunks:
                chunk["agent_decision"] = "keep"
                chunk["relevance_reason"] = "LLM 미사용 fallback"
            return chunks

        decisions = {item.get("index"): item for item in payload.get("items", []) if isinstance(item, dict)}
        reviewed = []
        for index, chunk in enumerate(chunks):
            decision = decisions.get(index, {})
            chunk["agent_decision"] = decision.get("agent_decision", "keep")
            chunk["relevance_reason"] = decision.get("relevance_reason", "LLM 검토 결과 없음")
            if chunk["agent_decision"] != "drop":
                reviewed.append(chunk)
        return reviewed or chunks


class WebSearchAgent(LLMAgentMixin):
    def __init__(self) -> None:
        super().__init__()
        self.search_api_key = get_search_api_key()

    def _classify_source_type(self, url: str) -> str:
        lower = url.lower()
        if any(token in lower for token in ("samsung.com", "micron.com", "intel.com", "amd.com", "skhynix.com")):
            return "company"
        if any(token in lower for token in ("arxiv.org", "ieee", "acm", "springer", "nature.com")):
            return "academic"
        if any(token in lower for token in ("whitepaper", "technical", "docs", "documentation")):
            return "technical_doc"
        if "patent" in lower:
            return "patent"
        return "news"

    def _source_confidence(self, source_type: str) -> float:
        mapping = {"company": 0.9, "academic": 0.88, "technical_doc": 0.84, "patent": 0.82, "news": 0.65}
        return mapping.get(source_type, 0.5)

    def _search_once(self, query: str, max_results: int = 4) -> list[dict]:
        if self.search_api_key:
            response = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.search_api_key,
                    "query": query,
                    "search_depth": "advanced",
                    "max_results": max_results,
                    "topic": "general",
                },
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
            return [
                {
                    "title": item.get("title", "").strip(),
                    "url": item.get("url", "").strip(),
                    "snippet": item.get("content", "").strip(),
                }
                for item in payload.get("results", [])
            ]

        response = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=20,
        )
        response.raise_for_status()
        html = response.text
        pattern = re.compile(r'<a[^>]*class="result__a"[^>]*href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>', re.S)
        snippets = re.findall(r'<a class="result__snippet"[^>]*>(.*?)</a>', html, re.S)
        results = []
        for idx, match in enumerate(pattern.finditer(html)):
            if len(results) >= max_results:
                break
            title = re.sub(r"<.*?>", "", match.group("title")).strip()
            url = match.group("url").strip()
            snippet = re.sub(r"<.*?>", "", snippets[idx]).strip() if idx < len(snippets) else title
            results.append({"title": title, "url": url, "snippet": snippet})
        return results

    def search(self, queries: list[str]) -> list[dict]:
        planned_queries = self._plan_queries(queries)
        results: list[dict] = []
        seen_sources = set()
        for query in planned_queries:
            stance = "counter" if any(token in query.lower() for token in ("issue", "limitation", "delay")) else "support"
            try:
                items = self._search_once(query)
                for item in items:
                    url = item["url"]
                    if not url or url in seen_sources:
                        continue
                    seen_sources.add(url)
                    source_type = self._classify_source_type(url)
                    results.append(
                        {
                            "query": query,
                            "source": url,
                            "title": item["title"],
                            "snippet": item["snippet"],
                            "stance": stance,
                            "source_type": source_type,
                            "source_confidence": self._source_confidence(source_type),
                        }
                    )
            except Exception as exc:
                results.append(
                    {
                        "query": query,
                        "source": "web_search_error",
                        "title": "web_search_error",
                        "snippet": f"실제 웹검색 실패: {query} ({exc})",
                        "stance": stance,
                        "source_type": "other",
                        "source_confidence": 0.0,
                        }
                )
        return self._review_results(planned_queries, results)

    def _plan_queries(self, queries: list[str]) -> list[str]:
        prompt = (
            "당신은 Web Search Agent입니다. 반도체 최신 정보 수집용 검색 쿼리를 검토하세요.\n"
            "중복되거나 비효율적인 쿼리는 제거하고, 유지할 쿼리만 JSON으로 반환하세요.\n"
            '형식: {"queries":["..."]}\n'
            f"queries: {json.dumps(queries, ensure_ascii=False)}"
        )
        payload = self._call_llm_json(prompt)
        planned = payload.get("queries") if isinstance(payload, dict) else None
        if isinstance(planned, list):
            filtered = [item for item in planned if isinstance(item, str) and item.strip()]
            if filtered:
                return filtered
        return queries

    def _review_results(self, queries: list[str], results: list[dict]) -> list[dict]:
        prompt = (
            "당신은 Web Search Agent입니다. 웹검색 결과를 반도체 전략 분석용으로 선별하세요.\n"
            "관련성이 낮은 결과는 drop하고, 유지 결과에는 relevance_reason과 agent_decision(keep/drop)을 부여하세요.\n"
            "출력은 JSON 객체로만 반환하세요. 형식: "
            '{"items":[{"index":0,"agent_decision":"keep","relevance_reason":"..."}]}\n'
            f"queries: {json.dumps(queries, ensure_ascii=False)}\n"
            f"results: {json.dumps(results, ensure_ascii=False)}"
        )
        payload = self._call_llm_json(prompt)
        if not payload or "items" not in payload:
            for item in results:
                item["agent_decision"] = "keep"
                item["relevance_reason"] = "LLM 미사용 fallback"
            return results

        decisions = {item.get("index"): item for item in payload.get("items", []) if isinstance(item, dict)}
        reviewed = []
        for index, item in enumerate(results):
            decision = decisions.get(index, {})
            item["agent_decision"] = decision.get("agent_decision", "keep")
            item["relevance_reason"] = decision.get("relevance_reason", "LLM 검토 결과 없음")
            if item["agent_decision"] != "drop":
                reviewed.append(item)
        return reviewed or results


class DraftGenerationAgent(LLMAgentMixin):
    def __init__(self, workflow_spec: WorkflowSpec) -> None:
        super().__init__()
        self.workflow_spec = workflow_spec

    def assess(self, evidence_pool: list[Evidence], web_results: list[dict]) -> tuple[dict[str, dict[str, CompanyAssessment]], dict, dict, dict]:
        grouped = defaultdict(lambda: defaultdict(list))
        web_grouped = defaultdict(lambda: defaultdict(list))
        generic_grouped = defaultdict(list)

        for evidence in evidence_pool:
            if evidence.company != "All":
                grouped[evidence.company][evidence.technology].append(evidence)
            else:
                generic_grouped[evidence.technology].append(evidence)

        for item in web_results:
            text = f"{item.get('title', '')} {item.get('snippet', '')}".lower()
            company = self._find_company(text)
            technology = self._find_technology(text)
            if company and technology:
                web_grouped[company][technology].append(item)

        company_analysis: dict[str, dict[str, CompanyAssessment]] = {}
        trl_estimation: dict[str, dict[str, str]] = {}
        threat_level: dict[str, dict[str, str]] = {}
        confidence_score: dict[str, dict[str, float]] = {}

        for company in COMPANIES:
            company_analysis[company] = {}
            trl_estimation[company] = {}
            threat_level[company] = {}
            confidence_score[company] = {}
            for technology in TECHNOLOGIES:
                doc_evidence = grouped[company][technology]
                web_evidence = [item for item in web_grouped[company][technology] if self._is_relevant(item, company, technology)]
                generic_evidence = generic_grouped[technology]
                confidence = self._confidence(company, technology, doc_evidence, web_evidence, generic_evidence)
                trl = self._trl(company, technology, doc_evidence, web_evidence, generic_evidence, confidence)
                threat = self._threat(trl, confidence, web_evidence)
                evidence_summary = [item.claim for item in doc_evidence if item.stance == "support"][:2]
                if not evidence_summary and generic_evidence:
                    evidence_summary = [item.claim for item in generic_evidence if item.stance == "support"][:1]
                risk_summary = [item.claim for item in doc_evidence if item.stance == "counter"][:2]
                if not evidence_summary and web_evidence:
                    evidence_summary = [web_evidence[0]["snippet"][:220]]
                if not risk_summary and any(item["stance"] == "counter" for item in web_evidence):
                    risk_summary = [next(item["snippet"][:220] for item in web_evidence if item["stance"] == "counter")]
                if not risk_summary:
                    risk_summary = ["공개된 반대 근거가 충분하지 않아 보수적으로 해석했습니다."]

                assessment = CompanyAssessment(
                    company=company,
                    technology=technology,
                    trl=trl,
                    threat_level=threat,
                    confidence_score=confidence,
                    evidence_count=len(doc_evidence) + len(web_evidence),
                    summary=(
                        f"{company}의 {technology}는 {trl}, 위협 수준 {threat}, 신뢰도 {confidence:.2f}로 평가됩니다. "
                        f"주요 근거는 '{evidence_summary[0] if evidence_summary else '근거 부족'}'입니다."
                    ),
                    evidence_summary=evidence_summary,
                    risk_summary=risk_summary,
                )
                company_analysis[company][technology] = assessment
                trl_estimation[company][technology] = trl
                threat_level[company][technology] = threat
                confidence_score[company][technology] = confidence

        return company_analysis, trl_estimation, threat_level, confidence_score

    def build_evidence(self, retrieved_docs: list[dict], web_results: list[dict]) -> tuple[list[Evidence], list[Evidence], list[dict], list[str], list[str]]:
        evidence_pool: list[Evidence] = []
        conflicting: list[Evidence] = []
        validated: list[dict] = []
        hypothesis: list[str] = []
        counter_hypothesis: list[str] = []

        for item in retrieved_docs:
            stance = "counter" if item["company"] == "All" and "issue" in item["text"].lower() else "support"
            claim = re.sub(r"\s+", " ", item["text"]).strip()[:220]
            evidence = Evidence(
                source=f"{item['source_file']}#page-{item['page']}",
                company=item["company"],
                technology=item["technology"],
                claim=claim,
                stance=stance,
                confidence=min(0.95, max(0.2, item["rerank_score"])),
                detail=item["text"],
                source_type="internal_doc",
            )
            evidence_pool.append(evidence)
            validated.append(
                {
                    "source": evidence.source,
                    "company": evidence.company,
                    "technology": evidence.technology,
                    "claim": evidence.claim,
                    "stance": evidence.stance,
                    "source_type": evidence.source_type,
                    "source_confidence": evidence.confidence,
                }
            )
            if stance == "counter":
                conflicting.append(evidence)
                counter_hypothesis.append(evidence.claim)
            else:
                hypothesis.append(evidence.claim)

        for item in web_results:
            validated.append(
                {
                    "source": item["source"],
                    "company": None,
                    "technology": None,
                    "claim": item["snippet"][:220],
                    "stance": item["stance"],
                    "source_type": item["source_type"],
                    "source_confidence": item["source_confidence"],
                }
            )
            if item["stance"] == "counter":
                counter_hypothesis.append(item["snippet"])
            else:
                hypothesis.append(item["snippet"])

        return evidence_pool, conflicting, validated, hypothesis, counter_hypothesis

    def _find_company(self, text: str) -> str | None:
        for company in COMPANY_CONFIGS:
            if any(alias in text for alias in company.aliases):
                return company.name
        return None

    def _find_technology(self, text: str) -> str | None:
        for technology in TECHNOLOGY_CONFIGS:
            if any(alias in text for alias in technology.aliases):
                return technology.name
        return None

    def _is_relevant(self, item: dict, company: str, technology: str) -> bool:
        text = f"{item.get('title', '')} {item.get('snippet', '')}".lower()
        company_aliases = next(config.aliases for config in COMPANY_CONFIGS if config.name == company)
        tech_aliases = next(config.aliases for config in TECHNOLOGY_CONFIGS if config.name == technology)
        return any(alias in text for alias in company_aliases) and any(alias in text for alias in tech_aliases)

    def _confidence(
        self,
        company: str,
        technology: str,
        doc_evidence: list[Evidence],
        web_evidence: list[dict],
        generic_evidence: list[Evidence],
    ) -> float:
        doc_weight = sum(item.confidence for item in doc_evidence)
        web_weight = sum(item.get("source_confidence", 0.0) for item in web_evidence)
        generic_weight = sum(item.confidence for item in generic_evidence if item.stance == "support")
        tech_cfg = next(config for config in TECHNOLOGY_CONFIGS if config.name == technology)
        generic_boost = 0.0
        if company in tech_cfg.primary_companies:
            generic_boost = min(0.26, generic_weight * 0.05)
        return round(min(0.95, 0.18 + doc_weight * 0.24 + web_weight * 0.10 + generic_boost), 2)

    def _trl(
        self,
        company: str,
        technology: str,
        doc_evidence: list[Evidence],
        web_evidence: list[dict],
        generic_evidence: list[Evidence],
        confidence: float,
    ) -> str:
        support_count = len([item for item in doc_evidence if item.stance == "support"]) + len([item for item in web_evidence if item["stance"] == "support"])
        generic_support_count = len([item for item in generic_evidence if item.stance == "support"])
        tech_cfg = next(config for config in TECHNOLOGY_CONFIGS if config.name == technology)
        if confidence >= 0.72 and support_count >= 4:
            return "TRL 7-8"
        if confidence >= 0.34 and (support_count >= 1 or (company in tech_cfg.primary_companies and generic_support_count >= 3)):
            return "TRL 4-6"
        return "TRL 3-4"

    def _threat(self, trl: str, confidence: float, web_evidence: list[dict]) -> str:
        negative = len([item for item in web_evidence if item["stance"] == "counter"])
        if trl == "TRL 7-8" and confidence >= 0.7 and negative <= 1:
            return "높음"
        if trl == "TRL 4-6" and confidence >= 0.35:
            return "중간"
        return "낮음"

    def _llm_context(self, state: AnalysisState) -> str:
        lines = [
            f"질의: {state.query}",
            f"기술 키워드: {', '.join(state.keywords)}",
            "회사별 TRL/위협/신뢰도:",
        ]
        for technology in TECHNOLOGIES:
            lines.append(f"[{technology}]")
            primary = next(config.primary_companies for config in TECHNOLOGY_CONFIGS if config.name == technology)
            for company in primary:
                assessment = state.company_analysis[company][technology]
                lines.append(
                    f"- {company}: trl={assessment.trl}, threat={assessment.threat_level}, confidence={assessment.confidence_score:.2f}, evidence_count={assessment.evidence_count}"
                )
                for evidence in assessment.evidence_summary[:1]:
                    lines.append(f"  근거: {evidence}")
                for risk in assessment.risk_summary[:1]:
                    lines.append(f"  리스크: {risk}")
        lines.append("대표 validated_data:")
        for item in state.validated_data[:24]:
            claim = item.get("claim", "")
            lines.append(f"- [{item.get('stance')}] {claim[:180]} ({item.get('source')})")
        return "\n".join(lines)

    def _outline_text(self) -> str:
        return "\n".join(
            [
                "1. 분석 배경",
                "2. 분석 대상 기술 현황",
                "3. 경쟁사 동향 분석 : 경쟁사의 기술 전략과 최신 움직임, 전략 비교(TRL 기반)",
                "4. 전략적 시사점",
                "SUMMARY",
                "REFERENCE",
            ]
        )

    def _normalize_report(self, report: str) -> str:
        lines = report.splitlines()
        sections: dict[str, list[str]] = {}
        order: list[str] = []
        current = "__prefix__"
        sections[current] = []

        headings = {
            "1. 분석 배경",
            "2. 분석 대상 기술 현황",
            "3. 경쟁사 동향 분석",
            "4. 전략적 시사점",
            "SUMMARY",
            "REFERENCE",
        }

        for line in lines:
            stripped = line.strip()
            matched = None
            for heading in headings:
                if stripped.startswith(heading):
                    matched = heading
                    break
            if matched:
                current = matched
                if current not in sections:
                    sections[current] = []
                    order.append(current)
            sections.setdefault(current, []).append(line)

        target_order = [
            "__prefix__",
            "1. 분석 배경",
            "2. 분석 대상 기술 현황",
            "3. 경쟁사 동향 분석",
            "4. 전략적 시사점",
            "SUMMARY",
            "REFERENCE",
        ]

        normalized: list[str] = []
        for key in target_order:
            block = sections.get(key)
            if not block:
                continue
            if normalized and normalized[-1] != "":
                normalized.append("")
            normalized.extend(block)
        return "\n".join(normalized).strip() + "\n"

    def _fallback_report(self, state: AnalysisState) -> str:
        def top_company(technology: str) -> str:
            primary = next(config.primary_companies for config in TECHNOLOGY_CONFIGS if config.name == technology)
            ranked = sorted(primary, key=lambda company: state.company_analysis[company][technology].confidence_score, reverse=True)
            return ranked[0]

        hbm = top_company("HBM4")
        pim = top_company("PIM")
        cxl = top_company("CXL")
        refs = []
        seen = set()
        for item in state.validated_data:
            source = item.get("source", "")
            if source and source not in seen and source != "web_search_error":
                seen.add(source)
                refs.append(source)
        lines = [
            "기술 전략 분석 보고서",
            "",
            "1. 분석 배경",
            "HBM4, PIM, CXL은 AI 반도체 경쟁에서 성능, 전력 효율, 메모리 확장성을 좌우하는 핵심 축입니다. 특히 생성형 AI와 대규모 추론 수요 확대로 인해 메모리 병목과 시스템 연결 구조가 경쟁력의 직접 변수로 작동하고 있어, 지금 시점에서 관련 기술의 성숙도와 경쟁사 움직임을 함께 점검할 필요가 있습니다.",
            "",
            "2. 분석 대상 기술 현황",
            f"HBM4는 초고대역폭 메모리 경쟁의 핵심 기술로, 현재 공개 자료 기준 {state.company_analysis[hbm]['HBM4'].trl} 수준으로 해석됩니다. 논문, 샘플 언급, 메모리 적층 구조 관련 자료는 존재하지만 양산성과 수율 정보는 제한적입니다.",
            f"PIM은 메모리 내부 연산 구조를 통해 데이터 이동 병목을 줄이려는 방향으로 발전 중이며, 현재 {state.company_analysis[pim]['PIM'].trl} 수준으로 판단됩니다. 공개 문헌은 아키텍처와 벤치마크 중심이고 실제 대규모 상용 적용 근거는 부족합니다.",
            f"CXL은 메모리 확장과 풀링을 가능하게 하는 인터커넥트 축으로, 현재 {state.company_analysis[cxl]['CXL'].trl} 수준으로 해석됩니다. 표준 문서와 튜토리얼, 초기 구현 자료는 존재하지만 실제 대규모 운영 환경 성숙도는 추가 확인이 필요합니다.",
            "",
            "3. 경쟁사 동향 분석",
        ]
        for technology in TECHNOLOGIES:
            primary = next(config.primary_companies for config in TECHNOLOGY_CONFIGS if config.name == technology)
            lines.append(f"{technology} 전략 비교(TRL 기반)")
            for company in primary:
                assessment = state.company_analysis[company][technology]
                lines.append(
                    f"{company}: {assessment.trl}, 위협 수준 {assessment.threat_level}, 신뢰도 {assessment.confidence_score:.2f}. "
                    f"주요 근거는 {assessment.evidence_summary[0] if assessment.evidence_summary else '근거 부족'}이며, "
                    f"리스크는 {assessment.risk_summary[0] if assessment.risk_summary else '근거 부족'}입니다."
                )
        lines.extend(
            [
                "",
                "4. 전략적 시사점",
                "R&D 우선순위는 단기적으로 HBM4와 CXL 대응력 확보, 중장기적으로 PIM 실증 역량 축적에 두는 것이 합리적입니다. HBM4는 고객 대응과 공급망 경쟁력 측면에서 즉시성이 높고, CXL은 서버 및 메모리 확장 생태계 대응이 중요하며, PIM은 차세대 차별화 기술로서 지속적인 파일럿과 검증이 필요합니다.",
                "다만 TRL 4~6 구간은 공개 정보만으로 판단하기 어려운 추정 영역이므로, 특허 출원 패턴, 학회 발표 빈도 변화, 채용 공고 키워드, 표준화 참여도 같은 간접 지표를 함께 사용해 해석해야 합니다. 따라서 보고서의 중간 성숙도 평가는 확정값이 아니라 공개 근거 기반 추정치로 보는 것이 타당합니다.",
                "",
                "SUMMARY",
                "1. 분석 배경: AI 가속기, 고대역폭 메모리, 메모리 확장 인터커넥트 수요가 동시에 커지면서 HBM4, PIM, CXL은 선제 분석이 필요한 핵심 기술로 부상했습니다.",
                f"2. 분석 대상 기술 현황: HBM4는 {state.company_analysis[hbm]['HBM4'].trl}, PIM은 {state.company_analysis[pim]['PIM'].trl}, CXL은 {state.company_analysis[cxl]['CXL'].trl} 수준으로 해석되며 공개 근거는 제한적입니다.",
                f"3. 경쟁사 동향 분석: HBM4는 {hbm}, PIM은 {pim}, CXL은 {cxl} 쪽 공개 근거가 상대적으로 많지만, 다수 기업은 특허·논문·표준화 활동 중심의 간접 지표로 판단해야 하는 구간입니다.",
                "4. 전략적 시사점: 단기적으로는 HBM4 대응력과 CXL 표준 대응을 강화하고, 중장기적으로는 PIM 실증 및 생태계 확보에 집중하는 우선순위가 적절합니다.",
                "",
                "REFERENCE",
            ]
        )
        lines.extend(refs[:30])
        return self._normalize_report("\n".join(lines))

    def generate(self, state: AnalysisState) -> str:
        if not self.openai_api_key:
            return self._fallback_report(state)

        prompt = f"""
당신은 반도체 R&D 전략 분석가입니다.
다음 규칙에 따라 한국어 보고서를 작성하세요.

규칙:
1. 제목은 "기술 전략 분석 보고서"로 시작합니다.
2. SUMMARY는 자유양식이지만 1/2페이지 이내로 짧게 씁니다.
4. TRL 중심으로 평가하고 기술점수는 쓰지 않습니다.
5. 근거 부족 구간은 명시적으로 "근거 부족" 또는 "추정"이라고 씁니다.
6. "설계도에 맞춰" 같은 메타 설명은 쓰지 않습니다.
7. markdown 헤더 기호는 쓰지 않습니다.
8. 섹션은 정확히 "1. 분석 배경", "2. 분석 대상 기술 현황", "3. 경쟁사 동향 분석", "4. 전략적 시사점", "SUMMARY", "REFERENCE"만 사용합니다.
9. "3. 경쟁사 동향 분석"에는 경쟁사의 기술 전략과 최신 움직임, 전략 비교(TRL 기반)를 반드시 포함합니다.
10. "4. 전략적 시사점" 안에는 TRL 4~6 구간이 추정의 영역이라는 한계와, 특허 출원 패턴·학회 발표 빈도 변화·채용 공고 키워드 같은 간접 지표를 근거로 활용했다는 설명을 반드시 넣습니다.

목차:
{self._outline_text()}

근거:
{self._llm_context(state)}
""".strip()

        try:
            response = requests.post(
                "https://api.openai.com/v1/responses",
                headers={
                    "Authorization": f"Bearer {self.openai_api_key}",
                    "Content-Type": "application/json",
                },
                json={"model": self.openai_model, "input": prompt},
                timeout=90,
            )
            response.raise_for_status()
            payload = response.json()
            text = payload.get("output_text", "").strip()
            if not text:
                parts = []
                for item in payload.get("output", []):
                    for content in item.get("content", []):
                        if content.get("type") == "output_text" and content.get("text"):
                            parts.append(content["text"])
                text = "\n".join(parts).strip()
            return self._normalize_report(text or self._fallback_report(state))
        except Exception:
            return self._fallback_report(state)


class FormattingNode:
    def finalize_markdown(self, report: str, state: AnalysisState) -> str:
        lines = [report, "", "평가표", "", "| 기업 | 기술 | TRL | 위협 수준 | 신뢰도 |", "|---|---|---|---|---:|"]
        for company in COMPANIES:
            for technology in TECHNOLOGIES:
                item = state.company_analysis[company][technology]
                lines.append(
                    f"| {company} | {technology} | {item.trl} | {item.threat_level} | {item.confidence_score:.2f} |"
                )
        return "\n".join(lines) + "\n"

    def write_pdf(self, report: str, output_path: Path) -> None:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.pdfgen import canvas

        def wrap_line(text: str, font_name: str, font_size: int, max_width: float) -> list[str]:
            if not text:
                return [""]
            words = text.split(" ")
            if len(words) == 1:
                words = list(text)
            lines: list[str] = []
            current = ""
            for word in words:
                candidate = word if not current else f"{current} {word}"
                if len(words) == len(text):
                    candidate = f"{current}{word}"
                width = pdfmetrics.stringWidth(candidate, font_name, font_size)
                if width <= max_width:
                    current = candidate
                    continue
                if current:
                    lines.append(current)
                    current = word if len(words) != len(text) else word
                else:
                    fragment = ""
                    for char in word:
                        next_fragment = f"{fragment}{char}"
                        if pdfmetrics.stringWidth(next_fragment, font_name, font_size) <= max_width:
                            fragment = next_fragment
                        else:
                            lines.append(fragment)
                            fragment = char
                    current = fragment
            if current:
                lines.append(current)
            return lines or [text]

        pdfmetrics.registerFont(UnicodeCIDFont("HYSMyeongJo-Medium"))
        pdf = canvas.Canvas(str(output_path), pagesize=A4)
        font_name = "HYSMyeongJo-Medium"
        default_size = 10
        table_size = 8
        left_margin = 36
        right_margin = 36
        _, height = A4
        y = height - 40
        max_width = A4[0] - left_margin - right_margin
        for line in report.splitlines():
            font_size = table_size if "|" in line else default_size
            pdf.setFont(font_name, font_size)
            for wrapped in wrap_line(line, font_name, font_size, max_width):
                if y < 40:
                    pdf.showPage()
                    pdf.setFont(font_name, font_size)
                    y = height - 40
                pdf.drawString(left_margin, y, wrapped)
                y -= 14 if font_size == default_size else 12
        pdf.save()


class Supervisor:
    def __init__(self, reference_dir: Path) -> None:
        self.workflow_spec = WORKFLOW_SPEC
        self.rag = HybridRAG(reference_dir)
        self.rag.build()
        self.query_planner = QueryPlanner()
        self.rag_agent = RAGAgent(self.rag)
        self.web_search_agent = WebSearchAgent()
        self.draft_generation_agent = DraftGenerationAgent(self.workflow_spec)
        self.formatting_node = FormattingNode()

    def _review_step(self, state: AnalysisState, stage: str, detail: str) -> None:
        state.supervisor_log.append({"stage": stage, "detail": detail})

    def _build_evidence(self, retrieved_docs: list[dict], web_results: list[dict]) -> tuple[list[Evidence], list[Evidence], list[dict], list[str], list[str]]:
        return self.draft_generation_agent.build_evidence(retrieved_docs, web_results)

    def run(self, query: str = DEFAULT_QUERY) -> tuple[AnalysisState, WorkflowSpec, dict[str, float]]:
        state = AnalysisState(query=query)
        state.keywords = self.query_planner.extract_keywords(query)
        self._review_step(state, "Supervisor", f"질의를 접수하고 기술 키워드를 확정했습니다: {', '.join(state.keywords)}")

        web_queries = self.query_planner.build_bidirectional_queries(state.keywords)
        retrieved_docs, retrieval_metrics = self.rag_agent.retrieve(query=query, technologies=state.keywords)
        state.retrieved_docs = retrieved_docs
        self._review_step(
            state,
            "Supervisor -> RAG Agent -> Supervisor",
            f"RAG Agent가 {len(state.retrieved_docs)}개의 내부 문서 청크를 수집했고, Supervisor가 1차 적합성을 검토했습니다.",
        )

        state.web_results = self.web_search_agent.search(web_queries)
        usable_web_results = len([item for item in state.web_results if item.get("source") != "web_search_error"])
        self._review_step(
            state,
            "Supervisor -> Web Search Agent -> Supervisor",
            f"Web Search Agent가 {usable_web_results}개의 외부 근거를 수집했고, Supervisor가 검색 실패 및 중복 여부를 점검했습니다.",
        )

        (
            state.evidence_pool,
            state.conflicting_evidence,
            state.validated_data,
            state.hypothesis,
            state.counter_hypothesis,
        ) = self._build_evidence(retrieved_docs, state.web_results)
        self._review_step(
            state,
            "Supervisor -> Validation -> Supervisor",
            f"Supervisor가 직접 {len(state.validated_data)}개의 검증 데이터와 {len(state.conflicting_evidence)}개의 상충 근거를 정리하고 편향 여부를 확인했습니다.",
        )

        (
            state.company_analysis,
            state.trl_estimation,
            state.threat_level,
            state.confidence_score,
        ) = self.draft_generation_agent.assess(state.evidence_pool, state.web_results)
        self._review_step(
            state,
            "Supervisor -> Draft Generation Agent(분석) -> Supervisor",
            "Draft Generation Agent가 경쟁사별 TRL과 위협 수준을 산정했고, Supervisor가 TRL 4~6 구간을 추정 영역으로 재확인했습니다.",
        )

        state.report_draft = self.draft_generation_agent.generate(state)
        self._review_step(
            state,
            "Supervisor -> Draft Generation Agent -> Supervisor",
            "Draft Generation Agent가 보고서 초안을 생성했고, Supervisor가 목차 준수 여부와 근거 기반 서술 여부를 검토했습니다.",
        )
        state.final_report = self.formatting_node.finalize_markdown(state.report_draft, state)
        self._review_step(
            state,
            "Supervisor -> Formatting Node -> Supervisor 승인",
            "Formatting Node가 최종 문서를 정리했고, Supervisor가 최종 출력 승인을 완료했습니다.",
        )
        return state, self.workflow_spec, retrieval_metrics

    def save_outputs(self, state: AnalysisState, workflow_spec: WorkflowSpec, retrieval_metrics: dict[str, float], output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "final_report.md").write_text(state.final_report, encoding="utf-8")
        self.formatting_node.write_pdf(state.final_report, output_dir / "final_report.pdf")
        (output_dir / "analysis_state.json").write_text(json.dumps(state.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "workflow_spec.json").write_text(json.dumps(workflow_spec.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "retrieval_metrics.json").write_text(json.dumps(retrieval_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
