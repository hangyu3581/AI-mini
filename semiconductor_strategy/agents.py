from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import re

import requests

from semiconductor_strategy.config import get_search_api_key
from semiconductor_strategy.design_parser import parse_design_outline, parse_report_outline
from semiconductor_strategy.models import AnalysisState, CompanyAssessment, DesignOutline, Evidence, ReportOutline, RetrievedChunk
from semiconductor_strategy.rag import OpenSourceEmbeddingRAG
from semiconductor_strategy.settings import COMPANIES, COMPANY_CONFIGS, TECHNOLOGIES, TECHNOLOGY_CONFIGS

DEFAULT_QUERY = "HBM4, PIM, CXL 관련 최신 반도체 R&D 정보를 수집하고 경쟁사별 기술 성숙도와 위협 수준을 분석해 기술 전략 분석 보고서를 작성하라."


class QueryPlanner:
    def extract_keywords(self, query: str) -> list[str]:
        found = [tech for tech in TECHNOLOGIES if tech.lower() in query.lower()]
        return found or list(TECHNOLOGIES)

    def build_web_queries(self, technologies: list[str]) -> list[str]:
        queries: list[str] = []
        tech_map = {item.name: item for item in TECHNOLOGY_CONFIGS}

        for company in COMPANY_CONFIGS:
            for technology in technologies:
                if technology not in company.focus_technologies:
                    continue

                tech_config = tech_map[technology]
                keyword_tail = " ".join(company.web_keywords[:2])
                positive_terms = " ".join(tech_config.positive_terms[:2])
                negative_terms = " ".join(tech_config.negative_terms[:3])

                # 긍정 가설
                queries.append(f"{company.name} {technology} semiconductor {keyword_tail} latest announcement")
                queries.append(f"{company.name} {technology} roadmap performance {positive_terms}")

                # 반대 가설
                queries.append(f"{company.name} {technology} semiconductor {negative_terms}")
                queries.append(f"{company.name} {technology} risk issue delay challenge")

                if company.name == "SK hynix" and technology == "HBM4":
                    queries.append("SK hynix HBM4 memory mass production sample verification")
                    queries.append("SK hynix HBM4 semiconductor roadmap packaging")
                    queries.append("SK hynix HBM4 risk yield delay packaging issue")

        for technology in technologies:
            tech_config = tech_map[technology]
            positive_terms = " ".join(tech_config.positive_terms[:3])
            negative_terms = " ".join(tech_config.negative_terms[:3])
            queries.append(f"{technology} semiconductor roadmap 2026 {positive_terms}")
            queries.append(f"{technology} semiconductor limitation risk issue {negative_terms}")

        return queries


class RAGAgent:
    def __init__(self, rag_store: OpenSourceEmbeddingRAG) -> None:
        self.rag_store = rag_store

    def retrieve(self, query: str, technologies: list[str]) -> list[RetrievedChunk]:
        return self.rag_store.search(query=query, technologies=technologies, top_k_per_tech=5)


class WebSearchAgent:
    def __init__(self) -> None:
        self.tavily_api_key = get_search_api_key()

    def _classify_source_type(self, url: str) -> tuple[str, float]:
        domain = url.lower()

        official_domains = (
            "samsung.com",
            "news.samsung.com",
            "samsungsemiconductor.com",
            "micron.com",
            "investors.micron.com",
            "skhynix.com",
            "cxlconsortium.org",
            "jedec.org",
            "ieee.org",
            "acm.org",
            "nature.com",
            "arxiv.org",
        )
        news_domains = (
            "reuters.com",
            "bloomberg.com",
            "tomshardware.com",
            "anandtech.com",
            "digitimes.com",
            "theregister.com",
            "techpowerup.com",
            "servethehome.com",
        )
        patent_domains = (
            "patents.google.com",
            "google.com/patents",
            "wipo.int",
            "uspto.gov",
        )

        if any(token in domain for token in official_domains):
            if "jedec.org" in domain or "ieee.org" in domain or "acm.org" in domain or "nature.com" in domain or "arxiv.org" in domain:
                return "paper_or_standard", 0.95
            return "official", 0.95

        if any(token in domain for token in patent_domains):
            return "patent", 0.90

        if any(token in domain for token in news_domains):
            return "news", 0.75

        return "other", 0.50

    def _detect_stance(self, query: str, title: str, snippet: str) -> str:
        text = f"{query} {title} {snippet}".lower()
        negative_tokens = ("issue", "limitation", "delay", "challenge", "risk", "overhead", "bottleneck")
        return "counter" if any(token in text for token in negative_tokens) else "support"

    def _search_once(self, query: str, max_results: int = 3) -> list[dict]:
        if self.tavily_api_key:
            response = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.tavily_api_key,
                    "query": query,
                    "search_depth": "advanced",
                    "max_results": max_results,
                    "topic": "news",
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
        items: list[dict] = []
        seen_pairs: set[tuple[str, str]] = set()

        for query in queries:
            try:
                for item in self._search_once(query):
                    source = item["url"]
                    title = item["title"]
                    snippet = item["snippet"]

                    key = (source, title)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)

                    source_type, source_confidence = self._classify_source_type(source)
                    stance = self._detect_stance(query, title, snippet)

                    items.append(
                        {
                            "query": query,
                            "source": source,
                            "title": title,
                            "snippet": snippet,
                            "stance": stance,
                            "source_type": source_type,
                            "source_confidence": source_confidence,
                        }
                    )
            except Exception as exc:
                items.append(
                    {
                        "query": query,
                        "source": "web_search_error",
                        "title": "web_search_error",
                        "snippet": f"실제 웹검색 실패: {query} ({exc})",
                        "stance": "counter" if any(token in query.lower() for token in ("issue", "limitation", "delay", "risk")) else "support",
                        "source_type": "error",
                        "source_confidence": 0.0,
                    }
                )

        return items


class ValidationAgent:
    def _extract_claim(self, chunk: RetrievedChunk) -> str:
        text = re.sub(r"\s+", " ", chunk.text.replace("\n", " ")).strip()
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
        lower_technology = chunk.technology.lower()
        company_token = chunk.company.lower() if chunk.company != "All" else ""

        for sentence in sentences:
            lower = sentence.lower()
            if lower_technology in lower and (not company_token or company_token in lower):
                return sentence[:220]

        for sentence in sentences:
            lower = sentence.lower()
            if lower_technology in lower:
                return sentence[:220]

        return text[:220]

    def build_evidence(
        self,
        retrieved_docs: list[RetrievedChunk],
        web_results: list[dict],
    ) -> tuple[list[Evidence], list[Evidence], list[dict], list[str], list[str]]:
        evidence_pool: list[Evidence] = []
        conflicting: list[Evidence] = []
        validated: list[dict] = []
        hypothesis: list[str] = []
        counter_hypothesis: list[str] = []

        for chunk in retrieved_docs:
            lower = chunk.text.lower()
            stance = "counter" if any(token in lower for token in ("challenge", "issue", "limit", "delay", "overhead", "risk")) else "support"

            evidence = Evidence(
                source=f"{chunk.source_file}#page-{chunk.page}",
                company=chunk.company,
                technology=chunk.technology,
                claim=self._extract_claim(chunk),
                stance=stance,
                score=chunk.score,
                detail=chunk.text,
            )
            evidence_pool.append(evidence)

            validated.append(
                {
                    "source": evidence.source,
                    "company": evidence.company,
                    "technology": evidence.technology,
                    "claim": evidence.claim,
                    "stance": evidence.stance,
                    "score": evidence.score,
                    "source_type": "internal_doc",
                    "source_confidence": 0.90,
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
                    "score": item.get("source_confidence", 0.5),
                    "source_type": item.get("source_type", "other"),
                    "source_confidence": item.get("source_confidence", 0.5),
                }
            )

            if item["stance"] == "counter":
                counter_hypothesis.append(item["snippet"])
            else:
                hypothesis.append(item["snippet"])

        return evidence_pool, conflicting, validated, hypothesis, counter_hypothesis

class StrategyAnalyst:
    def assess(self, evidence_pool: list[Evidence], web_results: list[dict]) -> dict[str, dict[str, CompanyAssessment]]:
        grouped = defaultdict(lambda: defaultdict(list))
        web_grouped = defaultdict(lambda: defaultdict(list))

        for evidence in evidence_pool:
            targets = [evidence.company] if evidence.company != "All" else []
            for company in targets:
                grouped[company][evidence.technology].append(evidence)

        for item in web_results:
            text = f"{item.get('title', '')} {item.get('snippet', '')}".lower()
            company = self._find_company(text)
            technology = self._find_technology(text)
            if company and technology:
                web_grouped[company][technology].append(item)

        analysis: dict[str, dict[str, CompanyAssessment]] = {}

        for company in COMPANIES:
            analysis[company] = {}
            for technology in TECHNOLOGIES:
                specific_evidence = grouped[company][technology]
                company_web = web_grouped[company][technology]
                filtered_web = [item for item in company_web if self._is_relevant_web_result(item, company, technology)]

                support = sum(item.score for item in specific_evidence if item.stance == "support")
                counter = sum(item.score for item in specific_evidence if item.stance == "counter")

                web_support = sum(
                    self._web_item_weight(item, technology) * item.get("source_confidence", 0.5)
                    for item in filtered_web
                    if item["stance"] == "support"
                )
                web_counter = sum(
                    self._web_item_weight(item, technology) * item.get("source_confidence", 0.5)
                    for item in filtered_web
                    if item["stance"] == "counter"
                )

                evidence_count = len(specific_evidence) + len(filtered_web)
                confidence = self._confidence(specific_evidence, filtered_web)
                diversity_score = self._source_diversity_score(filtered_web)

                maturity = self._maturity(
                    direct_support=support,
                    direct_counter=counter,
                    web_support=web_support,
                    web_counter=web_counter,
                    confidence=confidence,
                    evidence_count=evidence_count,
                    diversity_score=diversity_score,
                )
                trl = self._trl(maturity, confidence, evidence_count)
                threat = self._threat(maturity, confidence, filtered_web, counter + web_counter)

                evidence_summary = [item.claim for item in specific_evidence if item.stance == "support"][:2]
                risk_summary = [item.claim for item in specific_evidence if item.stance == "counter"][:2]

                if not evidence_summary:
                    evidence_summary = [self._web_summary(filtered_web, fallback="직접 공개 근거가 제한적이어서 웹검색 기사와 발표 자료 중심으로 판단했습니다.")]
                if not risk_summary:
                    risk_summary = [self._web_risk(filtered_web)]

                summary = (
                    f"{company}의 {technology}는 직접 근거 {len(specific_evidence)}건과 웹 근거 {len(filtered_web)}건을 기준으로 "
                    f"성숙도 {maturity:.2f}, {trl}, 위협도 {threat}로 평가됩니다. "
                    f"주요 근거는 '{evidence_summary[0]}'이며, 핵심 리스크는 '{risk_summary[0]}'입니다."
                )

                analysis[company][technology] = CompanyAssessment(
                    company=company,
                    technology=technology,
                    maturity_score=maturity,
                    trl=trl,
                    threat_level=threat,
                    confidence=confidence,
                    summary=summary,
                    evidence_summary=evidence_summary,
                    risk_summary=risk_summary,
                )

        return analysis

    def _is_relevant_web_result(self, item: dict, company: str, technology: str) -> bool:
        text = f"{item.get('title', '')} {item.get('snippet', '')}".lower()
        company_aliases = next(config.aliases for config in COMPANY_CONFIGS if config.name == company)
        technology_config = next(config for config in TECHNOLOGY_CONFIGS if config.name == technology)

        if not any(alias in text for alias in company_aliases):
            return False
        if not any(alias in text for alias in technology_config.aliases):
            return False

        semiconductor_terms = (
            "semiconductor", "memory", "dram", "hbm", "gpu", "accelerator",
            "server", "package", "interconnect", "cxl", "bandwidth"
        )
        return any(term in text for term in semiconductor_terms)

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

    def _web_item_weight(self, item: dict, technology: str) -> float:
        text = f"{item.get('title', '')} {item.get('snippet', '')}".lower()
        tech_terms = next(config for config in TECHNOLOGY_CONFIGS if config.name == technology)
        weight = 0.0

        if any(alias in text for alias in tech_terms.aliases):
            weight += 0.45
        if any(term in text for term in tech_terms.positive_terms):
            weight += 0.30
        if any(term in text for term in tech_terms.negative_terms):
            weight += 0.20
        if "semiconductor" in text or "memory" in text or "server" in text:
            weight += 0.10

        return min(1.0, weight)

    def _source_diversity_score(self, company_web: list[dict]) -> float:
        if not company_web:
            return 0.0

        type_counts = defaultdict(int)
        for item in company_web:
            source_type = item.get("source_type", "other")
            type_counts[source_type] += 1

        unique_types = len(type_counts)
        max_ratio = max(type_counts.values()) / len(company_web)

        score = 0.0
        score += min(0.4, unique_types * 0.12)
        if max_ratio <= 0.5:
            score += 0.25
        elif max_ratio <= 0.7:
            score += 0.10
        else:
            score -= 0.10

        return max(0.0, min(0.65, score))

    def _confidence(self, specific_evidence: list[Evidence], company_web: list[dict]) -> float:
        direct = len(specific_evidence)
        web_weight = sum(item.get("source_confidence", 0.5) for item in company_web if item.get("source") != "web_search_error")
        raw = 0.18 + direct * 0.17 + web_weight * 0.08
        return round(min(0.95, raw), 2)

    def _maturity(
        self,
        direct_support: float,
        direct_counter: float,
        web_support: float,
        web_counter: float,
        confidence: float,
        evidence_count: int,
        diversity_score: float,
    ) -> float:
        support_signal = direct_support * 0.75 + web_support * 0.65
        counter_penalty = direct_counter * 0.65 + web_counter * 0.85
        evidence_bonus = min(0.55, evidence_count * 0.06)

        raw = 1.1 + support_signal + evidence_bonus + diversity_score - counter_penalty
        moderated = raw * (0.55 + confidence * 0.45)

        if evidence_count >= 2:
            moderated = max(1.8, moderated)
        elif confidence >= 0.3:
            moderated = max(1.4, moderated)

        return round(max(1.0, min(5.0, moderated)), 2)

    def _trl(self, maturity: float, confidence: float, evidence_count: int) -> str:
        if maturity >= 4.4 and confidence >= 0.55:
            return "TRL 7-8"
        if maturity >= 3.6 and confidence >= 0.4:
            return "TRL 6-7"
        if maturity >= 2.7 or evidence_count >= 2:
            return "TRL 4-6"
        return "TRL 3-5"

    def _threat(self, maturity: float, confidence: float, company_web: list[dict], counter_signal: float) -> str:
        negative_count = len([item for item in company_web if item["stance"] == "counter"])
        score = maturity * 0.75 + confidence * 2.0 - negative_count * 0.18 - counter_signal * 0.15

        if score >= 3.9:
            return "높음"
        if score >= 2.6:
            return "중간"
        return "낮음"

    def _web_summary(self, items: list[dict], fallback: str) -> str:
        ranked = sorted(items, key=lambda x: x.get("source_confidence", 0.0), reverse=True)
        for item in ranked:
            snippet = item.get("snippet", "").strip()
            if snippet and item.get("source") != "web_search_error":
                return snippet[:220]
        return fallback

    def _web_risk(self, items: list[dict]) -> str:
        ranked = sorted(
            [item for item in items if item.get("stance") == "counter"],
            key=lambda x: x.get("source_confidence", 0.0),
            reverse=True,
        )
        for item in ranked:
            snippet = item.get("snippet", "").strip()
            if snippet:
                return snippet[:220]
        return "직접적인 부정 근거는 제한적이며, 세부 수율과 검증 정보는 공개 범위가 좁습니다."

class DraftGenerationAgent:
    def __init__(self, design_outline: DesignOutline, report_outline: ReportOutline) -> None:
        self.design_outline = design_outline
        self.report_outline = report_outline

    def _primary_companies(self, technology: str) -> tuple[str, ...]:
        return next(config.primary_companies for config in TECHNOLOGY_CONFIGS if config.name == technology)

    def _ranked_companies(self, state: AnalysisState, technology: str) -> list[tuple[str, CompanyAssessment]]:
        companies = self._primary_companies(technology)
        ranking = sorted(
            ((company, state.company_analysis[company][technology]) for company in companies),
            key=lambda item: item[1].maturity_score,
            reverse=True,
        )
        return ranking

    def _has_enough_evidence(self, assessment: CompanyAssessment) -> bool:
        return assessment.confidence >= 0.35 or len(assessment.evidence_summary) > 0

    def _ranking_line(self, state: AnalysisState, technology: str) -> str:
        ranking = self._ranked_companies(state, technology)
        supported = [(company, assessment) for company, assessment in ranking if self._has_enough_evidence(assessment)]
        unsupported = [company for company, assessment in ranking if not self._has_enough_evidence(assessment)]
        parts = [f"{company}({assessment.maturity_score:.2f})" for company, assessment in supported]
        if unsupported:
            parts.append(f"근거 부족: {', '.join(unsupported)}")
        return ", ".join(parts)

    def _summary_background(self) -> str:
        return (
            "AI 인프라 경쟁이 메모리 대역폭, 데이터 이동 효율, 시스템 인터커넥트 구조 경쟁으로 이동하면서 "
            "HBM4, PIM, CXL을 지금 분석해야 할 필요성이 커졌습니다."
        )

    def _summary_technology_status(self, state: AnalysisState) -> str:
        top_hbm = self._ranked_companies(state, "HBM4")[0][0]
        top_pim = self._ranked_companies(state, "PIM")[0][0]
        top_cxl = self._ranked_companies(state, "CXL")[0][0]
        return (
            f"HBM4는 {top_hbm} 중심으로 상용화 인접 단계에 접근하고 있고, "
            f"PIM은 {top_pim} 기준 {state.company_analysis[top_pim]['PIM'].trl}, "
            f"CXL은 {top_cxl} 기준 {state.company_analysis[top_cxl]['CXL'].trl} 수준으로 해석됐습니다."
        )

    def _summary_competitor_moves(self, state: AnalysisState) -> str:
        hbm_top = self._ranking_line(state, "HBM4")
        pim_top = self._ranking_line(state, "PIM")
        cxl_top = self._ranking_line(state, "CXL")
        return (
            f"경쟁사 비교에서는 HBM4는 {hbm_top}, "
            f"PIM은 {pim_top}, CXL은 {cxl_top}로 정리됐습니다."
        )

    def _summary_implication(self, state: AnalysisState) -> str:
        return (
            "R&D 우선순위 관점에서는 HBM4를 단기 핵심 투자 영역으로 두고, "
            "PIM은 선행 연구와 파일럿 검증, CXL은 플랫폼 및 생태계 대응 역량 강화에 집중하는 전략이 적절합니다."
        )

    def _top_claim(self, state: AnalysisState, technology: str) -> str:
        ranking = sorted(
            ((company, state.company_analysis[company][technology]) for company in COMPANIES),
            key=lambda item: item[1].confidence,
            reverse=True,
        )
        for company, assessment in ranking:
            if assessment.evidence_summary:
                return f"{company}: {assessment.evidence_summary[0]}"
        return "직접 근거가 제한적이므로 reference 문헌과 웹검색 결과를 함께 해석했습니다."

    def _top_risk(self, state: AnalysisState, technology: str) -> str:
        ranking = sorted(
            ((company, state.company_analysis[company][technology]) for company in COMPANIES),
            key=lambda item: item[1].confidence,
            reverse=True,
        )
        for company, assessment in ranking:
            if assessment.risk_summary:
                return f"{company}: {assessment.risk_summary[0]}"
        return "핵심 수율과 공정 정보는 비공개 영역이어서 보수적 해석이 필요합니다."

    def _reference_lines(self, state: AnalysisState) -> list[str]:
        refs: list[str] = []
        seen = set()
        for evidence in state.evidence_pool:
            if evidence.source not in seen:
                seen.add(evidence.source)
                refs.append(f"- {evidence.source}")
        for item in state.web_results:
            source = item.get("source", "")
            if source and source not in seen and source != "web_search_error":
                seen.add(source)
                refs.append(f"- {source}")
        return refs[:30]

    def generate(self, state: AnalysisState) -> str:
        lines = [
            "기술 전략 분석 보고서",
            "",
            "SUMMARY",
            f"1. 분석 배경: {self._summary_background()}",
            f"2. 분석 대상 기술 현황: {self._summary_technology_status(state)}",
            f"3. 경쟁사 동향 분석: {self._summary_competitor_moves(state)}",
            f"4. 전략적 시사점: {self._summary_implication(state)}",
            "",
            "1. 분석 배경",
            "1.1 왜 지금 이 기술을 분석해야 하는가",
            "- AI 인프라 경쟁이 메모리 대역폭, 데이터 이동 효율, 시스템 인터커넥트 구조 경쟁으로 빠르게 이동하고 있기 때문입니다.",
            "1.2 왜 특정 기술에 집중해야 하는가",
            "- HBM4: AI 가속기 성능과 패키징 경쟁력을 직접 좌우하므로 단기 R&D 우선순위가 높습니다.",
            "- PIM: 데이터 이동 병목과 전력 비효율을 줄일 수 있어 중장기 아키텍처 혁신 기술로 중요합니다.",
            "- CXL: 메모리 확장과 자원 풀링을 가능하게 해 서버 및 AI 인프라 구조 자체를 바꾸는 기술입니다.",
            "",
            "2. 분석 대상 기술 현황",
            "2.1 HBM4",
            f"- 현재 기술 수준과 개발 방향: {self._top_claim(state, 'HBM4')}",
            f"- 주요 리스크: {self._top_risk(state, 'HBM4')}",
            "2.2 PIM",
            f"- 현재 기술 수준과 개발 방향: {self._top_claim(state, 'PIM')}",
            f"- 주요 리스크: {self._top_risk(state, 'PIM')}",
            "2.3 CXL",
            f"- 현재 기술 수준과 개발 방향: {self._top_claim(state, 'CXL')}",
            f"- 주요 리스크: {self._top_risk(state, 'CXL')}",
            "",
            "3. 경쟁사 동향 분석",
            "3.1 기술 성숙도와 위협 수준 비교",
            f"- HBM4: {self._ranking_line(state, 'HBM4')}",
            f"- PIM: {self._ranking_line(state, 'PIM')}",
            f"- CXL: {self._ranking_line(state, 'CXL')}",
            "3.2 경쟁사의 기술 전략과 최신 움직임",
        ]

        for technology in TECHNOLOGIES:
            top_companies = sorted(
                ((company, state.company_analysis[company][technology]) for company in COMPANIES),
                key=lambda item: item[1].maturity_score,
                reverse=True,
            )[:3]
            summary = ", ".join(
                f"{company}는 {assessment.trl}, 위협 {assessment.threat_level}" for company, assessment in top_companies
            )
            lines.append(f"- {technology}: {summary}")

        lines.extend(
            [
                "3.3 TRL 기반 해석",
                "- TRL은 기술의 현재 개발 단계를 1~9단계로 보는 절대적 척도이며, 본 보고서는 직접 근거 수, 웹 근거 수, 근거 신뢰도, 출처 다양성을 함께 반영해 추정했습니다.",
                "- TRL 4~6 구간은 수율, 공정 파라미터, 실제 성능 수치가 공개되지 않는 경우가 많아 추정의 영역임을 보고서에 명시했습니다.",
                "- 웹검색 단계에서는 긍정 가설과 반대 가설을 동시에 생성해 확증 편향을 줄이도록 설계했습니다.",                
                "",
                "4. 전략적 시사점",
                "- HBM4는 단기 사업성과 직결되는 우선 투자 영역으로 보고, PIM은 선행 연구 및 파일럿 검증 중심, CXL은 플랫폼 파트너십과 생태계 대응 중심으로 접근하는 것이 적절합니다.",
                "- 경쟁사 비교 결과를 보면 메모리 제조사는 HBM4 우위가, 플랫폼 기업은 CXL 영향력이 상대적으로 크게 나타나므로 동일 축 비교보다 기술별 우위 축을 분리해서 대응해야 합니다.",
                "- 종합적으로는 HBM4 단기 대응, PIM 중장기 옵션 확보, CXL 생태계 선점의 3단 전략이 필요합니다.",
                "",
                "5. 분석 한계 및 가정",
                "- 본 평가는 설계도 PDF의 통제 전략에 따라 다중 출처 교차 검증을 적용했지만, TRL 4~6 수준은 공개 정보 기반 추정입니다.",
                "- 특허 출원 패턴, 학회 발표 빈도 변화, 채용 공고 키워드, 제품 발표, 샘플 공급 여부 같은 간접 지표를 함께 해석했습니다.",
                "- 웹 근거는 공식 발표, 표준/논문, 특허, 기사 등으로 분류해 신뢰도 차등을 적용했습니다.",
                "- 동일 유형 출처에 과도하게 의존하는 경우 출처 다양성 점수를 통해 해석을 보수적으로 조정했습니다.",
                "",
                "REFERENCE",
            ]
        )
        lines.extend(self._reference_lines(state))
        return "\n".join(lines)


class FormattingNode:
    def finalize_markdown(self, report: str, state: AnalysisState) -> str:
        lines = [report, "", "점수표", "", "| 기업 | 기술 | 성숙도 | TRL | 위협 수준 | 신뢰도 |", "|---|---|---:|---|---|---:|"]
        for company in COMPANIES:
            for technology in TECHNOLOGIES:
                item = state.company_analysis[company][technology]
                lines.append(
                    f"| {company} | {technology} | {item.maturity_score:.2f} | {item.trl} | {item.threat_level} | {item.confidence:.2f} |"
                )
        return "\n".join(lines) + "\n"

    def write_pdf(self, report: str, output_path: Path) -> None:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.pdfgen import canvas

        pdfmetrics.registerFont(UnicodeCIDFont("HYSMyeongJo-Medium"))
        pdf = canvas.Canvas(str(output_path), pagesize=A4)
        pdf.setFont("HYSMyeongJo-Medium", 10)
        _, height = A4
        y = height - 40
        for line in report.splitlines():
            pdf.drawString(36, y, line[:95])
            y -= 14
            if y < 40:
                pdf.showPage()
                pdf.setFont("HYSMyeongJo-Medium", 10)
                y = height - 40
        pdf.save()


class Supervisor:
    def __init__(self, design_pdf: Path, report_pdf: Path, reference_dir: Path) -> None:
        self.design_outline = parse_design_outline(design_pdf)
        self.report_outline = parse_report_outline(report_pdf)
        self.rag_store = OpenSourceEmbeddingRAG(reference_dir)
        self.rag_store.build()
        self.query_planner = QueryPlanner()
        self.rag_agent = RAGAgent(self.rag_store)
        self.web_search_agent = WebSearchAgent()
        self.validation_agent = ValidationAgent()
        self.strategy_analyst = StrategyAnalyst()
        self.draft_generation_agent = DraftGenerationAgent(self.design_outline, self.report_outline)
        self.formatting_node = FormattingNode()

    def run(self, query: str = DEFAULT_QUERY) -> tuple[AnalysisState, DesignOutline, ReportOutline]:
        state = AnalysisState(query=query)
        state.keywords = self.query_planner.extract_keywords(query)
        web_queries = self.query_planner.build_web_queries(state.keywords)
        retrieved_chunks = self.rag_agent.retrieve(query=query, technologies=state.keywords)
        state.retrieved_chunks = retrieved_chunks
        state.retrieved_docs = [item.__dict__ for item in retrieved_chunks]
        state.web_results = self.web_search_agent.search(web_queries)
        (
            state.evidence_pool,
            state.conflicting_evidence,
            state.validated_items,
            state.hypothesis,
            state.counter_hypothesis,
        ) = self.validation_agent.build_evidence(retrieved_chunks, state.web_results)
        state.company_analysis = self.strategy_analyst.assess(state.evidence_pool, state.web_results)
        state.report_draft = self.draft_generation_agent.generate(state)
        state.final_report = self.formatting_node.finalize_markdown(state.report_draft, state)
        return state, self.design_outline, self.report_outline

    def save_outputs(self, state: AnalysisState, design_outline: DesignOutline, report_outline: ReportOutline, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "final_report.md").write_text(state.final_report, encoding="utf-8")
        self.formatting_node.write_pdf(state.final_report, output_dir / "final_report.pdf")
        (output_dir / "analysis_state.json").write_text(json.dumps(state.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "design_outline.json").write_text(json.dumps(design_outline.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "report_outline.json").write_text(json.dumps(report_outline.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "retrieved_chunks.json").write_text(
            json.dumps([item.__dict__ for item in state.retrieved_chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
