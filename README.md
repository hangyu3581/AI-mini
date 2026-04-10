# Subject
AI Agent를 활용한 반도체 R&D 전략 분석

HBM4, PIM, CXL 기술을 대상으로 내부 PDF 자료와 외부 웹 자료를 함께 수집하고, 경쟁사별 기술 성숙도와 위협 수준을 TRL 관점에서 비교해 전략 보고서를 생성하는 프로젝트이다. Supervisor 중심 워크플로우를 기반으로 RAG Agent, Web Search Agent, Draft Generation Agent가 협력하여 근거 기반 분석 결과를 산출한다.

## Overview
- Objective : HBM4, PIM, CXL 관련 최신 반도체 R&D 정보를 수집하고 경쟁사별 기술 수준 및 위협 수준을 분석하여 전략 보고서를 생성
- Method : PDF 기반 Hybrid RAG, 웹검색, Supervisor 검증, Draft Agent 기반 TRL 분석 및 보고서 생성
- Tools : OpenAI API, BGE-M3, Tavily/DuckDuckGo, ReportLab

## Features
- PDF 자료 기반 정보 추출
  예: `reference/` 폴더의 논문, 로드맵, 기술 문서
- 웹 기반 최신 정보 수집
  예: 기사, 기술문서, whitepaper, 학술 페이지
- Hybrid Retrieval 기반 내부 문서 검색
  Dense + BM25 + Cross-encoder reranker
- 경쟁사별 TRL 기반 기술 성숙도 및 위협 수준 분석
- Markdown/PDF 전략 보고서 자동 생성
- 확증 편향 방지 전략 : 양방향 검색 쿼리, 반대 근거 수집, Supervisor 검증, 상충 근거 기록

## Tech Stack

| Category   | Details |
|------------|---------|
| Framework  | Python |
| Workflow   | Supervisor-driven multi-agent pipeline |
| LLM        | OpenAI Responses API |
| Retrieval  | Dense + BM25 Hybrid Retrieval, Cross-encoder Reranker, Hit Rate@K, MRR |
| Embedding  | BAAI/bge-m3 |
| Search     | Tavily API, DuckDuckGo fallback |
| Parsing    | pypdf |
| Reporting  | ReportLab |

## Agents

- Supervisor: 전체 흐름 통제, 검증 데이터 정리, 상충 근거 및 편향 점검
- RAG Agent: 내부 PDF 문서 검색 및 관련 청크 선별
- Web Search Agent: 최신 기사, 논문, whitepaper, 기술문서 검색 및 선별
- Draft Generation Agent: 경쟁사 분석, TRL/위협 수준 판단, 보고서 초안 작성
- Formatting Node: Markdown 및 PDF 결과물 생성

## Architecture

                          ┌───────────────┐
                          │   User Query  │
                          └──────┬────────┘
                                 │
                                 ▼
                         ┌───────────────┐
                         │  Supervisor   │
                         └──────┬────────┘
        ┌───────────────────────┼────────────────────────┐
        │                       │                        │
        ▼                       ▼                        ▼
┌───────────────┐     ┌──────────────────┐     ┌────────────────────────┐
│   RAG Agent   │     │ Web Search Agent │     │ Draft Generation Agent │
└──────┬────────┘     └────────┬─────────┘     └──────────┬─────────────┘
       │                       │                          │
       │ 관련문서 반환         │ 외부정보 반환              │ 보고서 생성
       │ 검증 요청             │ 검증 요청                  │
       └──────────────┬────────┴──────────────┬───────────┘
                      │                       │
                      ▼                       ▼
                 ┌────────────────────────────────┐
                 │        Supervisor (검증)        │
                 │  - 데이터 검증                 │
                 │  - 보고서 생성 요청            │
                 └──────────────┬─────────────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │   Formatting Node    │
                     │   (PDF 변환)         │
                     └──────────┬───────────┘
                                │
                                ▼
                         ┌───────────────┐
                         │      END      │
                         └───────────────┘

User Query  
→ Supervisor  
→ RAG Agent  
→ Supervisor  
→ Web Search Agent  
→ Supervisor  
→ Supervisor Validation  
→ Supervisor  
→ Draft Generation Agent  
→ Supervisor  
→ Formatting Node  
→ Supervisor 승인  
→ END

## Directory Structure

```text
AI-mini/
├── reference/                # RAG용 PDF 문서
├── semiconductor_strategy/   # Agent, retrieval, config, model 로직
├── output/                   # 보고서 및 분석 결과 저장
├── .env                      # API 키 설정
├── main.py                   # 실행 진입점
├── requirements.txt          # 의존성
└── README.md
```

## Contributors

- 김한규 : all
