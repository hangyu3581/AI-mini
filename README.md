# Semiconductor R&D Strategy Agent

설계도 PDF와 보고서 목차 PDF를 기준으로 구현한 Mini Project입니다.

구성 기준:

- 설계도: `AI_Agent를_이용한_반도체_RD_전략.pdf`
- 보고서 목차: `보고서_목차.pdf`
- RAG 데이터: `reference/` 내부 PDF
- 웹 검색: `.env` 기반 실제 검색
- 임베딩 모델: 오픈소스 `sentence-transformers/all-MiniLM-L6-v2`

실행:

```bash
cd /Users/skax/workspace/AI-mini
source .venv/bin/activate
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

출력:

- `output/final_report.md`
- `output/final_report.pdf`
- `output/analysis_state.json`
- `output/design_outline.json`
- `output/report_outline.json`
- `output/retrieved_chunks.json`
