# client — Streamlit 채팅 화면

해운(shipping) PDF 문서를 근거로 답하는 RAG Q&A 서비스의 채팅 화면입니다.
화면은 검색기·모델을 직접 불러오지 않고, API 서버(`main.py`, FastAPI)에 질문을 보내 답을 받습니다.

> 개발 환경 세팅(uv, `.env`), 서버 실행, 평가 방법은 저장소 맨 위 [README.md](../README.md)를 보세요.

---

## 1. 실행

API 서버가 먼저 떠 있어야 합니다. 명령은 저장소 맨 위 폴더에서 실행합니다.

```bash
uv run python main.py                    # 1) API 서버 (0.0.0.0:8000)
uv run streamlit run client/client.py    # 2) 채팅 화면
```

| `.env` 값 | 설명 |
|---|---|
| `RAG_API_URL` | 질문을 보낼 백엔드 주소 (기본 `http://127.0.0.1:8000`) |
| `RAG_API_KEY` | 백엔드 접속 키. 서버와 같은 값을 `X-API-Key`로 보냅니다 (OpenAI 키와 별개) |
| `RAG_API_TIMEOUT` | 응답 대기 시간(초, 기본 600) |

`.env`는 커밋하지 않습니다. **API 키는 절대 커밋하거나 채팅에 붙여 넣지 마세요.**

---

## 2. 화면에서 고르는 것

사이드바의 **검색 설정**에서 고릅니다.

| 항목 | 값 |
|---|---|
| 데이터셋(난이도) | Shipping · Basic / Intermediate / Advanced |
| 검색 방식 | 기본 검색(naive) / 통합 검색(hybrid) / 통합 검색 + 재정렬(hybrid_rerank) |
| 페이지 전체 참고 | 켜면 찾은 문단·표를 그 쪽 전체 원문으로 바꿔 답변에 넣습니다 (`page_context`) |

- 데이터셋을 바꾸면 그 난이도의 **추천 검색 방식이 자동으로 골라지고** "(추천)" 표시가 붙습니다. 직접 바꾸면 그 값을 씁니다.
  추천 값은 `client.py`의 `RECOMMENDED_MODE`에서 정합니다 (지금은 세 난이도 모두 hybrid).
- 서버 쪽 검색은 retrieval_b를 쓰고, 난이도별 최종 문맥 수(basic 10 / intermediate 5 / advanced 8)는 서버(`src/rag_service/pipeline/chain.py`)가 정합니다.
- 최근 5턴 대화를 같이 보내 짧은 후속 질문에도 이어서 답합니다.
- `/query?stream=true`(SSE)로 진행 단계와 답변 미리보기를 받다가, 마지막에 검사가 끝난 최종 답변을 받습니다.
- 답변 아래 "참고 문서 확인" 칸에서 출처(파일명, 페이지, 원문)를, 그 아래에서 요청 ID를 볼 수 있습니다.

---

## 3. 파일

| 파일 | 내용 |
|---|---|
| `client.py` | 채팅 화면 |
| `style.css` | 화면 모양 (`.streamlit/config.toml`과 함께) |
| `client_test*.py` | 검색 비교·문맥 수 등 개인 실험용 화면 (서비스 화면과 별개) |

---

## 4. 자주 겪는 문제

| 증상 | 해결 |
|---|---|
| 연결 오류 | API 서버(`main.py`)가 떠 있는지, `RAG_API_URL`이 맞는지 확인하세요. |
| 401 | `RAG_API_KEY`가 서버와 같은지 확인하세요. |
| 429 | 서버의 동시 처리 한도(`RAG_MAX_CONCURRENT_REQUESTS`)를 넘었습니다. 잠시 뒤 다시 보내세요. |
| 서버 시작 직후 응답이 없음 | 서버가 시작할 때 검색 자원을 미리 준비합니다(`RAG_WARMUP_*`). 준비가 끝날 때까지 기다리세요. |
