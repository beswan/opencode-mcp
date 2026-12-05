# opencode-mcp v0.4.0

로컬 `opencode` CLI(`/home/user/.opencode/bin/opencode`)와 구독 모델(`alibaba-token-plan/*`, `opencode-go/*`, `deepseek/*`)을 Antigravity의 네이티브 서브에이전트처럼 연동하는 무의존성(Stdlib-only) Python MCP 서버입니다.

## 주요 특징 (v0.4.0)

1. **점수 비례 확률적 다차원 라우팅 + 다중 에이전트 경량 모델 50% 할당 (`aa_sync.py` + `routing_policy.toml`)**
   - [Artificial Analysis](https://artificialanalysis.ai/)에서 수집한 **8개 업무 축**(`coding`, `agentic`, `reasoning`, `knowledge`, `professional`, `multimodal`, `speed`, `long_context`)과 **AA-PersonalityBench 9개 성격·소통 축**(`expressiveness`, `organization`, `informativeness`, `transparency`, `warmth`, `conviction`, `imagination`, `slop`, `conciseness`)을 결합해 후보별 총점을 산출합니다.
   - `selection_strategy = "proportional"` (기본값)에서는 최고점 단일 모델에만 고정하지 않고 **후보별 점수 비례 확률**(`score^score_exponent`, 기본 `1.0`)로 랜덤 샘플링합니다. (`dedupe_same_model = true`로 동일 모델 ID 중복 클론은 상위 1개만 후보에 포함합니다.)
   - 동일 작업(`group` 또는 같은 작업 디렉터리 내 병렬 실행)에 여러 에이전트를 투입할 때는 **`min_multi_agent_lightweight_ratio = 0.50`** 규칙에 따라 누적/동시 투입 에이전트의 **최소 50%가 경량 모델(`lightweight = true`)** 풀에서 선택되도록 원자적 코호트 추적(`_cohort_lock` + `WorkerRegistry`)으로 강제합니다.
   - 10개 역할(`coding`, `terminal`, `research`, `review`, `planning`, `writing`, `fast`, `multimodal`, `reasoning`, `creative`)과 6개 성격 프리셋(`structured`, `concise`, `expressive`, `critical`, `factual`, `creative`)을 지원하며, `role`·`style` 생략 시 프롬프트(한국어/영어) 및 첨부 파일 모달리티에서 자동 추론합니다.
   - 동기화 캐시: `~/.local/state/opencode-mcp/aa_benchmarks.json` (`0600`). 수동 갱신은 `python3 /home/user/workspace/opencode-mcp/aa_sync.py --sync` 또는 `opencode_models(refresh_benchmarks=true)`로 실행합니다.

2. **선언형 모델·구독 라우팅 (`~/.config/opencode-mcp/routing_policy.toml`)**
   - `version = 2` (기존 `version = 1` 단일 `score` TOML과 100% 하위 호환: v1은 기존처럼 `deterministic` 동작)를 지원하며 구독 추가/해지·과금 방식(`flat` / `shared_quota` / `payg`)·허용/차단 목록·심야 할인 시간대·ZDR 여부·타임아웃 임계값을 TOML에서 직접 수정합니다.
   - 파일 변경(`st_ino`, `st_mtime_ns`, `st_size`)을 자동 감지해 무중단 핫 리로드되며, 문법 오류 시 직전 정상 설정(Last-Known-Good)을 유지하고 `opencode_health`에 경고를 표시합니다.
   - 참고 예시 파일: [routing_policy.example.toml](routing_policy.example.toml)

3. **종량제(`payg`) 사용 전 확인 게이트**
   - `deepseek/*` 같은 종량제 모델을 직접 이름 지정해 호출하거나 정액제 플랜이 모두 소진되었을 때 즉시 실행하지 않고 `payg_confirmation_required`를 반환해 사용자에게 먼저 사용 여부를 확인하도록 안내합니다. 사용자가 승인하면 `allow_payg=true`로 실행할 수 있습니다.

4. **비동기 자동 승격 + 충분한 행(Hang) 타임아웃**
   - Antigravity MCP 클라이언트의 180초 RPC 제한에 걸려 작업이 날아가지 않도록, 동기 `opencode_run`이 `160초`를 넘기면 에러로 죽이지 않고 백그라운드 워커(`worker_id`)로 자연스럽게 승격해 반환합니다.
   - 이후 `opencode_workers(action="wait", worker_id=..., wait_seconds=120)`로 폴링해 이어받으며, 실제 무활동(`inactivity_timeout_seconds`, 기본 20분) 또는 전체 상한(`timeout_seconds`, 기본 30분) 초과 시에만 서버 API(`POST /api/session/{id}/interrupt`)와 프로세스 그룹 정리를 함께 수행합니다.

5. **교차 모델 검증 & 보안 격리**
   - `exclude_family` / `exclude_models`: 동일 계열 또는 특정 모델을 배제해 이질 모델 교차 검증(`review`)을 강제합니다.
   - `worktree` / `worktree_name`: 병렬 쓰기 작업을 Git worktree로 격리합니다.
   - `untrusted_context`: 외부 원문을 엔티티 이스케이프 + 랜덤 nonce 블록으로 격리하고 읽기 전용 에이전트(`plan`/`explore`)만 허용합니다.

## 제공 도구 (5종)

- **`opencode_run`**: 동기/비동기(`run_in_background`) 실행, `role`·`style`·프롬프트 기반 다차원 확률 라우팅, 다중 에이전트 50% 경량 할당, `exclude_models`, `effort` 하향 클램프, `session_id` 이어받기·`fork`.
- **`opencode_workers`**: 비동기 워커 관리(`status`, `wait`, `list`, `send` FIFO 대기열, `interrupt`, `kill`, `blind` 익명 평가 모드).
- **`opencode_models`**: 구독 모델 목록, AA 업무·성격 점수, 선택 확률(`candidate_probabilities`), `count` 기반 다중 에이전트 코호트 시뮬레이션(`batch_preview`), `refresh_benchmarks=true` 라이브 동기화.
- **`opencode_sessions`**: 디렉터리별 세션 `list`, `inspect`, `delete` (`sestelegram*` 봇 세션 보호).
- **`opencode_health`**: OpenCode CLI/서비스 상태, `routing_policy.toml` 및 `aa_benchmarks.json` 로드 상태, OpenCode Go 실시간 사용량, 실행 중 워커 및 쿨다운 현황.

## 테스트 및 등록

```bash
python3 /home/user/workspace/opencode-mcp/aa_sync.py --sync
python3 -m unittest discover -s /home/user/workspace/opencode-mcp -v
agy mcp add opencode /home/user/.local/bin/opencode-mcp-server
agy mcp list
```
