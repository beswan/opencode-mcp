# opencode-mcp v0.7.1

로컬 `opencode` CLI(`~/.opencode/bin/opencode`)와 구독 모델(`zai-coding-plan/*`, `alibaba-token-plan/*`, `opencode-go/*`, `deepseek/*`)을 Antigravity의 네이티브 서브에이전트·Swarm 코디네이터 허브처럼 연동하는 무의존성(Stdlib-only) Python MCP 서버입니다.

## 주요 특징 (v0.7.1)

1. **Antigravity Coordinator 허브 통제 파라미터 & 병렬 쓰기 가드**
   - `tier = "auto" | "heavy" | "lightweight"`: 코디네이터가 모델 ID를 외우지 않아도 체급을 직접 지시합니다. 특히 `tier="heavy"`는 다중 에이전트 50% 경량 강제 비율을 코디네이터 재량으로 해제합니다.
   - `provider` / `exclude_providers`: 특정 구독 공급자(`zai-coding-plan`, `alibaba-token-plan` 등)를 지정하거나 배제합니다.
   - **병렬 `build` Worktree 가드**: Git 저장소에서 `group` 지정 또는 동시 실행 워커가 있는 상태로 `agent="build"`를 실행할 때 `worktree=true`가 없으면 차단(`worktree_required_for_parallel_build`)해 메인 워킹트리 충돌을 방지합니다(`allow_shared_working_tree=true`로 명시적 해제 가능).

2. **백그라운드 0-토큰 자동 폴백 + 영속 디스크 캐시 + Swarm 핸드오프 도구**
   - `auto_fallback=true`가 `run_in_background=true`에서도 동작해, Turn 1이 429·할당량 초과 등 재시도 가능한 0-토큰 오류로 실패하면 동일 `worker_id`를 유지한 채 대체 모델/공급자로 최대 2회 자동 전환합니다(`fallback_history` 추적).
   - `opencode_workers`에 **`action="diff"`**(변경 통계·커밋·제한 패치 조회), **`action="cleanup"`**(완료 worktree 정리, `delete_branch=false` 기본값 + `main`/`master`/`develop`/기준 브랜치 보호), **`compact=true` / `only_completed=true`**(코디네이터 컨텍스트 절약 폴링)를 지원하며, 전용 `_wait_executor`(16 스레드)로 `wait` 장기 폴링이 `opencode_run` 및 제어 호출을 블로킹하지 않습니다.
   - `~/.local/state/opencode-mcp/`에 `catalog_cache.json`·`usage_cache.json`(60초 TTL, 바이너리 `cache_key` 검증, `0600`) 및 파일 락 기반 `cooldowns.json`을 영속화합니다.

3. **요일·시간대 오프피크 지원 + 매니저 점수판 (`aa_sync.py` + `routing_policy.toml`)**
   - `discount_windows`가 `days`(`"weekdays"`, `"weekends"`, `["mon".."sun"]`)와 `label`을 지원해 Z.ai 평일 KST 19:00~15:00 + 주말 종일 0.5× 오프피크를 정확히 반영합니다(`opencode_models`/`opencode_health`에 활성 할인 표시).
   - **매니저 점수판(`opencode_models`)**: 구세대·비활성 모델은 기본 숨김(`include_disabled=false`) 처리하고, 현재 사용 가능한 최신 세대 모델의 체급(`lightweight`/`heavy`), 모달리티, [Artificial Analysis](https://artificialanalysis.ai/) **8개 업무 축**(`coding`, `agentic`, `reasoning`, `knowledge`, `professional`, `multimodal`, `speed`, `long_context`), **AA-PersonalityBench 9개 성격·소통 축**(`expressiveness`, `organization`, `informativeness`, `transparency`, `warmth`, `conviction`, `imagination`, `slop`, `conciseness`), 역할별 1위 모델(`role_leaders`)을 즉시 노출해 매니저 모델이 직접 `model`을 지정할 수 있습니다.
   - **조건부 출력 다양성(`selection_strategy = "conditional"`, `diversity_sampling_mode = "softmax"`)**: 일반 코딩·터미널·리서치·기획·추론 작업은 기본적으로 최고점 전문가 1위(`deterministic`)를 선택하고, 다음 4가지 조건 중 하나에 해당할 때만 상위 점수 `70%` 이상(`diversity_min_score_ratio = 0.70`) 풀에서 `softmax`(`softmax_temperature = 50.0`, 또는 `power` 모드 `score_exponent = 2.5`) 확률로 랜덤 샘플링합니다.
     1. 명시적 `diversify=true` 지정
     2. 발산·검증 기본 역할(`role = "review"` 또는 `"creative"`, `diversify_by_default = true`)
     3. 비판/창작 스타일(`style = "critical"` 또는 `"creative"`)
     4. 프롬프트(펜스 코드블록 제외) 또는 `group` 라벨의 다각도·브레인스토밍·토론·장단점/대안 비교·교차 검증 의도 감지 (`diversify=false`로 언제든 끌 수 있음)
   - **다중 에이전트 경량 모델 최소 50% 강제 (`min_multi_agent_lightweight_ratio = 0.50`)**: 동일 작업(`group` 또는 같은 작업 디렉터리 내 병렬 실행)에 2개 이상 에이전트를 투입할 때는 결정적·확률적 모드 구분 없이 최소 50%를 경량 모델(`lightweight = true`)에서 선택하도록 원자적 코호트 추적(`_cohort_lock` + `WorkerRegistry`)으로 보장합니다.
   - 동기화 캐시: `~/.local/state/opencode-mcp/aa_benchmarks.json` (`0600`). 수동 갱신은 `python3 ~/workspace/opencode-mcp/aa_sync.py --sync` 또는 `opencode_models(refresh_benchmarks=true)`로 실행합니다.

4. **선언형 모델·구독 라우팅 (`~/.config/opencode-mcp/routing_policy.toml`)**
   - `version = 2` (기존 `version = 1` 단일 `score` TOML과 100% 하위 호환: v1은 기존처럼 `deterministic` 동작)를 지원하며 구독 추가/해지·과금 방식(`flat` / `shared_quota` / `payg`)·허용/차단 목록·심야 할인 시간대·ZDR 여부·타임아웃 임계값을 TOML에서 직접 수정합니다.
   - 파일 변경(`st_ino`, `st_mtime_ns`, `st_size`)을 자동 감지해 무중단 핫 리로드되며, 문법 오류 시 직전 정상 설정(Last-Known-Good)을 유지하고 `opencode_health`에 경고를 표시합니다.
   - 참고 예시 파일: [routing_policy.example.toml](routing_policy.example.toml)

5. **종량제(`payg`) 사용 전 확인 게이트**
   - `deepseek/*` 같은 종량제 모델을 직접 이름 지정해 호출하거나 정액제 플랜이 모두 소진되었을 때 즉시 실행하지 않고 `payg_confirmation_required`를 반환해 사용자에게 먼저 사용 여부를 확인하도록 안내합니다. 사용자가 승인하면 `allow_payg=true`로 실행할 수 있습니다.

6. **비동기 자동 승격 + 충분한 행(Hang) 타임아웃**
   - Antigravity MCP 클라이언트의 180초 RPC 제한에 걸려 작업이 날아가지 않도록, 동기 `opencode_run`이 `160초`를 넘기면 에러로 죽이지 않고 백그라운드 워커(`worker_id`)로 자연스럽게 승격해 반환합니다.
   - 이후 `opencode_workers(action="wait", worker_id=..., wait_seconds=120)`로 폴링해 이어받으며, 실제 무활동(`inactivity_timeout_seconds`, 기본 20분) 또는 전체 상한(`timeout_seconds`, 기본 30분) 초과 시에만 서버 API(`POST /api/session/{id}/interrupt`)와 프로세스 그룹 정리를 함께 수행합니다.

7. **교차 모델 검증 & 보안 격리**
   - `exclude_family` / `exclude_models`: 동일 계열 또는 특정 모델을 배제해 이질 모델 교차 검증(`review`)을 강제합니다.
   - `worktree` / `worktree_name`: 병렬 쓰기 작업을 Git worktree로 격리합니다.
   - `untrusted_context`: 외부 원문을 엔티티 이스케이프 + 랜덤 nonce 블록으로 격리하고 읽기 전용 에이전트(`plan`/`explore`)만 허용합니다.

## 제공 도구 (5종)

- **`opencode_run`**: 매니저 직접 모델 지정(`model`) 또는 역할·체급(`tier`)·공급자(`provider`/`exclude_providers`) 기반 라우팅, 병렬 `build` worktree 가드, `diversify` 조건부 출력 다양성 샘플링, 동기/백그라운드 `auto_fallback`, `session_id` 이어받기·`fork`.
- **`opencode_workers`**: 비동기 워커 관리(`status`, `wait`, `list`, `send` FIFO 대기열, `diff` Git 패치 조회, `cleanup` worktree/브랜치 정리, `interrupt`, `kill`, `compact`/`only_completed` 컨텍스트 절약, `blind` 익명 평가 모드).
- **`opencode_models`**: 매니저 성능 점수판(활성 최신 모델·체급·AA 업무/성격 점수·`role_leaders`·활성 할인 창), `include_disabled=true` 비활성 모델 조회, `count`·`diversify` 다중 에이전트 코호트 시뮬레이션(`batch_preview`), `refresh_benchmarks=true` 라이브 동기화.
- **`opencode_sessions`**: 디렉터리별 세션 `list`(`include_archived=true` 기본 지원 — 커서 페이지네이션 + `session list` 병합), `inspect`(`--sanitize`), `delete` (`sestelegram*` 봇 세션 보호).
- **`opencode_health`**: OpenCode CLI/서비스 상태, `routing_policy.toml` 및 `aa_benchmarks.json` 로드 상태, 활성 할인 창, OpenCode Go 실시간 사용량, 실행 중 워커 및 쿨다운 현황.

## 환경 변수 설정

- **`OPENCODE_MCP_STATE_DIR`**: 워커 스풀/락, `catalog_cache.json`, `usage_cache.json`, `cooldowns.json` 저장 디렉터리 (기본값 `~/.local/state/opencode-mcp`).
- **`OPENCODE_MCP_DEFAULT_MODELS`**: 기본 모델 우선 후보 목록(쉼표 구분 `provider/model` 오버라이드).
- **`OPENCODE_MCP_PROVIDER_PRIORITY`**: 베어 모델명 매칭 및 모델 목록 정렬 시 공급자 우선순위(쉼표 구분).
- **`OPENCODE_MCP_RESERVED_SESSION_PREFIX`**: 기본 `sestelegram` 보호 접두사에 추가로 차단할 예약 세션 접두사 목록(쉼표 구분).
- **`OPENCODE_MCP_AA_SLUGS_FILE`**: Artificial Analysis 모델 슬러그 매핑(`KNOWN_SLUG_OVERRIDES`)에 병합할 추가 JSON/TOML 파일 경로.
- **`OPENCODE_MCP_RUN_LIVE_TESTS`**: `"1"` 설정 시 실제 로컬 `opencode` CLI 및 `~/.config` 대상 라이브 통합 테스트까지 실행.

## 테스트 및 등록

```bash
python3 ~/workspace/opencode-mcp/aa_sync.py --sync
# 오프라인 단위·모의 테스트 실행 (라이브 통합 테스트는 기본 스킵)
python3 -m unittest discover -s ~/workspace/opencode-mcp -v
# 실제 로컬 opencode CLI·~/.config 기반 라이브 통합 테스트 실행
OPENCODE_MCP_RUN_LIVE_TESTS=1 python3 -m unittest discover -s ~/workspace/opencode-mcp -v
agy mcp add opencode ~/.local/bin/opencode-mcp-server
agy mcp list
```
