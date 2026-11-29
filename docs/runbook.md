# 런북: 0단계 시제품 `trainer-proto`

0단계 시제품(`prototype/`)의 명령줄 도구 `trainer-proto`를 설치하고, 원어민 음성과 녹음을 비교하고, 실제 녹음으로 0단계 검증을 하는 절차다.

- 관련 문서: [설계 문서](design.md), [시제품 README](../prototype/README.md), [시험용 합성 음성](../testdata/synthetic/README.md)
- 대상 버전: `trainer-proto 0.1.0`

## 1. 한눈에 보기

| 하고 싶은 일 | 명령 | 절차 |
|---|---|---|
| 설치하고 확인하기 | `pip install -e "prototype[dev]"`, `trainer-proto synth --no-plot` | [2](#2-설치) |
| 원어민 구간 고르기 | `trainer-proto analyze` | [4.1](#41-원어민-구간-고르기) |
| 내 녹음 비교하기 | `trainer-proto compare` | [4.2](#42-내-녹음-비교하기) |
| 실제 녹음으로 0단계 검증하기 | `trainer-proto evaluate` | [4.3](#43-실제-녹음으로-0단계-검증하기) |
| 기준값 조정하기 | `--set`, `--config`, `trainer-proto config` | [4.4](#44-기준값-조정하기) |
| 합성기를 고친 뒤 | `trainer-proto make-testdata` | [4.5](#45-합성기를-고친-뒤) |
| 피치를 Praat와 대조하기 | `trainer-proto praat-check` | [4.6](#46-피치를-praat와-대조하기) |
| 문제가 생겼을 때 | | [6](#6-문제-해결) |

## 2. 설치

### 2.1 준비물

- Python 3.10 이상
- 그림의 한글을 보려면 한글 글꼴. Linux는 `sudo apt install fonts-nanum`, macOS와 Windows는 기본 글꼴로 대개 충분하다.
- 선택: [ffmpeg](https://ffmpeg.org/). 있으면 m4a, aac, webm, 영상 파일도 자동으로 변환해 읽는다(3.2).
- 선택: Praat 대조(`praat-check`)를 하려면 `praat-parselmouth`

### 2.2 설치

저장소 최상위에서 가상 환경을 만들고, 시제품을 편집 가능 모드(`-e`)로 설치한다.

```bash
cd language-trainer
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e "prototype[dev]"        # Praat 대조까지: pip install -e "prototype[dev,praat]"
```

- `-e`로 설치하면 코드를 고쳐도 다시 설치할 필요가 없다. `make-testdata`도 저장소의 `testdata/synthetic`을 기본 위치로 찾는다.
- 설치하지 않고 쓸 수도 있다. `cd prototype && pip install -r requirements.txt` 후 `trainer-proto` 대신 `python -m trainer_proto`로 실행한다.

### 2.3 설치 확인

```bash
trainer-proto --version            # trainer-proto 0.1.0
trainer-proto synth --no-plot      # 마지막 줄: 통과 30 / 30 (약 7초)
python -m pytest prototype         # 73 passed (약 25초. ffmpeg가 없으면 4개는 건너뜀)
```

## 3. 명령 요약

`trainer-proto <명령> -h`로 명령마다 옵션을 볼 수 있다.

| 명령 | 하는 일 | 주요 옵션 |
|---|---|---|
| `analyze 원어민` | 원어민 구간의 음절 번호, 쉼, 고칠 수 있는 경계를 보여 준다 | `--ref-start`, `--ref-end`, `--bounds`, `--json`, `--no-plot`, `--out` |
| `compare 원어민 녹음 [녹음 ...]` | 녹음을 원어민 구간과 비교한다. 여러 개면 요약표도 보여 준다 | `--tonal`, `--ref-start`, `--ref-end`, `--bounds`, `--json`, `--no-plot`, `--no-save`, `--out` |
| `evaluate manifest.json` | manifest에 적은 녹음으로 시험 행렬(설계 13.1)을 돌린다 | `--json`, `--no-plot`, `--no-save`, `--out` |
| `synth` | 합성 음성으로 시험 행렬을 돌린다. 파라미터를 바꾼 뒤 회귀 확인용 | `--no-plot`, `--out` |
| `make-testdata` | `testdata/synthetic`을 다시 만든다 | `--out` |
| `config` | 모든 파라미터와 현재 값을 보여 준다 | `--json` |
| `praat-check 파일` | 피치 추출 결과를 Praat와 대조한다 | |

`make-testdata`를 뺀 모든 명령은 파라미터를 바꾸는 `--set 이름=값`(여러 번 가능)과 `--config 파일.json`을 받는다(4.4).

### 3.1 종료 코드

| 코드 | 뜻 |
|---|---|
| 0 | 성공. `evaluate`, `synth`는 모든 항목 통과 |
| 1 | 시험 실패. `evaluate`, `synth`에서 통과하지 못한 항목이 있다 |
| 2 | 입력 오류. 파일 없음, 읽을 수 없는 오디오, 잘못된 인자·파라미터·manifest |
| 3 | 비교하지 않음. `compare`에서 품질 검사나 정렬 신뢰도를 통과하지 못한 녹음이 있다 |
| 130 | Ctrl+C로 중단 |

알림(구간 경계 제안, 원어민 음원 품질 등)과 오류는 표준 오류로, 결과는 표준 출력으로 나간다. `--json`을 주면 표준 출력에는 JSON만 남는다.

### 3.2 입력 오디오

| 형식 | 읽는 방법 |
|---|---|
| wav, flac, ogg, opus, mp3, aiff, caf 등 | 바로 읽는다 (libsndfile) |
| m4a, aac, webm, mp4, mov 등 | ffmpeg가 있으면 자동으로 변환해 읽는다. 아이폰 음성 메모 같은 휴대폰 녹음도 그대로 쓸 수 있다 |

- **자동 변환:** 바로 읽지 못하는 파일은 ffmpeg로 임시 wav(32비트 실수, 원래 표본 주파수)로 바꿔 읽는다. 표준 오류로 `알림: ffmpeg로 변환해서 읽었어요: 파일 이름`을 내고, 같은 파일은 한 번만 변환한다.
- **ffmpeg 찾기:** PATH에서 찾는다. PATH에 없으면 환경 변수 `TRAINER_PROTO_FFMPEG`에 실행 파일 경로를 준다.
- **로컬 파일만:** ffmpeg에는 로컬 파일만 열도록 제한을 건다(`-protocol_whitelist file`). URL은 읽지 않는다(설계 2장 C1).
- **압축 음원:** 시험용 합성 음성 32개를 모두 64 kbps AAC m4a로 바꿔도 시험 행렬 30개가 모두 통과했다. 그래도 0단계 녹음은 가능하면 원본 품질로 받는 게 좋다.
- **내부 변환:** 스테레오는 평균해 모노로 만들고, 16 kHz로 바꿔 분석한다.
- **원어민 구간 길이:** 문장 하나 정도로 고른다(설계상 최대 15초). 긴 파일은 `--ref-start`, `--ref-end`(초)로 자른다.

### 3.3 출력 파일

| 명령 | 파일 |
|---|---|
| `analyze` | `<out>/<원어민 이름>_reference.png` |
| `compare` | `<out>/<녹음 이름>.json`, `.png` |
| `evaluate` | `<out>/<항목 이름>.json`, `.png` (이름에 `/`가 있으면 하위 폴더) |
| `synth` | `<out>/<문장>/<시나리오>.wav`, `.json`, `.png` |

- **JSON 구조:** 설계 11장의 `CompareResult`와 같다: `quality`, `alignment`, `intonation`, `syllables`, `rhythm`, `stress`, `pauses`, `flags`.
- **`flags` 항목:** `kind`, `message`, `syllable`, `ref_time`, `user_time`(초), `detail`이 있다.
- **음절 번호:** JSON의 `syllable`은 0부터 센다. 화면 문구와 그림의 음절 번호, manifest의 `target_syllable`은 1부터 센다.

## 4. 작업 절차

### 4.1 원어민 구간 고르기

1. 구간을 대략 정해 분석한다.
   ```bash
   trainer-proto analyze native.mp3 --ref-start 12.3 --ref-end 15.8
   ```
2. "구간 시작(…초)이 말소리 중간이에요. …초(무음)로 옮기면…" 알림이 나오면 제안한 시간으로 고친다. 단어 중간에서 잘린 구간은 정렬을 흐트러뜨린다.
3. 출력된 음절 수가 들리는 음절 수와 맞는지 확인한다. 그림(`out/<이름>_reference.png`)에서 숫자는 음절 번호, 회색 띠는 쉼, 빨간 점은 음절 중심이다.
4. 경계가 틀렸으면 출력 마지막의 `경계 (--bounds에 그대로 쓸 수 있어요): …` 줄을 복사해 고친 뒤 `--bounds`로 준다.
   - 시간은 구간 시작 기준이다.
   - 음절 n개면 경계는 n+1개다. 쉼 구간은 음절에서 저절로 빠진다.
   - manifest에서는 `syllable_bounds`(숫자 목록)로 준다.

### 4.2 내 녹음 비교하기

```bash
trainer-proto compare native.mp3 take1.wav take2.wav --ref-start 12.3 --ref-end 15.8 --tonal
```

- 성조 언어(중국어, 태국어, 베트남어 등)면 `--tonal`을 붙인다.
- 녹음을 여러 개 주면 하나씩 비교한 뒤, 표시 수와 속도를 모은 요약표를 보여 준다. 같은 구간을 여러 번 녹음해 향상 추이를 볼 때 쓴다.
- **글 출력:** 첫 줄들은 정렬, 억양, 리듬 요약이고, 그 아래 `[판정 종류] 문구` 목록이 사용자에게 보여 줄 피드백이다. "비교하지 않았어요"가 나오면 [6장](#6-문제-해결)을 본다.
- **그림 (`out/<녹음 이름>.png`):** 위에서부터 다음 순서다.
  1. 원어민 파형과 음절 번호
  2. 음높이: 원어민은 파랑, 사용자는 주황(원어민 시간축으로 옮김). 빨간 띠는 성조 오류
  3. 음절 길이: 각자 전체 길이 대비. 빨간 테두리는 길이 표시나 모음 삽입
  4. 두드러짐: ★는 구마다 가장 강한 음절
  5. 음색 거리: 빨간 막대는 발음 차이, 보라 띠는 더해진 소리, 노랑 띠는 빠진 소리, 세로 글씨는 쉼과 이어 말하기 표시
  6. 맨 아래: 피드백 문구

판정 종류(`kind`)와 설계 절:

| kind | 뜻 | 설계 |
|---|---|---|
| `intonation_range`, `intonation_shape`, `final_direction` | 높낮이 폭, 흐름 모양, 문장 끝 방향 | 9.1 |
| `tone` | 음절 성조 (방향, 높이, 꺾임) | 9.2 |
| `diff`, `extra_sound`, `missing_sound` | 발음 차이, 더해진 소리, 빠진 소리 | 9.3 |
| `length`, `rhythm_contrast`, `epenthesis`, `speed` | 음절 길이, 리듬 대비, 모음 삽입, 말 속도(정보) | 9.4 |
| `stress_position`, `stress_pattern` | 강조 위치, 강약 패턴 | 9.5 |
| `missing_pause`, `extra_pause`, `pause_length`, `linking` | 빠진 쉼, 더해진 쉼, 쉼 길이, 이어 말하기 | 9.6 |

### 4.3 실제 녹음으로 0단계 검증하기

0단계에서 남은 핵심 작업이다(설계 13.1, 15장).

**1. 녹음을 준비한다.**

- **원어민 구간:** 성조 언어 1개(중국어 추천)와 비성조 언어 1개(영어 추천)에서 각각 5개 이상, 2–8초 길이의 문장을 고른다. 장음과 촉음을 시험하려면 일본어 구간도 더한다.
- **녹음자:** 2명 이상, 가능하면 성별이 다르게 한다.
- **녹음 기기와 환경:**
  - 휴대폰 내장 마이크로, 조용한 곳에서 녹음한다.
  - 녹음 앱에 자동 음량 조절이나 잡음 제거가 있으면 끈다.
  - 블루투스 마이크는 쓰지 않는다.
  - 녹음 앱이 m4a로 저장해도 그대로 쓸 수 있다(ffmpeg 필요, 3.2).
- **녹음할 것:** 원어민 구간마다 아래 시나리오대로 녹음한다. 일부러 틀리게 말하는 녹음은 어디를 바꿨는지 적어 둔다.

| scenario | 녹음하는 법 | target_syllable |
|---|---|---|
| `good` | 최대한 똑같이 따라 한다 | |
| `good_other` | 다른 사람(가능하면 다른 성별)이 최대한 똑같이 따라 한다 | |
| `flat` | 높낮이 없이 평평하게 말한다 | |
| `final_reversed` | 문장 끝을 원어민과 반대로 올리거나 내린다 | |
| `tone_error` | 음절 하나의 성조를 일부러 바꾼다 (예: 2성 → 4성) | 바꾼 음절 |
| `substitution` | 음절 하나의 소리를 바꾼다 (예: 모음 a → i) | 바꾼 음절 |
| `deletion` | 음절이나 소리 하나를 뺀다 | 뺀 음절 |
| `insertion` | 음절 하나를 더한다 | 더한 곳 앞 음절 |
| `uniform_rhythm` | 모든 음절을 같은 길이로 또박또박 말한다 | |
| `shortened_long` | 긴 음절(장음)을 짧게 말한다 | 짧게 말한 음절 |
| `epenthesis` | 자음 뒤에 모음을 넣는다 (예: strike → 스트라이크) | 모음을 넣은 음절 |
| `stress_shift` | 다른 음절을 강조한다 | 새로 강조한 음절 |
| `missing_pause` | 원어민이 쉬는 곳에서 쉬지 않는다 | 쉼 앞 음절 |
| `extra_pause` | 원어민이 쉬지 않는 곳에서 쉰다 | 쉼 앞 음절 |
| `word_breaks` | 단어마다 끊어 말한다 | |
| `slow` | 전체를 천천히 말한다 | |
| `long_pauses` | 말은 같은 속도로, 쉼만 길게 한다 | |
| `different` | 다른 문장을 말한다 | |

**2. 폴더를 구성한다.** 예:

```
recordings/
  manifest.json
  native/zh_01.mp3
  rec/zh_01_good_a.wav
  rec/zh_01_tone_error_a.wav
  ...
```

개인 목소리와 저작권이 있는 음원은 저장소에 넣지 않는다(설계 13.1). `recordings/`는 저장소 밖에 두는 것을 권한다.

**3. 목표 음절 번호를 확인한다.** `trainer-proto analyze native/zh_01.mp3`가 보여 주는 번호(1부터)가 `target_syllable`이다.

**4. manifest.json을 쓴다.** 경로는 manifest 파일 기준이다.

```json
{
  "cases": [
    {"name": "zh_01 좋은 녹음 A", "native": "native/zh_01.mp3", "learner": "rec/zh_01_good_a.wav",
     "tonal": true, "scenario": "good"},
    {"name": "zh_01 성조 틀림 A", "native": "native/zh_01.mp3", "learner": "rec/zh_01_tone_error_a.wav",
     "tonal": true, "scenario": "tone_error", "target_syllable": 3},
    {"name": "en_03 끊어 말하기", "native": "native/en_long.mp3", "ref_start": 12.3, "ref_end": 15.8,
     "learner": "rec/en_03_word_breaks_b.wav", "scenario": "word_breaks"}
  ]
}
```

| 키 | 필수 | 뜻 |
|---|---|---|
| `native`, `learner` | 예 | 원어민 음성과 녹음 파일 |
| `scenario` | 예 | 위 표의 시나리오 |
| `target_syllable` | 시나리오에 따라 | 1부터 센 음절 번호 |
| `name` | | 결과 표와 출력 파일 이름 (없으면 녹음 파일 이름) |
| `tonal` | | 성조 비교를 켠다 (기본 false) |
| `ref_start`, `ref_end` | | 원어민 파일에서 쓸 구간(초) |
| `syllable_bounds` | | 고친 음절 경계(초, 구간 시작 기준, 4.1) |

`testdata/synthetic/manifest.json`이 완성된 예다.

**5. 실행한다.**

```bash
trainer-proto evaluate recordings/manifest.json --out out/eval
```

- 항목마다 `통과`/`실패`와 판정 근거가 한 줄씩 나오고, 마지막 줄은 `통과 N / M`이다.
- 실행 전에 manifest 전체를 검사한다. 문제가 있으면 모두 알려 주고 종료 코드 2로 끝난다.

**6. 실패한 항목을 본다.** `out/eval/<항목 이름>.png`와 `.json`을 보고 원인을 나눈다.

| 원인 | 할 일 |
|---|---|
| 녹음이 시나리오대로 되지 않았다 (예: 성조를 바꾼다고 했지만 비슷하게 말함) | 다시 녹음한다 |
| 분석 단계 오류 (음절 수가 틀림, 피치가 튐) | 4.1(경계 고치기), 4.6(Praat 대조) |
| 판정 기준이 맞지 않는다 | 4.4(기준값 조정) |

**7. 결과를 기록한다.** 녹음 구성, 통과 수, 바꾼 파라미터를 설계 문서 12장(파라미터)과 15장(0단계 현황)에 적는다.

### 4.4 기준값 조정하기

1. 현재 값을 본다. 파라미터 설명은 `prototype/trainer_proto/config.py`의 주석에 있다.
   ```bash
   trainer-proto config
   ```
2. 명령에 `--set`을 붙여 바꿔 본다. 여러 번 쓸 수 있다.
   ```bash
   trainer-proto evaluate recordings/manifest.json --no-plot --set diff_z_min=2.0 --set max_cost_ratio=0.7
   ```
   바꿀 값이 많으면 JSON 파일로 관리한다. `--config`를 먼저 적용하고 `--set`을 나중에 적용한다.
   ```bash
   trainer-proto config --json > tuning.json     # 틀을 만든 뒤 바꿀 값만 남기고 고친다
   trainer-proto evaluate recordings/manifest.json --no-plot --config tuning.json
   ```
3. 합성 음성 시험도 통과하는지 확인한다(회귀 확인).
   ```bash
   trainer-proto synth --no-plot --config tuning.json    # 통과 30 / 30이어야 한다
   ```
4. 값을 확정하면 `config.py`의 기본값을 고치고 `python -m pytest prototype`을 돌린다. 설계 문서 12장 표도 함께 고친 뒤 커밋한다.

`sr`, `hop`은 설계상 고정이라 바꿀 수 없다. 증상별로 먼저 볼 파라미터:

| 증상 | 파라미터 |
|---|---|
| 잘 따라 한 녹음에 발음 차이가 많이 표시된다 | `diff_z_min`, `diff_ratio_min`을 올린다 |
| 틀린 소리를 놓친다 | `diff_z_min`을 내린다 |
| 같은 문장인데 "다시 녹음" 안내가 나온다 | `max_cost_ratio`를 올린다 |
| 성조 오류가 너무 많거나 적다 | `tone_dir_min`, `tone_height_diff`, `tone_curv_min` |
| 음절 길이 표시가 너무 많거나 적다 | `length_ratio_long`, `length_ratio_short` |
| 쉼을 못 찾거나 너무 많이 찾는다 | `pause_min_frames`, `silence_db_below_max` |
| 음절이 합쳐지거나 쪼개진다 | `nucleus_dip_db`, `nucleus_merge_spec_dist` |
| 피치가 끊기거나 옥타브가 튄다 | `f0_min`, `f0_max`, `yin_beta` |
| 다른 목소리에서 표시가 많다 | `vtln_range` |
| 강조 위치 지적이 잦다 | `stress_margin`, `stress_user_margin` |
| 리듬 대비 판정이 맞지 않는다 | `npvi_ratio_low`, `npvi_ratio_high`, `npvi_min_diff` |
| 품질 검사에 자주 걸린다 | `min_speech_dbfs`, `max_clip_ratio`, `min_snr_db`, `length_ratio_range` |

### 4.5 합성기를 고친 뒤

합성기(`prototype/trainer_proto/synth.py`)의 문장, 화자, 시나리오를 바꿨을 때의 절차다.

1. 시험용 합성 음성을 다시 만든다.
   ```bash
   trainer-proto make-testdata
   ```
2. `python -m pytest prototype`를 돌린다. `test_testdata.py`가 파일과 합성기가 같은지, 시험 행렬을 통과하는지 확인한다.
3. 문장, 화자, 시나리오를 바꿨으면 [`testdata/synthetic/README.md`](../testdata/synthetic/README.md)의 표를 고친다.
4. WAV, `truth.json`, `manifest.json`을 함께 커밋한다.

### 4.6 피치를 Praat와 대조하기

```bash
pip install -e "prototype[praat]"
trainer-proto praat-check rec.wav
```

| 출력 | 읽는 법 |
|---|---|
| 유성 판정 일치 | 두 추출기가 같은 프레임을 유성으로 본 비율. 합성 음성에서는 85–89%였다 |
| 시제품만 유성 / Praat만 유성 | 어느 쪽이 더 많이 유성으로 보는지. 시제품이 조금 보수적이다 |
| 반음 차이 평균 | 둘 다 유성인 프레임의 평균 차이. 합성 음성에서는 약 0.1반음 |
| 1반음 넘게 다른 프레임 | 옥타브 오류 등을 의심할 비율. 합성 음성에서는 0% |

## 5. 개발 작업

| 작업 | 명령 |
|---|---|
| 전체 시험 | `python -m pytest prototype` |
| 일부 시험 | `python -m pytest prototype/tests/test_cli.py -q` |
| 시험 행렬만 | `python -m pytest prototype/tests/test_scenarios.py -q` |
| 결과 그림까지 모두 보기 | `trainer-proto synth` (그림 포함 약 16초, `out/synth/`) |

`prototype/tests/test_constraints.py`는 필수 제약(설계 2.1)을 확인한다. 엔진 모듈에 네트워크 코드나 모델 파일이 들어가면 실패한다.

## 6. 문제 해결

| 증상 | 원인 | 해결 |
|---|---|---|
| `trainer-proto: command not found` | 가상 환경이 꺼져 있거나 설치하지 않았다 | `source .venv/bin/activate`, `pip install -e "prototype[dev]"` |
| `오류: 오디오를 읽을 수 없어요: 이 형식은 바로 읽을 수 없어요` | m4a 같은 형식인데 ffmpeg가 없다 | ffmpeg를 설치하거나(macOS `brew install ffmpeg`, Ubuntu `sudo apt install ffmpeg`) `TRAINER_PROTO_FFMPEG`에 경로를 준다. 직접 바꿔도 된다: `ffmpeg -i 입력.m4a -ac 1 출력.wav` |
| `…TRAINER_PROTO_FFMPEG에 지정한 ffmpeg가 없어요` | 환경 변수의 경로가 틀렸다 | 경로를 고치거나 환경 변수를 지운다 |
| `…ffmpeg로도 읽지 못했어요` | 파일이 깨졌거나 오디오가 아니다 | 원본 파일을 확인한다 |
| `…소리가 들어 있지 않은 파일이에요` | 오디오 트랙이 없는 영상 등 | 소리가 있는 파일을 쓴다 |
| 그림의 한글이 네모로 나온다, "한글 글꼴을 찾지 못해" 알림 | 한글 글꼴이 없다 | 글꼴을 설치하고 matplotlib 글꼴 캐시(`~/.cache/matplotlib`)를 지운다 |
| `비교하지 않았어요: 조금 더 크게 / 소리가 찢어졌어요 / 잡음이 커요 / 구간 전체를` | 품질 검사(설계 6.3) | 다시 녹음한다. 기준은 `min_speech_dbfs`, `max_clip_ratio`, `min_snr_db`, `length_ratio_range` |
| `비교하지 않았어요: 원어민 구간과 같은 문장을…` | 정렬 비용 비가 `max_cost_ratio`(0.65)를 넘었다 | 같은 문장인지, 구간 경계 알림이 있었는지, 원어민 음원에 배경음악이 있는지 본다. JSON의 `alignment.cost_ratio`를 확인하고, 조사할 때만 `--set max_cost_ratio=0.8` |
| 원어민 음절 수가 들리는 것과 다르다 | 음절 찾기(설계 7.4) | `analyze` 그림을 보고 `--bounds`로 고치거나 4.4의 음절 파라미터를 본다 |
| 성조가 엉뚱하게 표시된다 | 피치 추출 오류, 원어민 음원의 배경 소리 | `praat-check`로 대조하고, `f0_min`, `f0_max`를 화자에 맞춘다 |
| `알림: 원어민 구간이 …초예요` | 구간이 15초보다 길다 | `--ref-start`, `--ref-end`로 문장 하나 정도로 줄인다 |
| `알림(원어민 음원): 잡음이 커요…` | 원어민 음원에 배경 소리가 있다 | 다른 음원을 쓰거나 결과를 감안해서 본다 |
| `test_testdata.py` 실패: 합성기와 다르다 | 합성기를 고쳤다 | 4.5 |
| `make-testdata`: "저장소 밖에 설치된 것 같아요" | `-e` 없이 설치했다 | `--out`으로 폴더를 주거나 `pip install -e prototype`로 다시 설치한다 |
| `trainer-proto config \| head` 뒤 종료 코드 141 | 받는 쪽이 출력을 먼저 닫았다 | 정상이다 |
