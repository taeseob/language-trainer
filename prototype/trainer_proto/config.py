"""분석 파라미터.

설계 문서 12장의 초기값에서 시작한다. 0단계에서 실제 녹음으로 조정할 값들이다.
프레임 수, 표본 수 단위의 값은 16 kHz, 10 ms 간격을 기준으로 한다.
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    # 6.1 내부 형식
    sr: int = 16000
    hop: int = 160  # 프레임 간격 10 ms

    max_segment_s: float = 15.0  # 원어민 구간 최대 길이 (넘으면 경고)

    # 6.3 품질 검사
    min_speech_dbfs: float = -40.0  # 말소리 구간 음량(상위 5%)이 이보다 작으면 "너무 작음"
    clip_level: float = 0.999
    max_clip_ratio: float = 0.001  # 최대값에 닿은 표본 비율
    min_snr_db: float = 15.0  # 말소리와 말 없는 구간의 음량 차이
    length_ratio_range: tuple = (0.5, 2.0)  # 원어민 구간 대비 길이 비율

    # 7.2 음량과 쉼
    intensity_win: int = 400  # 25 ms
    syllable_intensity_win: int = 1024  # 64 ms, 음절 찾기용으로 부드럽게 한 음량
    silence_db_below_max: float = 25.0  # 최대 음량보다 25 dB 낮으면 무음
    pause_min_frames: int = 20  # 200 ms 이상 무음이면 쉼
    break_min_frames: int = 5  # 50–200 ms 무음이면 짧은 끊김

    # 7.1 피치
    f0_min: float = 50.0
    f0_max: float = 700.0
    yin_integration: int = 0  # YIN 적분 길이의 하한. 0이면 최대 주기(가장 낮은 피치의 한 주기)만큼
    yin_beta: tuple = (2.0, 6.0)  # pYIN 임계값 분포 (평균 0.25). 빠르게 움직이는 성조(4성 등)를 놓치지 않게 넓혔다
    pitch_jump_sigma_st: float = 1.0  # 프레임 사이 피치 변화의 표준편차(반음)
    voicing_stay_prob: float = 0.99  # 유성/무성 상태가 유지될 확률
    max_pitch_candidates: int = 8
    min_voiced_run: int = 3  # 30 ms보다 짧은 유성 구간은 버린다
    range_floor_factor: float = 0.75  # 2차 범위 하한 = 0.75 x 1사분위
    range_ceil_factor: float = 2.0  # 2차 범위 상한 = 2 x 3사분위

    # 7.3 MFCC
    mfcc_win: int = 400  # 25 ms
    n_fft: int = 512
    n_mels: int = 40
    mel_fmin: float = 20.0
    mel_fmax: float = 7600.0
    n_ceps: int = 12  # c1–c12 (c0는 음량이라 뺀다)
    preemph: float = 0.97
    vtln_low_cut: float = 100.0
    vtln_high_cut: float = 7100.0

    # 7.4 음절 단위
    nucleus_dip_db: float = 2.0
    nucleus_merge_spec_dist: float = 3.0  # 유성으로 이어진 두 중심 사이 골의 스펙트럼 차이가 이보다 작으면 한 모음
    nucleus_voicing_radius: int = 2  # 음절 중심 앞뒤 2프레임 안에 유성 프레임이 있어야 한다

    # 7.5 추세선
    trend_long_phrase_s: float = 1.0  # 이보다 긴 구는 2차, 짧은 구는 1차 다항식

    # 8 시간 정렬
    vtln_range: tuple = (0.80, 1.20)  # 설계 초기값 0.85–1.15에서 넓혔다 (포먼트 20% 차이까지 통과)
    vtln_coarse_step: float = 0.05
    vtln_fine_step: float = 0.025
    band_frac: float = 0.25  # 대각선 주변 띠의 반지름 = 긴 쪽 길이의 25%
    band_min_frames: int = 30
    open_end_frames: int = 20  # 시작점과 끝점을 200 ms까지 자유롭게
    max_cost_ratio: float = 0.65  # 정렬 비용 / 무작위 쌍 평균 거리. 넘으면 다시 녹음

    # 9.1 억양
    min_range_ratio: float = 0.6
    max_range_ratio: float = 1.67
    min_shape_corr: float = 0.5
    final_slope_st_per_s: float = 6.0  # 이보다 크게 오르내리면 올림/내림

    # 9.2 성조 (값은 각자의 높낮이 폭에 대한 비율)
    tone_min_voiced_frames: int = 6
    tone_min_voiced_frac: float = 0.4
    tone_dir_min: float = 0.30  # 원어민이 이만큼 이상 움직여야 방향을 본다
    tone_dir_opposite_min: float = 0.15
    tone_dir_small_frac: float = 0.4  # 원어민 움직임의 40%보다 작으면 "움직임이 작음"
    tone_level_max: float = 0.15  # 원어민 움직임이 이보다 작으면 평탄한 성조
    tone_level_moving_min: float = 0.45
    tone_height_diff: float = 0.35
    tone_curv_min: float = 1.2
    tone_curv_small_frac: float = 0.35

    # 9.3 발음 차이 지도
    diff_smooth_frames: int = 5  # 50 ms
    diff_z_min: float = 2.5
    diff_ratio_min: float = 0.70  # 음절 거리 / 무작위 쌍 평균 거리의 최소값
    anomaly_min_frames: int = 10  # 100 ms
    anomaly_silence_frac: float = 0.6  # 이보다 많이 무음이면 쉼 문제로 넘긴다

    # 9.4 리듬과 말 속도
    length_ratio_long: float = 1.5
    length_ratio_short: float = 0.67
    vocalic_drop_db: float = 6.0  # 모음 구간: 음절 안 최대 음량에서 6 dB 이내인 유성 프레임
    npvi_ratio_low: float = 0.6
    npvi_ratio_high: float = 1.67
    npvi_min_diff: float = 10.0  # nPVI 절대 차이(0–100 척도)
    speed_slow: float = 0.8
    speed_fast: float = 1.25

    # 9.5 강세
    stress_weights: tuple = (1.0, 1.0, 1.0)  # 세기, 길이, 높이
    stress_weights_tonal: tuple = (1.0, 1.0, 0.3)
    stress_margin: float = 2.0  # 원어민의 1위와 2위 두드러짐 차이가 이보다 커야 위치를 본다
    stress_user_margin: float = 0.5  # 사용자의 1위가 원어민 1위 음절보다 이만큼 더 두드러져야 지적한다
    stress_min_rho: float = 0.3
    stress_min_syllables_rho: int = 5

    # 9.6 쉼과 이어 말하기
    pause_match_tol_frames: int = 15
    pause_len_ratio_range: tuple = (0.5, 2.0)
    linking_margin_frames: int = 3


DEFAULT = Config()


def with_overrides(cfg: Config = DEFAULT, **kwargs) -> Config:
    return replace(cfg, **kwargs)
