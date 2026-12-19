"""스팀 한국어 리뷰 정제 스크립트 (오버워치 2, 에이펙스 레전드).

사용법:
    python src/clean_reviews.py

입력:  data/raw/{ow2,apex}_reviews_raw.csv
출력:
    data/cleaned/reviews_clean.csv     정제된 리뷰 (리뷰 단위, 부가정보·플래그 포함)
    data/cleaned/sentences.csv         문장 단위 데이터 (라벨링·학습·추론 대상)
    data/cleaned/removed_reviews.csv   제거된 리뷰와 제거 사유 (보고서 예시용)
    data/cleaned/cleaning_log.json     단계별 건수

정제 단계 (순서대로 적용, 단계마다 남은 건수를 기록)
    1. 결측치 제거       본문이 비었거나 작성 시각이 없는 행
    2. 리뷰 ID 중복 제거
    3. 텍스트 정규화     스팀 서식 태그, URL, 점자(아스키아트) 문자, 반복 문자, 공백
    4. 언어 필터         한글 비율 50% 미만(영어·중국어·아스키아트), 한자가 한글보다 많은 리뷰
    5. 길이 필터         공백 제외 10자 이하
    6. 본문 중복 제거    띄어쓰기·문장부호를 뺀 본문이 같으면 가장 먼저 쓴 1건만 남김
                         (복붙 밈, 리뷰 폭탄 때 반복 게시된 번역투 템플릿 리뷰)
    7. 문장 분리         kiwipiepy로 문장을 나누고, 한글 5자 미만 문장은 버림

제거하지 않고 '플래그'로만 남기는 것 (분석에서 포함/제외 비교용)
    review_bomb_period  오버워치 2 스팀 출시 직후(2023-08-10~2023-08-31) 리뷰 폭탄 기간
    vote_text_mismatch  추천인데 부정 표현만 있거나, 비추천인데 긍정 표현만 있는 리뷰
                        (반어·애증형 리뷰 후보. voted_up을 문장 감성으로 쓰면 안 되는 근거)
"""
import json
import re
from pathlib import Path

import pandas as pd
from kiwipiepy import Kiwi

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "cleaned"
GAMES = {"ow2": "Overwatch 2", "apex": "Apex Legends"}

MIN_LEN = 10              # 공백 제외 글자 수가 이 값 이하이면 제거
MIN_HANGUL_RATIO = 0.5    # 글자(한글+영문+한자+가나) 중 한글 비율
MIN_SENT_HANGUL = 5       # 문장 단위: 한글 글자 수가 이보다 적으면 버림
BOMB_START, BOMB_END = "2023-08-10", "2023-09-01"   # 오버워치 2 스팀 출시 직후

# 반어/애증형 리뷰 후보를 찾기 위한 간단한 표현 사전 (분류용이 아니라 '점검용' 플래그)
NEG_WORDS = r"쓰레기|망겜|똥겜|노잼|최악|환불|접음|접었|시발|씨발|ㅅㅂ|병신|ㅂㅅ|ㅄ|개같|좆|ㅈ같|하지 ?마|비추|거르|망했|망함"
POS_WORDS = r"갓겜|꿀잼|재밌|재미있|존잼|개꿀|최고|명작|강추|추천합니다|굿|good|짱"

# 리뷰 폭탄 기간 번역투 리뷰 표지: 한자 혼입, 반복 템플릿('엉망이예요'), 직역 표현('세기 게임' ← 世纪烂作)
ZH_TRANSLATION_MARKERS = (r"[一-鿿]|엉망이|세기 ?(?:의 )?게임|세기 쓰레기|한국인의 자질"
                          r"|중국 ?(?:선수|플레이어|게이머)")
MAX_SENT_CHARS = 200   # 문장부호 없이 이어진 장문은 이 길이 안쪽으로 공백 기준 분할


def normalize(text: str) -> str:
    t = re.sub(r"\[/?[a-zA-Z0-9*]+(=[^\]]*)?\]", " ", text)     # [b], [h1], [url=...] 등 스팀 서식
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)                 # URL
    t = re.sub(r"[⠀-⣿]", " ", t)                       # 점자 문자(아스키아트)
    t = re.sub(r"([ㄱ-ㅎㅏ-ㅣ])\1{2,}", r"\1\1", t)                # ㅋㅋㅋㅋ → ㅋㅋ
    t = re.sub(r"([!?.~♡♥])\1{2,}", r"\1\1", t)                  # !!!! → !!
    t = re.sub(r"(.)\1{4,}", r"\1\1\1", t)                       # 그 밖의 같은 문자 5번+ 반복
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


def char_stats(t: str):
    hangul = len(re.findall(r"[가-힣]", t))
    latin = len(re.findall(r"[A-Za-z]", t))
    han = len(re.findall(r"[一-鿿]", t))
    kana = len(re.findall(r"[぀-ヿ]", t))
    letters = hangul + latin + han + kana
    return hangul, han, (hangul / letters if letters else 0.0)


def chunk(joined: str, original: str):
    """문장부호 없이 이어진 장문을 MAX_SENT_CHARS 이하 조각으로 나눈다 (줄바꿈 우선, 그다음 공백)."""
    out = []
    for line in original.split("\n"):
        line = re.sub(r"\s+", " ", line).strip()
        while len(line) > MAX_SENT_CHARS:
            cut = line.rfind(" ", 0, MAX_SENT_CHARS)
            cut = cut if cut > MAX_SENT_CHARS // 2 else MAX_SENT_CHARS
            out.append(line[:cut].strip())
            line = line[cut:].strip()
        if line:
            out.append(line)
    return out


def playtime_group(hours):
    if pd.isna(hours):
        return "unknown"
    if hours < 10:
        return "<10h"
    if hours < 100:
        return "10-100h"
    if hours < 500:
        return "100-500h"
    return "500h+"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(RAW / f"{g}_reviews_raw.csv", dtype={"recommendationid": str})
                    for g in GAMES], ignore_index=True)
    log, removed = {}, []

    def record(step, frame):
        log[step] = frame.groupby("game").size().reindex(list(GAMES), fill_value=0).to_dict()
        log[step]["total"] = int(len(frame))
        print(f"{step:28s}", log[step])

    def drop(frame, mask, reason):
        r = frame[mask].copy()
        r["removed_reason"] = reason
        removed.append(r)
        return frame[~mask].copy()

    record("0_원본", df)

    # 1. 결측치
    df["review"] = df["review"].astype("string")
    miss = df["review"].isna() | (df["review"].str.strip() == "") | df["timestamp_created"].isna()
    df = drop(df, miss, "결측")
    record("1_결측치_제거", df)

    # 2. 리뷰 ID 중복
    df = drop(df, df.duplicated("recommendationid", keep="first"), "ID중복")
    record("2_ID중복_제거", df)

    # 3. 정규화
    df["text"] = df["review"].astype(str).map(normalize)
    stats = df["text"].map(char_stats)
    df["n_hangul"] = [s[0] for s in stats]
    df["n_han"] = [s[1] for s in stats]
    df["hangul_ratio"] = [round(s[2], 3) for s in stats]
    df["n_chars"] = df["text"].str.replace(r"\s", "", regex=True).str.len()

    # 4. 언어 필터 (한자가 한글보다 많은 리뷰 = 중국어 리뷰가 koreana로 잘못 태그된 경우)
    df = drop(df, (df.n_han > 0) & (df.n_han >= df.n_hangul), "중국어(한자>한글)")
    df = drop(df, df.hangul_ratio < MIN_HANGUL_RATIO, "한글비율<50%")
    record("4_언어_필터", df)

    # 5. 길이 필터
    df = drop(df, df.n_chars <= MIN_LEN, f"{MIN_LEN}자이하")
    record("5_길이_필터", df)

    # 6. 본문 중복 (가장 먼저 쓴 리뷰만 남김). 몇 번 반복됐는지는 dup_count로 남긴다
    #    한자 한두 글자를 덧붙여 중복 검사를 피한 템플릿도 잡도록 한자도 빼고 비교한다
    df = df.sort_values("timestamp_created")
    df["norm_key"] = df["text"].str.replace(r"[\s\W_一-鿿]+", "", regex=True)
    df["dup_count"] = df.groupby("norm_key")["norm_key"].transform("size")
    df = drop(df, df.duplicated("norm_key", keep="first"), "본문중복(복붙·템플릿)")
    record("6_본문중복_제거", df)

    # 6-1. 리뷰 폭탄 기간의 번역투 리뷰 제거 (오버워치 2, 2023-08-10~08-31만)
    #      간체자 리뷰 폭탄 때 번역기로 옮긴 한국어 리뷰가 koreana로 섞여 들어왔다.
    #      같은 표현이 다른 기간·에이펙스에서는 한국 이용자의 정상 리뷰에도 쓰이므로 기간을 한정한다.
    df["created_at"] = pd.to_datetime(df["timestamp_created"], unit="s")
    df["review_bomb_period"] = (df.game == "ow2") & (df.created_at >= BOMB_START) & (df.created_at < BOMB_END)
    zh = df["review_bomb_period"] & df["text"].str.contains(ZH_TRANSLATION_MARKERS, regex=True)
    df = drop(df, zh, "폭탄기간_번역투(중국발 의심)")
    record("6-1_번역투_제거", df)

    # 부가정보·플래그
    df["month"] = df["created_at"].dt.strftime("%Y-%m")
    df["playtime_at_review_h"] = (df["playtime_at_review"] / 60).round(1)
    df["playtime_group"] = df["playtime_at_review_h"].map(playtime_group)
    neg = df["text"].str.contains(NEG_WORDS, regex=True)
    pos = df["text"].str.contains(POS_WORDS, regex=True, case=False)
    df["vote_text_mismatch"] = (df.voted_up & neg & ~pos) | (~df.voted_up & pos & ~neg)

    keep_cols = ["game", "recommendationid", "text", "voted_up", "created_at", "month",
                 "votes_up", "votes_funny", "weighted_vote_score", "comment_count",
                 "playtime_at_review_h", "playtime_group", "playtime_forever",
                 "num_reviews", "steam_purchase", "received_for_free", "refunded",
                 "n_chars", "hangul_ratio", "dup_count", "review_bomb_period", "vote_text_mismatch"]
    reviews = df[keep_cols].sort_values(["game", "created_at"]).reset_index(drop=True)
    reviews.to_csv(OUT / "reviews_clean.csv", index=False, encoding="utf-8-sig")

    # 7. 문장 분리
    kiwi = Kiwi()
    rows = []
    texts = reviews["text"].tolist()
    n_dup_in_review = n_chunked = 0
    for i, sents in enumerate(kiwi.split_into_sents(texts)):
        r = reviews.iloc[i]
        k = 0
        seen = set()
        pieces = []
        for s in sents:
            st = re.sub(r"\s+", " ", s.text).strip()
            if len(st) > MAX_SENT_CHARS:      # 분리 실패한 장문: 줄바꿈, 그다음 공백 기준으로 자름
                n_chunked += 1
                pieces.extend(chunk(st, s.text))
            else:
                pieces.append(st)
        for st in pieces:
            if len(re.findall(r"[가-힣]", st)) < MIN_SENT_HANGUL:
                continue
            key = re.sub(r"[\s\W_]+", "", st)
            if key in seen:                   # 한 리뷰 안에서 같은 문장을 반복한 도배
                n_dup_in_review += 1
                continue
            seen.add(key)
            rows.append({"sentence_id": f"{r.recommendationid}_{k}", "recommendationid": r.recommendationid,
                         "game": r.game, "sentence": st, "sent_idx": k})
            k += 1
    sent = pd.DataFrame(rows)
    meta = reviews.drop(columns=["text", "game"])
    sent = sent.merge(meta, on="recommendationid", how="left")
    sent["n_sent_in_review"] = sent.groupby("recommendationid")["sentence_id"].transform("size")
    sent.to_csv(OUT / "sentences.csv", index=False, encoding="utf-8-sig")
    record("7_문장_분리(문장수)", sent)
    log["문장_처리"] = {"리뷰내_반복문장_제거": n_dup_in_review, f"{MAX_SENT_CHARS}자초과_장문_분할": n_chunked}
    print(log["문장_처리"])

    rem = pd.concat(removed, ignore_index=True)
    rem[["game", "recommendationid", "review", "voted_up", "created_at", "removed_reason"]] \
        .to_csv(OUT / "removed_reviews.csv", index=False, encoding="utf-8-sig")
    log["제거_사유별"] = rem.groupby(["removed_reason", "game"]).size().unstack(fill_value=0).to_dict("index")
    log["플래그"] = {
        "review_bomb_period(ow2)": int(reviews.review_bomb_period.sum()),
        "vote_text_mismatch": reviews.groupby("game").vote_text_mismatch.sum().to_dict(),
    }
    log["기준"] = {"MIN_LEN(공백제외, 이하 제거)": MIN_LEN, "MIN_HANGUL_RATIO": MIN_HANGUL_RATIO,
                 "MIN_SENT_HANGUL": MIN_SENT_HANGUL, "BOMB_PERIOD": [BOMB_START, BOMB_END]}
    (OUT / "cleaning_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2, default=int),
                                           encoding="utf-8")
    print(json.dumps({k: log[k] for k in ["제거_사유별", "플래그"]}, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    main()
