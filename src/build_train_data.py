"""라벨 데이터를 합쳐 KoELECTRA 학습용 train/dev/test로 나눈다.

사용법:  python src/build_train_data.py

입력 (검수본이 있으면 검수본을, 없으면 AI 1차 라벨을 쓴다):
    data/labeled/ai_2000_reviewed.csv   또는 ai_2000_labeled.csv
    data/labeled/ai_on_human_200.csv    (human_200 문장의 AI 라벨)
    data/labeled/targeted_200_reviewed.csv 또는 targeted_200_labeled.csv

출력:
    data/labeled/labeled_all.csv        합친 라벨 데이터 2,400문장 (sample_source, label_source, split 포함)
    data/labeled/aspect/{train,dev,test}.tsv     측면 6클래스  (id \t document \t label)
    data/labeled/complaint/{train,dev,test}.tsv  불만 여부 2클래스
    data/labeled/split_info.json

- 분할: 8:1:1. 측면 라벨 비율이 세 세트에서 같도록 층화(stratify)한다.
  두 과업이 같은 분할을 쓰므로, 측면 모델의 test 문장은 불만 모델의 test 문장과 같다.
- 형식은 NSMC(네이버 영화 리뷰) 예제와 같은 'id, document, label' 탭 구분 파일이다.
  수업 KoELECTRA 코드가 읽는 형식이 다르면 이 파일의 save_tsv()만 고치면 된다.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "data" / "labeled"
SEED = 42
ASPECTS = ["과금·수익모델", "게임 시스템·밸런스", "매칭·유저", "서버·기술", "운영·정책", "재미·콘텐츠·기타"]


def pick(reviewed, labeled):
    f = LAB / reviewed
    if f.exists():
        return pd.read_csv(f, dtype={"sentence_id": str}), "ai+human_review"
    return pd.read_csv(LAB / labeled, dtype={"sentence_id": str}), "ai"


def save_tsv(df, task, split):
    out = LAB / task
    out.mkdir(exist_ok=True)
    t = pd.DataFrame({"id": df["sentence_id"], "document": df["sentence"].str.replace(r"[\t\r\n]+", " ", regex=True),
                      "label": df[task].astype(int)})
    t.to_csv(out / f"{split}.tsv", sep="\t", index=False, encoding="utf-8")


def main():
    parts = []
    a, src_a = pick("ai_2000_reviewed.csv", "ai_2000_labeled.csv")
    parts.append(a.assign(sample_source="random", label_source=src_a))
    h = pd.read_csv(LAB / "ai_on_human_200.csv", dtype={"sentence_id": str})
    parts.append(h.assign(sample_source="random", label_source="ai"))
    t, src_t = pick("targeted_200_reviewed.csv", "targeted_200_labeled.csv")
    parts.append(t.assign(sample_source="targeted", label_source=src_t))
    df = pd.concat(parts, ignore_index=True)
    df["aspect"] = df["aspect"].astype(int)
    df["complaint"] = df["complaint"].astype(int)
    df["aspect_name"] = df["aspect"].map(dict(enumerate(ASPECTS)))
    assert df.sentence_id.is_unique, "sentence_id 중복"

    train, rest = train_test_split(df, test_size=0.2, stratify=df["aspect"], random_state=SEED)
    dev, test = train_test_split(rest, test_size=0.5, stratify=rest["aspect"], random_state=SEED)
    df["split"] = "train"
    df.loc[dev.index, "split"] = "dev"
    df.loc[test.index, "split"] = "test"

    keep = ["sentence_id", "recommendationid", "game", "sentence", "voted_up", "created_at", "playtime_group",
            "review_bomb_period", "vote_text_mismatch", "aspect", "aspect_name", "complaint", "ai_memo",
            "sample_source", "label_source", "split"]
    df[keep].to_csv(LAB / "labeled_all.csv", index=False, encoding="utf-8-sig")
    for task in ["aspect", "complaint"]:
        for name, part in [("train", train), ("dev", dev), ("test", test)]:
            save_tsv(part, task, name)

    info = {
        "총_문장": int(len(df)),
        "분할": df.split.value_counts().to_dict(),
        "라벨_출처": df.label_source.value_counts().to_dict(),
        "측면_분할별": pd.crosstab(df.aspect_name, df.split).to_dict(),
        "불만_분할별": pd.crosstab(df.complaint, df.split).to_dict(),
    }
    (LAB / "split_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=int), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    main()
