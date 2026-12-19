"""AI 1차 라벨링: 문장 묶음 만들기(split)와 결과 합치기(merge).

사용법:
    python src/ai_label_chunks.py split   # data/labeled/ai_chunks/chunk_XX.tsv 생성
    python src/ai_label_chunks.py merge   # out_XX.json을 합쳐 CSV 두 개 생성

AI에게는 sentence_id, game, sentence만 넘긴다. 추천 여부(voted_up)와 사람 라벨은 넘기지 않는다.
human_200 문장도 같이 섞어 넣는다(일치도 측정용). AI는 어떤 문장이 사람 라벨링 대상인지 모른다.

merge 결과:
    data/labeled/ai_2000_labeled.csv     ai_2000 문장 + AI 라벨 (검수 전)
    data/labeled/ai_on_human_200.csv     human_200 문장 + AI 라벨 (일치도 측정용, 사람 라벨과 섞지 말 것)
    data/labeled/targeted_200_labeled.csv  과금 보충 표본 + AI 라벨 (있을 때)
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "data" / "labeled"
CH = LAB / "ai_chunks"
N_CHUNKS = 10
SEED = 7


def split():
    CH.mkdir(exist_ok=True)
    ai = pd.read_csv(LAB / "ai_2000.csv", dtype={"sentence_id": str})
    hu = pd.read_csv(LAB / "human_200.csv", dtype={"sentence_id": str})
    allv = pd.concat([ai, hu])[["sentence_id", "game", "sentence"]].sample(frac=1, random_state=SEED)
    allv["sentence"] = allv["sentence"].str.replace(r"[\t\r\n]+", " ", regex=True)
    size = -(-len(allv) // N_CHUNKS)
    for i in range(N_CHUNKS):
        part = allv.iloc[i * size:(i + 1) * size]
        part.to_csv(CH / f"chunk_{i:02d}.tsv", sep="\t", index=False, encoding="utf-8")
        print(f"chunk_{i:02d}.tsv  {len(part)}문장")


def merge():
    labels = []
    n_all = len(list(CH.glob("chunk_*.tsv")))   # chunk_10 = 과금 보충 표본 (src/sample_targeted.py)
    for i in range(n_all):
        f = CH / f"out_{i:02d}.json"
        chunk = pd.read_csv(CH / f"chunk_{i:02d}.tsv", sep="\t", dtype={"sentence_id": str})
        if not f.exists():
            print(f"없음: {f.name}")
            continue
        out = pd.DataFrame(json.loads(f.read_text(encoding="utf-8")))
        out["sentence_id"] = out["sentence_id"].astype(str)
        miss = set(chunk.sentence_id) - set(out.sentence_id)
        extra = set(out.sentence_id) - set(chunk.sentence_id)
        dup = out.sentence_id.duplicated().sum()
        bad = (~out.aspect.isin(range(6))).sum() + (~out.complaint.isin([0, 1])).sum()
        print(f"{f.name}: {len(out)}개 / 누락 {len(miss)} / 묶음 밖 ID {len(extra)} / 중복 {dup} / 잘못된 값 {bad}")
        labels.append(out[out.sentence_id.isin(chunk.sentence_id)].drop_duplicates("sentence_id"))
    lab = pd.concat(labels)[["sentence_id", "aspect", "complaint", "memo"]].rename(columns={"memo": "ai_memo"})

    pairs = [("ai_2000.csv", "ai_2000_labeled.csv"), ("human_200.csv", "ai_on_human_200.csv")]
    if (LAB / "targeted_200.csv").exists():
        pairs.append(("targeted_200.csv", "targeted_200_labeled.csv"))
    for src, dst in pairs:
        base = pd.read_csv(LAB / src, dtype={"sentence_id": str})
        base = base.drop(columns=[c for c in ["aspect", "complaint", "memo"] if c in base.columns])
        m = base.merge(lab, on="sentence_id", how="left")
        m["edited"] = ""      # 검수할 때 고친 행에 1
        m["memo"] = ""
        m.to_csv(LAB / dst, index=False, encoding="utf-8-sig")
        print(f"{dst}: {len(m)}행, 라벨 없음 {m.aspect.isna().sum()}행")


if __name__ == "__main__":
    {"split": split, "merge": merge}[sys.argv[1]]()
