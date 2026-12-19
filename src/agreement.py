"""사람 라벨과 AI 라벨의 일치도, AI 라벨 검수 결과 집계.

사용법:
    python src/agreement.py                  # 기본: human_20.csv
    python src/agreement.py human_200.csv    # 다른 사람 라벨 파일

입력:
    data/labeled/human_20.csv           직접 붙인 라벨 (aspect, complaint). 20문장
    (AI 라벨은 ai_on_human_200.csv에서 같은 sentence_id를 찾아 비교)
    data/labeled/ai_on_human_200.csv    같은 200문장에 AI가 붙인 라벨 (사람 라벨을 보지 않고)
    data/labeled/ai_2000_reviewed.csv   (있으면) AI 라벨 2,000문장 검수본. edited=1이 직접 고친 행

출력:
    data/labeled/agreement_report.json  일치율, Cohen's kappa, 혼동행렬, 검수 수정 비율
    data/labeled/disagreements.csv      사람과 AI가 다르게 붙인 문장 (가이드 수정 근거)

Cohen's kappa: 두 라벨러가 우연히 일치할 확률을 빼고 본 일치도.
    kappa = (관측 일치율 - 우연 일치율) / (1 - 우연 일치율)
    대략 0.41~0.60 보통, 0.61~0.80 상당한 일치, 0.81 이상 거의 완전한 일치 (Landis & Koch, 1977)
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "data" / "labeled"
ASPECTS = ["과금", "시스템·밸런스", "매칭·유저", "서버·기술", "운영·정책", "재미·기타"]


def load(name):
    df = pd.read_csv(LAB / name, dtype={"sentence_id": str})
    for c in ["aspect", "complaint"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def main(human_file="human_20.csv"):
    human = load(human_file)
    ai = load("ai_on_human_200.csv")
    missing = human[human[["aspect", "complaint"]].isna().any(axis=1)]
    if len(missing):
        raise SystemExit(f"{human_file}에 라벨이 비어 있는 행이 {len(missing)}개 있습니다.")

    m = human.merge(ai[["sentence_id", "aspect", "complaint"]], on="sentence_id", suffixes=("_human", "_ai"))
    if len(m) != len(human):
        print(f"주의: AI 라벨과 매칭된 문장이 {len(m)}/{len(human)}개입니다.")
    m = m.dropna(subset=["aspect_ai", "complaint_ai"])

    report = {"human_file": human_file, "n": int(len(m))}
    if len(m) < 50:
        report["주의"] = f"표본 {len(m)}문장. kappa의 신뢰구간이 넓으니 참고치로만 해석할 것"
    for col, labels in [("aspect", list(range(6))), ("complaint", [0, 1])]:
        h, a = m[f"{col}_human"].astype(int), m[f"{col}_ai"].astype(int)
        report[col] = {
            "일치율": round(float((h == a).mean()), 3),
            "cohen_kappa": round(float(cohen_kappa_score(h, a, labels=labels)), 3),
            "혼동행렬(행=사람, 열=AI)": confusion_matrix(h, a, labels=labels).tolist(),
        }
    # 자주 엇갈린 측면 쌍
    d = m[m.aspect_human != m.aspect_ai]
    pairs = (d.apply(lambda r: " ↔ ".join(sorted([ASPECTS[int(r.aspect_human)], ASPECTS[int(r.aspect_ai)]])), axis=1)
             .value_counts().head(5))
    report["aspect"]["자주_엇갈린_쌍"] = pairs.to_dict()

    dis = m[(m.aspect_human != m.aspect_ai) | (m.complaint_human != m.complaint_ai)]
    dis[["sentence_id", "game", "sentence", "aspect_human", "aspect_ai", "complaint_human", "complaint_ai", "memo"]] \
        .to_csv(LAB / "disagreements.csv", index=False, encoding="utf-8-sig")

    reviewed = LAB / "ai_2000_reviewed.csv"
    if reviewed.exists():
        r = pd.read_csv(reviewed)
        r["edited"] = pd.to_numeric(r.get("edited", 0), errors="coerce").fillna(0).astype(int)
        report["AI라벨_검수"] = {"검수_문장": int(len(r)), "수정_문장": int(r.edited.sum()),
                              "수정_비율": round(float(r.edited.mean()), 3)}

    (LAB / "agreement_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"\n엇갈린 문장 {len(dis)}개 → data/labeled/disagreements.csv")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])
