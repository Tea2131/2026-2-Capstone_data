"""언어별 리뷰 편향 확인용 통계 수집.

한국어 리뷰만 분석하는 이유(언어 필터링 근거)를 보이기 위해, 두 게임의
언어별 리뷰 수·부정 비율과 오버워치 2 간체자(schinese) 리뷰의 시기별 분포를 받는다.
리뷰 본문은 받지 않고 API의 query_summary(집계값)만 쓴다.

출력: data/raw/language_stats.json
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
APPS = {"ow2": 2357570, "apex": 1172470}
LANGS = ["all", "schinese", "tchinese", "english", "russian", "koreana", "japanese"]


def summary(appid, lang, start=None, end=None):
    p = {"appid": appid, "languages[0]": lang, "filter": 1, "purchase_type": 1,
         "num_per_page": 1, "filter_offtopic_activity": "false"}
    if start:
        p.update(date_range_start=int(start.timestamp()), date_range_end=int(end.timestamp()))
    q = requests.get(URL, params=p, timeout=30).json()["response"].get("query_summary", {})
    time.sleep(0.5)
    return {"total": q.get("total_reviews", 0), "negative": q.get("total_negative", 0)}


def month_ranges(y0, m0, y1, m1):
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        yield f"{y}-{m:02d}", datetime(y, m, 1, tzinfo=timezone.utc), datetime(ny, nm, 1, tzinfo=timezone.utc)
        y, m = ny, nm


def main():
    out = {"collected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "by_language": {}, "ow2_monthly": {}}
    for g, app in APPS.items():
        out["by_language"][g] = {lang: summary(app, lang) for lang in LANGS}
        print(g, out["by_language"][g])
    for lab, s, e in month_ranges(2023, 8, 2026, 12):
        out["ow2_monthly"][lab] = {lang: summary(APPS["ow2"], lang, s, e) for lang in ["schinese", "koreana"]}
        print(lab, out["ow2_monthly"][lab])
    (ROOT / "data" / "raw" / "language_stats.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
