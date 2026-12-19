"""스팀 한국어 리뷰 수집 스크립트.

사용법:
    python src/collect_reviews.py            # 두 게임 모두 수집
    python src/collect_reviews.py ow2        # 한 게임만

스팀은 2026년 10월에 구 엔드포인트(store.steampowered.com/appreviews/{appid}?json=1)를
폐기했다(요청하면 상점 메인으로 302 리다이렉트됨). 그래서 대체 Web API인
api.steampowered.com/IUserReviewsService/GetAppReviews/v1/ 을 쓴다(키 불필요).

커서 페이지네이션: 첫 요청은 cursor=* 로 보내고, 응답의 cursor 값을
다음 요청에 넣으면 다음 100건이 온다. 같은 cursor가 다시 오거나
리뷰가 0건이면 끝까지 받은 것이다.

결과:
    data/raw/{game}_reviews_raw.jsonl   API 응답 리뷰 원본 (한 줄에 한 건)
    data/raw/{game}_reviews_raw.csv     분석에 쓸 필드만 뽑은 표
    data/raw/collection_log.json        수집 일시, 건수, API가 알려준 총량
"""
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import requests

GAMES = {
    "ow2": {"appid": 2357570, "name": "Overwatch 2"},
    "rivals": {"appid": 2767030, "name": "Marvel Rivals"},
    "apex": {"appid": 1172470, "name": "Apex Legends"},
    "r6": {"appid": 359550, "name": "Rainbow Six Siege"},
}

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
PARAMS = {
    "languages[0]": "koreana",          # 한국어 리뷰만
    "filter": 1,                        # 1=Recent(작성 시각 역순). 0=Helpful은 끝까지 순회되지 않음
    "review_type": 0,                   # 0=All (추천+비추천)
    "purchase_type": 1,                 # 1=All. 무료 게임이라 기본값(0=Steam 구매)만 보면 안 된다
    "num_per_page": 100,                # 최대값
    "filter_offtopic_activity": "false",  # 리뷰 폭탄 기간 리뷰도 포함 (불만 분석이 목적이므로)
}
SLEEP_SEC = 1.0  # 요청 간격 (서버 부담을 줄이기 위해)

CSV_FIELDS = [
    "game", "recommendationid", "review", "voted_up", "timestamp_created",
    "timestamp_updated", "created_at", "votes_up", "votes_funny",
    "weighted_vote_score", "comment_count", "steam_purchase",
    "received_for_free", "written_during_early_access",
    "playtime_forever", "playtime_at_review", "playtime_last_two_weeks",
    "num_reviews", "language", "refunded",
]


def fetch_page(appid, cursor, session, retries=5):
    params = dict(PARAMS, appid=appid, cursor=cursor)
    for attempt in range(retries):
        try:
            r = session.get(URL, params=params, timeout=30)
            if r.status_code == 429:
                print("  요청 제한(429). 잠시 대기합니다.")
                time.sleep(30)
                continue
            r.raise_for_status()
            data = r.json().get("response")  # 새 API는 success 필드 없이 response로 감싼다
            if data is not None:
                return data
        except (requests.RequestException, ValueError) as e:
            print(f"  요청 실패({attempt + 1}/{retries}): {e}")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("API 요청이 계속 실패했습니다.")


def flatten(game, rv):
    a = rv.get("author", {})
    ts = rv.get("timestamp_created", 0)
    return {
        "game": game,
        "recommendationid": rv.get("recommendationid"),
        "review": rv.get("review", ""),
        "voted_up": rv.get("voted_up"),
        "timestamp_created": ts,
        "timestamp_updated": rv.get("timestamp_updated"),
        "created_at": datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "votes_up": rv.get("votes_up"),
        "votes_funny": rv.get("votes_funny"),
        "weighted_vote_score": rv.get("weighted_vote_score"),
        "comment_count": rv.get("comment_count"),
        "steam_purchase": rv.get("steam_purchase"),
        "received_for_free": rv.get("received_for_free"),
        "written_during_early_access": rv.get("written_during_early_access"),
        "playtime_forever": a.get("playtime_forever"),
        "playtime_at_review": a.get("playtime_at_review"),
        "playtime_last_two_weeks": a.get("playtime_last_two_weeks"),
        "num_reviews": a.get("num_reviews"),
        "language": rv.get("language"),
        "refunded": rv.get("refunded"),
    }


def collect(game):
    info = GAMES[game]
    appid = info["appid"]
    jsonl_path = RAW_DIR / f"{game}_reviews_raw.jsonl"
    csv_path = RAW_DIR / f"{game}_reviews_raw.csv"

    session = requests.Session()
    session.headers["User-Agent"] = "review-research-script/1.0"

    cursor, seen_cursors, seen_ids = "*", set(), set()
    total_reported = None
    n_pages = 0
    started = datetime.now()

    with open(jsonl_path, "w", encoding="utf-8") as fj, \
         open(csv_path, "w", encoding="utf-8-sig", newline="") as fc:
        writer = csv.DictWriter(fc, fieldnames=CSV_FIELDS)
        writer.writeheader()
        while True:
            data = fetch_page(appid, cursor, session)  # requests가 cursor를 URL 인코딩한다
            if total_reported is None:
                total_reported = data.get("query_summary", {}).get("total_reviews")
                print(f"[{info['name']}] API가 알려준 한국어 리뷰 총량: {total_reported}")
            reviews = data.get("reviews", [])
            n_pages += 1
            new = 0
            for rv in reviews:
                rid = rv.get("recommendationid")
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                fj.write(json.dumps(rv, ensure_ascii=False) + "\n")
                writer.writerow(flatten(game, rv))
                new += 1
            if n_pages % 20 == 0:
                print(f"  {n_pages}페이지, 누적 {len(seen_ids)}건")
            next_cursor = data.get("cursor")
            if not reviews or not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(cursor)
            cursor = next_cursor
            time.sleep(SLEEP_SEC)

    elapsed = (datetime.now() - started).total_seconds()
    print(f"[{info['name']}] 수집 완료: {len(seen_ids)}건, {n_pages}페이지, {elapsed:.0f}초")
    return {
        "game": game,
        "name": info["name"],
        "appid": appid,
        "collected_at": started.strftime("%Y-%m-%d %H:%M:%S"),
        "total_reported_by_api": total_reported,
        "n_collected": len(seen_ids),
        "n_pages": n_pages,
        "endpoint": URL,
        "params": PARAMS,
    }


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    targets = sys.argv[1:] or list(GAMES)
    log_path = RAW_DIR / "collection_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    for g in targets:
        log[g] = collect(g)
        log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
