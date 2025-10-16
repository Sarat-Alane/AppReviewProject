# python/extract_reviews.py
import os
import pandas as pd
from datetime import datetime
from google_play_scraper import reviews, Sort
from db import get_collection
from dotenv import load_dotenv
import pathlib
import time

load_dotenv()

APPS = {
    "Facebook": "com.facebook.katana",
    "WhatsApp": "com.whatsapp",
    "Facebook Messenger": "com.facebook.orca",
    "Instagram": "com.instagram.android",
    "TikTok": "com.zhiliaoapp.musically",
    "Subway Surfers": "com.kiloo.subwaysurf",
    "Facebook Lite": "com.facebook.lite",
    "Microsoft Word": 'com.microsoft.office.word',
    "Microsoft PowerPoint": "com.microsoft.office.powerpoint",
    "Snapchat": "com.snapchat.android",
    "SHAREit": "com.lenovo.anyshare.gps",
    "Netflix": "com.netflix.mediaclient",
    "Twitter": "com.twitter.android",
    "Flipboard": "flipboard.app",
    "Candy Crush Saga": "com.king.candycrushsaga",
    "Skype": "com.skype.raider",
    "Spotify": "com.spotify.music",
    "Dropbox": "com.dropbox.android",
    "Viber": "com.viber.voip",
    "LINE": "jp.naver.line.android"
}

SORT = Sort.NEWEST
N_REVIEWS_PER_APP = 10  # set smaller when testing, e.g., 200

DATA_DIR = pathlib.Path(__file__).parent / "data"

def ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

def timestamped_dir():
    now = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    d = DATA_DIR / now
    d.mkdir(parents=True, exist_ok=True)
    return d

def extract_all(apps=APPS, n_reviews=N_REVIEWS_PER_APP, lang='en', country='us'):
    """
    Returns a concatenated pandas DataFrame of all reviews for all apps.
    """
    all_dfs = []
    for app_name, app_id in apps.items():
        print(f"Fetching {n_reviews} reviews for {app_name} ({app_id}) ...")
        try:
            r, _ = reviews(
                app_id,
                lang=lang,
                country=country,
                sort=SORT,
                count=n_reviews,
                filter_score_with=None
            )
        except Exception as e:
            print(f"Error fetching {app_name}: {e}. Sleeping 2s and skipping.")
            time.sleep(2)
            continue

        if not r:
            continue

        temp_df = pd.DataFrame(r)
        # Some results might not include all fields; ensure consistent columns
        temp_df['app'] = app_name
        all_dfs.append(temp_df)
        print(f"Fetched {len(temp_df)} reviews for {app_name}.")

    if all_dfs:
        df = pd.concat(all_dfs, ignore_index=True, sort=False)

        # 🧹 Clean up datetime columns before insert
        for col in df.columns:
            if "time" in col.lower() or "date" in col.lower() or col == "at":
                # Convert to naive datetime (remove tzinfo)
                df[col] = pd.to_datetime(df[col], errors="coerce").dt.tz_localize(None)

        # Drop rows where all values are NaN (optional cleanup)
        df.dropna(how="all", inplace=True)

        # Convert NaT to None for MongoDB compatibility
        df = df.replace({pd.NaT: None})

    else:
        df = pd.DataFrame()
    return df

def save_csv_snapshots(df: pd.DataFrame, out_dir):
    # Save per-app CSV and combined
    combined_path = out_dir / "all_combined.csv"
    df.to_csv(combined_path, index=False)
    for app_name, group in df.groupby("app"):
        fname = f"{app_name.replace(' ', '_')}.csv"
        (out_dir / fname).to_csv(group.to_csv(index=False), index=False)

def save_csvs_proper(df: pd.DataFrame, out_dir):
    # Correct saving per app and combined
    combined_path = out_dir / "all_combined.csv"
    df.to_csv(combined_path, index=False)
    for app_name, group in df.groupby("app"):
        fname = f"{app_name.replace(' ', '_')}.csv"
        group.to_csv(out_dir / fname, index=False)

def insert_into_mongo(df: pd.DataFrame):
    coll = get_collection()
    if df.empty:
        print("No data to insert.")
        return {"inserted": 0, "errors": 0}
    # Convert datetimes to ISO format to be safely stored in Mongo
    df_copy = df.copy()
    if 'at' in df_copy.columns:
        df_copy['at'] = df_copy['at'].apply(lambda x: x if pd.isna(x) else x)
    # Convert DataFrame -> list of dicts
    records = df_copy.to_dict(orient='records')
    # Bulk insert ignoring duplicates (we rely on unique index). We do naive try/except per chunk.
    inserted = 0
    errors = 0
    CHUNK = 1000
    for i in range(0, len(records), CHUNK):
        chunk = records[i:i+CHUNK]
        try:
            res = coll.insert_many(chunk, ordered=False)
            inserted += len(res.inserted_ids)
        except Exception as e:
            # ordered=False + unique index will throw BulkWriteError for duplicates; we continue
            print(f"Bulk insert error for chunk starting {i}: {e}")
            # we don't try to individually insert here to keep speed. Duplicates are expected.
            errors += 1
    print(f"Inserted chunks processed. Inserted IDs (approx): {inserted}. Errors: {errors}")
    return {"inserted": inserted, "errors": errors}

def run_full_extraction():
    ensure_data_dir()
    out_dir = timestamped_dir()
    df = extract_all()
    if df.empty:
        print("No reviews fetched.")
        return
    save_csvs_proper(df, out_dir)
    res = insert_into_mongo(df)
    print("Done. Snapshot saved to:", out_dir)
    return {"snapshot_dir": str(out_dir), "mongo_result": res}

if __name__ == "__main__":
    # For command-line run
    run_full_extraction()
