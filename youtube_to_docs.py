"""
Fetch YouTube video transcripts and save them as .txt files in docs/,
so they can be indexed by ingest.py.

Accepts individual video URLs/IDs, or a channel URL (all videos on that channel).

Examples:
  python youtube_to_docs.py https://www.youtube.com/watch?v=dQw4w9WgXcQ
  python youtube_to_docs.py https://www.youtube.com/@somechannel --limit 10
"""

import argparse
import re
import sys
import time
from pathlib import Path

DOCS_DIR = Path("docs")
DEFAULT_LIMIT = 20     # safety cap so a whole channel isn't pulled in by accident
DEFAULT_DELAY = 3.0    # seconds between transcript requests, to avoid YouTube rate limiting


def is_channel_url(url: str) -> bool:
    is_video = "watch?v=" in url or "youtu.be/" in url or "/shorts/" in url
    looks_like_channel = any(marker in url for marker in ("/channel/", "/@", "/c/", "/user/"))
    return looks_like_channel and not is_video


def extract_video_id(url_or_id: str) -> str:
    """Accepts a full YouTube video URL or a bare video ID and returns the video ID."""
    match = re.search(r"(?:v=|youtu\.be/|/embed/|/shorts/)([\w-]{11})", url_or_id)
    if match:
        return match.group(1)
    if re.fullmatch(r"[\w-]{11}", url_or_id):
        return url_or_id
    raise ValueError(f"Could not extract a video ID from: {url_or_id}")


def get_channel_video_ids(channel_url: str, limit: int, tabs=("videos", "streams")) -> list[str]:
    """Lists video IDs across one or more channel tabs (regular uploads + past livestreams)."""
    from yt_dlp import YoutubeDL

    base_url = channel_url.rstrip("/")
    for known_tab in ("videos", "streams", "shorts"):
        if base_url.endswith(f"/{known_tab}"):
            base_url = base_url[: -(len(known_tab) + 1)]
            break

    ydl_opts = {"extract_flat": True, "quiet": True, "skip_download": True}
    ids: list[str] = []
    seen: set[str] = set()

    with YoutubeDL(ydl_opts) as ydl:
        for tab in tabs:
            if len(ids) >= limit:
                break
            tab_url = f"{base_url}/{tab}"
            try:
                info = ydl.extract_info(tab_url, download=False)
            except Exception as exc:
                print(f"  Could not list '{tab}' tab: {exc}")
                continue
            entries = info.get("entries", []) or []
            new_count = 0
            for entry in entries:
                if entry and entry.get("id") and entry["id"] not in seen:
                    seen.add(entry["id"])
                    ids.append(entry["id"])
                    new_count += 1
                if len(ids) >= limit:
                    break
            print(f"  '{tab}' tab: {new_count} video(s) added")

    return ids[:limit]


def fetch_transcript(video_id: str) -> str:
    from youtube_transcript_api import YouTubeTranscriptApi

    ytt_api = YouTubeTranscriptApi()
    fetched = ytt_api.fetch(video_id, languages=["de", "en"])
    return " ".join(snippet.text for snippet in fetched)


def save_transcript(video_id: str) -> None:
    try:
        print(f"Fetching transcript for {video_id}...")
        text = fetch_transcript(video_id)
    except Exception as exc:
        print(f"  Skipped ({video_id}): {exc}")
        return

    out_path = DOCS_DIR / f"youtube_{video_id}.txt"
    out_path.write_text(text, encoding="utf-8")
    print(f"  Saved: {out_path} ({len(text)} characters)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Save YouTube transcripts as .txt files in docs/.")
    parser.add_argument("sources", nargs="+", help="Video URLs/IDs and/or channel URLs")
    parser.add_argument(
        "--limit", type=int, default=DEFAULT_LIMIT,
        help=f"Max videos to pull per channel (default: {DEFAULT_LIMIT})",
    )
    parser.add_argument(
        "--delay", type=float, default=DEFAULT_DELAY,
        help=f"Seconds to wait between transcript requests, to avoid rate limiting (default: {DEFAULT_DELAY})",
    )
    args = parser.parse_args()

    try:
        from youtube_transcript_api import YouTubeTranscriptApi  # noqa: F401
    except ImportError:
        print("Missing dependency. Install requirements first:")
        print("  pip install -r requirements.txt")
        sys.exit(1)

    DOCS_DIR.mkdir(exist_ok=True)

    for source in args.sources:
        if is_channel_url(source):
            try:
                from yt_dlp import YoutubeDL  # noqa: F401
            except ImportError:
                print("Missing dependency 'yt-dlp'. Install requirements first:")
                print("  pip install -r requirements.txt")
                sys.exit(1)

            print(f"Listing videos for channel: {source} (limit {args.limit})")
            try:
                video_ids = get_channel_video_ids(source, args.limit)
            except Exception as exc:
                print(f"  Could not list channel videos: {exc}")
                continue
            print(f"  Found {len(video_ids)} video(s) to process")
            for i, video_id in enumerate(video_ids):
                if i > 0:
                    time.sleep(args.delay)
                save_transcript(video_id)
        else:
            try:
                video_id = extract_video_id(source)
            except ValueError as exc:
                print(f"  Skipped ({source}): {exc}")
                continue
            save_transcript(video_id)

    print("\nDone. Run 'python ingest.py' to index the new files.")


if __name__ == "__main__":
    main()
