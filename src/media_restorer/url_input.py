"""Turn video-site page links into something FFmpeg can read, using yt-dlp.

FFmpeg can only open a direct media stream. Given a page link (a video site's watch page), it gets
HTML back, or a 403 from sites that refuse non-browser clients. yt-dlp knows how to find the real
stream behind thousands of sites and, with curl-cffi installed, can impersonate a browser.

Two uses:
  * ``resolve_stream(url)``: the direct stream URL plus the HTTP headers it must be fetched with
    (User-Agent, Referer, cookies). ClearView Native calls this through
    ``python -m media_restorer.url_input --resolve URL`` and plays the stream with FFmpeg.
  * ``download(url, dest_dir)``: a local file, for the CLI and batch queue, which need seeking,
    audio, and a known frame count.

Set CLEARVIEW_COOKIES_FROM_BROWSER (e.g. ``firefox`` or ``chrome``) for sites that need you to be
logged in; yt-dlp then reads that browser's cookies for the site.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

# Best single stream that has video. Audio isn't needed for preview/restoration in the app.
STREAM_FORMAT = "bv*/b"
# For downloads, keep the audio too; merged into mp4/mkv by FFmpeg.
DOWNLOAD_FORMAT = "bv*+ba/b"


def is_url(value: str | os.PathLike[str]) -> bool:
    s = str(value).strip().lower()
    return s.startswith(("http://", "https://"))


def _ydl_options(**extra: Any) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "noprogress": True,
    }
    browser = os.environ.get("CLEARVIEW_COOKIES_FROM_BROWSER", "").strip()
    if browser:
        opts["cookiesfrombrowser"] = (browser,)
    opts.update(extra)
    return opts


def resolve_stream(url: str) -> dict[str, Any]:
    """Return {"url", "headers", "is_live", "title"} for the best video stream behind a page link."""
    import yt_dlp

    with yt_dlp.YoutubeDL(_ydl_options(format=STREAM_FORMAT)) as ydl:
        info = ydl.extract_info(url, download=False)
        if info is None:
            raise RuntimeError(f"yt-dlp found nothing at {url}")
        if info.get("_type") == "playlist":
            entries = [e for e in info.get("entries") or [] if e]
            if not entries:
                raise RuntimeError(f"{url} is a playlist with no playable entries")
            info = entries[0]
        fmt = (info.get("requested_formats") or [info])[0]
        stream_url = fmt.get("url") or info.get("url")
        if not stream_url:
            raise RuntimeError(f"yt-dlp found no direct stream for {url}")
        headers = dict(fmt.get("http_headers") or info.get("http_headers") or {})
        try:
            cookie = ydl.cookiejar.get_cookie_header(stream_url)
        except Exception:  # noqa: BLE001 - older yt-dlp, or no cookies
            cookie = ""
        if cookie:
            headers["Cookie"] = cookie
    return {
        "url": stream_url,
        "headers": headers,
        "is_live": bool(info.get("is_live")),
        "title": info.get("title") or "",
    }


def download(url: str, dest_dir: str | os.PathLike[str] | None = None) -> Path:
    """Download the video behind ``url`` (with audio) and return the local file path."""
    import yt_dlp

    dest = Path(dest_dir) if dest_dir else Path.home() / ".cache" / "clearview" / "downloads"
    dest.mkdir(parents=True, exist_ok=True)
    opts = _ydl_options(
        format=DOWNLOAD_FORMAT,
        outtmpl=str(dest / "%(title).80B [%(id)s].%(ext)s"),
        merge_output_format="mp4/mkv",
        quiet=False,
        noprogress=False,
    )
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info is None:
            raise RuntimeError(f"yt-dlp downloaded nothing from {url}")
        if info.get("_type") == "playlist":
            info = next(e for e in info.get("entries") or [] if e)
        path = Path(info.get("filepath") or (info.get("requested_downloads") or [{}])[0].get("filepath") or "")
        if not path.is_file():
            path = Path(ydl.prepare_filename(info))
    if not path.is_file():
        raise RuntimeError(f"yt-dlp finished but the file for {url} was not found in {dest}")
    return path


def _clean(value: str) -> str:
    return value.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--resolve", metavar="URL", help="Print the direct stream and its headers (for ClearView Native)")
    group.add_argument("--download", metavar="URL", help="Download the video and print the local path")
    parser.add_argument("--dest", default=None, help="Download folder (default ~/.cache/clearview/downloads)")
    args = parser.parse_args(argv)
    try:
        if args.resolve:
            r = resolve_stream(args.resolve)
            # Line protocol read by native/src/media/url_resolver.cpp: one tab-separated record per line.
            print(f"URL\t{_clean(r['url'])}")
            print(f"LIVE\t{1 if r['is_live'] else 0}")
            print(f"TITLE\t{_clean(r['title'])}")
            for name, value in r["headers"].items():
                print(f"HEADER\t{_clean(str(name))}\t{_clean(str(value))}")
        else:
            print(download(args.download, args.dest))
    except Exception as exc:  # noqa: BLE001 - reported to the native app as one ERROR line
        print(f"ERROR\t{_clean(str(exc))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
