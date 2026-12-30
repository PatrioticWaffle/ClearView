"""Page links: resolver output protocol (read by ClearView Native) and CLI download routing."""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from media_restorer import cli, url_input


class TestUrlInput(unittest.TestCase):
    def test_is_url(self) -> None:
        self.assertTrue(url_input.is_url("https://example.com/watch?v=1"))
        self.assertTrue(url_input.is_url("  HTTP://example.com/a.mp4"))
        self.assertFalse(url_input.is_url("/home/me/video.mp4"))
        self.assertFalse(url_input.is_url(Path("clip.mkv")))

    def test_resolve_prints_line_protocol(self) -> None:
        fake = {
            "url": "https://cdn.example.com/v.mp4?sig=1",
            "headers": {"User-Agent": "UA/1", "Referer": "https://example.com/watch\tx"},
            "is_live": False,
            "title": "A\ntitle",
        }
        out = io.StringIO()
        with mock.patch.object(url_input, "resolve_stream", return_value=fake), contextlib.redirect_stdout(out):
            self.assertEqual(url_input.main(["--resolve", "https://example.com/watch"]), 0)
        lines = out.getvalue().splitlines()
        self.assertIn("URL\thttps://cdn.example.com/v.mp4?sig=1", lines)
        self.assertIn("LIVE\t0", lines)
        self.assertIn("TITLE\tA title", lines)  # newlines can't break the protocol
        self.assertIn("HEADER\tUser-Agent\tUA/1", lines)
        self.assertIn("HEADER\tReferer\thttps://example.com/watch x", lines)

    def test_resolve_failure_reports_one_error_line(self) -> None:
        err = io.StringIO()
        with mock.patch.object(url_input, "resolve_stream", side_effect=RuntimeError("HTTP Error 403")), \
                contextlib.redirect_stderr(err):  # fmt: skip
            self.assertEqual(url_input.main(["--resolve", "https://example.com/x"]), 1)
        self.assertEqual(err.getvalue().strip(), "ERROR\tHTTP Error 403")

    def test_cli_downloads_links_then_processes_the_file(self) -> None:
        local = Path("/tmp/fake [abc].mp4")
        with mock.patch.object(cli, "download", return_value=local) as dl, \
                mock.patch.object(cli, "process_video", return_value=Path("out.mp4")) as pv, \
                mock.patch.object(Path, "is_file", return_value=True), \
                contextlib.redirect_stdout(io.StringIO()):  # fmt: skip
            cli.main(["-i", "https://example.com/watch?v=1", "-o", "out.mp4"])
        dl.assert_called_once_with("https://example.com/watch?v=1")
        self.assertEqual(pv.call_args.args[0], local)


if __name__ == "__main__":
    unittest.main()
