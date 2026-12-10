"""Происхождение данных и изоляция публичной статической сборки."""

from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import urljoin, urlsplit

from scripts.build_site import ASSETS, build
from scripts.research_snapshot import snapshot


class PageLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, name, attributes):
        attributes = dict(attributes)
        if "id" in attributes:
            self.ids.add(attributes["id"])
        self.links.extend(attributes[key] for key in ("href", "src") if key in attributes)


class ResearchCenterTests(unittest.TestCase):
    def test_common_final_has_same_sample_counts_and_provenance(self):
        groups = {group["id"]: group for group in snapshot()["groups"]}
        items = {item["model"]: item for item in groups["final_combined"]["rows"]}
        self.assertEqual(set(items), {"ppocr", "cct", "tesseract", "custom"})
        for item in items.values():
            self.assertEqual((item["positive"], item["negative"]), (240, 96))
            self.assertEqual(item["revision"], "0.4" if item["model"] == "custom" else "0.3")
        self.assertEqual(items["custom"]["exact"], 163)
        self.assertTrue(all(item["positive"] == 384 for item in groups["unseen"]["rows"]))

    def test_pages_output_is_allowlisted_and_resolves_project_prefix(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            build(output)
            files = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
            expected = {"index.html", "en/index.html", ".nojekyll"} | {f"assets/{name}" for name in ASSETS}
            self.assertEqual(files, expected)
            for path in ("", "en/"):
                parser = PageLinks()
                parser.feed((output / path / "index.html").read_text())
                for link in parser.links:
                    if link.startswith("#"):
                        self.assertIn(link[1:], parser.ids)
                    elif not urlsplit(link).netloc:
                        absolute = urlsplit(urljoin("/AeroVision/" + path, link)).path
                        self.assertTrue(absolute.startswith("/AeroVision/"))
                        resolved = output / absolute.removeprefix("/AeroVision/")
                        self.assertTrue((resolved / "index.html" if absolute.endswith("/") else resolved).is_file(),
                                        (path, link))
