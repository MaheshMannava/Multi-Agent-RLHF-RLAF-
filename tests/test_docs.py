"""Check local Markdown references and public report integrity without run caches."""
import hashlib
import re
import unittest
from pathlib import Path


class DocumentationTests(unittest.TestCase):
    def test_local_references(self):
        root = Path(__file__).resolve().parents[1]
        for pattern in ("*.md", "docs/**/*.md", "reports/**/*.md"):
            for page in root.glob(pattern):
                for link in re.findall(r'\]\(([^)]+)\)', page.read_text()):
                    if "://" in link:
                        continue
                    path, _, anchor = link.partition("#")
                    target = (page.parent / path).resolve() if path else page
                    with self.subTest(page=page.name, link=link):
                        self.assertTrue(target.is_relative_to(root) and target.exists())
                        if anchor:
                            headings = re.findall(r"^#+ (.+)$", target.read_text(), re.M)
                            slugs = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                                     for h in headings}
                            self.assertIn(anchor, slugs)

    def test_public_checksums(self):
        root = Path(__file__).resolve().parents[1]
        for manifest in (root/"reports").rglob("*.sha256"):
            for line in manifest.read_text().splitlines():
                checksum, path = line.split(maxsplit=1)
                if path.startswith("reports/"):
                    with self.subTest(path=path):
                        self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),checksum)
