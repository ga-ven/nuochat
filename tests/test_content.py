import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx
import httpcore

from nuochat.config import AppConfig
from nuochat.content import (
    ContentResolver, FileHint, _PinnedSyncBackend, extract_file_hint, extract_urls,
    is_article_card, is_file_card, validate_public_url,
)


class ContentDetectionTests(unittest.TestCase):
    def test_urls_are_deduplicated_and_punctuation_is_removed(self):
        urls = extract_urls(
            "看这个 https://example.com/a?x=1。 再看 https://example.com/a?x=1，"
            "以及 http://example.org/b)。"
        )
        self.assertEqual(urls, [
            "https://example.com/a?x=1", "http://example.org/b",
        ])

    def test_urls_stop_before_ocr_concatenated_chinese_text(self):
        self.assertEqual(
            extract_urls("https://example.com/请读取这个链接"),
            ["https://example.com/"],
        )
        self.assertEqual(
            extract_urls("https://example.com/course?x=1请回复收到"),
            ["https://example.com/course?x=1"],
        )

    def test_wechat_single_letter_size_units_are_recognized(self):
        hint = extract_file_hint("卢华星-简历(1).PDF PDF 364.7K")
        self.assertEqual(hint.name, "卢华星-简历(1).PDF")
        self.assertEqual(hint.size_bytes, int(364.7 * 1024))
        self.assertEqual(hint.size_tolerance_bytes, 102)
        self.assertTrue(is_file_card("卢华星-简历(1).PDF PDF 364.7K"))
        self.assertEqual(extract_file_hint("说明.md 2M").size_bytes, 2 * 1024 ** 2)
        self.assertEqual(extract_file_hint("说明.md 1.25G").size_bytes,
                         int(1.25 * 1024 ** 3))

    def test_code_file_cards_are_recognized_without_treating_prose_as_card(self):
        for filename in ("demo.py", "app.js", "main.ts", "config.env.example"):
            with self.subTest(filename=filename):
                text = f"[文件] {filename} 7 B"
                self.assertEqual(extract_file_hint(text).name, filename)
                self.assertTrue(is_file_card(text))
                self.assertFalse(is_file_card(f"请把 {filename} 发给我"))

    def test_file_card_and_article_markers_are_conservative(self):
        text = "[文件] 课程说明.pdf 1.5 MB"
        hint = extract_file_hint(text)
        self.assertEqual(hint.name, "课程说明.pdf")
        self.assertEqual(hint.size_bytes, int(1.5 * 1024 * 1024))
        self.assertTrue(is_file_card(text))
        self.assertFalse(is_file_card("请把 report.pdf 发给我"))
        byte_hint = extract_file_hint("[文件] 课程说明.txt 123字节")
        self.assertEqual(byte_hint.size_bytes, 123)
        self.assertEqual(byte_hint.size_label, "123 字节")
        self.assertTrue(is_article_card("公众号文章：秋季课程安排 来自示例公众号"))
        self.assertFalse(is_article_card("我们公众号明天休息"))


class UrlSafetyTests(unittest.TestCase):
    def test_private_and_local_addresses_are_rejected(self):
        for url in (
            "http://127.0.0.1/admin",
            "http://10.0.0.8/file",
            "http://localhost/file",
            "https://service.internal/file",
            "file:///etc/passwd",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_public_url(url, resolver=lambda host, port: ["93.184.216.34"])

    def test_public_host_requires_all_resolved_addresses_to_be_public(self):
        resolver = lambda host, port: ["93.184.216.34"]
        self.assertEqual(
            validate_public_url("https://example.com/page", resolver=resolver),
            "https://example.com/page",
        )
        with self.assertRaises(ValueError):
            validate_public_url(
                "https://mixed.example/page",
                resolver=lambda host, port: ["93.184.216.34", "192.168.1.2"],
            )


class PinnedConnectionTests(unittest.TestCase):
    def test_connection_uses_only_the_validated_numeric_address(self):
        backend = _PinnedSyncBackend()
        backend.pin("example.com", 443, ["93.184.216.34"])
        stream = object()
        with patch("httpcore.SyncBackend.connect_tcp", return_value=stream) as connect:
            self.assertIs(backend.connect_tcp("example.com", 443), stream)
        connect.assert_called_once_with(
            "93.184.216.34", 443, timeout=None, local_address=None,
            socket_options=None,
        )

    def test_unpinned_connection_fails_closed(self):
        with self.assertRaises(httpcore.ConnectError):
            _PinnedSyncBackend().connect_tcp("example.com", 443)


class ContentResolverTests(unittest.TestCase):
    def make_resolver(self, handler, **overrides):
        config = replace(AppConfig(), understand_content=True, **overrides)
        return ContentResolver(
            config,
            transport=httpx.MockTransport(handler),
            resolver=lambda host, port: ["93.184.216.34"],
            monotonic=lambda: 100.0,
        )

    def test_html_body_is_extracted_and_cached(self):
        calls = []

        def handler(request):
            calls.append(str(request.url))
            return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=(
                "<html><head><title>课程说明</title><style>隐藏样式</style></head>"
                "<body><nav>导航</nav><article><h1>课程说明</h1>"
                "<p>先确认年级，再安排试听。</p><script>alert('x')</script>"
                "</article></body></html>"
            ).encode("utf-8"))

        resolver = self.make_resolver(handler)
        references = resolver.resolve_urls(["https://example.com/course"])
        self.assertEqual(len(references), 1)
        reference = references[0]
        self.assertEqual(reference.status, "ok")
        self.assertEqual(reference.title, "课程说明")
        self.assertIn("先确认年级", reference.text)
        self.assertNotIn("alert", reference.text)
        self.assertNotIn("隐藏样式", reference.text)
        resolver.resolve_urls(["https://example.com/course"])
        self.assertEqual(len(calls), 1)

    def test_redirect_to_private_address_is_blocked(self):
        def handler(request):
            return httpx.Response(
                302, headers={"location": "http://127.0.0.1/private"},
            )

        reference = self.make_resolver(handler).resolve_urls(
            ["https://example.com/redirect"],
        )[0]
        self.assertEqual(reference.status, "failed")
        self.assertIn("内网", reference.detail)

    def test_large_or_non_text_content_is_rejected_without_crashing(self):
        def handler(request):
            if request.url.path == "/large":
                return httpx.Response(
                    200, headers={"content-type": "text/plain"},
                    content=b"a" * (300 * 1024),
                )
            return httpx.Response(
                200, headers={"content-type": "application/octet-stream"},
                content=b"binary",
            )

        resolver = self.make_resolver(handler, content_max_bytes=256 * 1024)
        references = resolver.resolve_urls([
            "https://example.com/large", "https://example.com/binary",
        ])
        self.assertEqual([item.status for item in references], ["failed", "failed"])

    def test_deeply_nested_link_json_is_a_controlled_failure(self):
        payload = ("[" * 2_000 + "0" + "]" * 2_000).encode("utf-8")

        def handler(request):
            return httpx.Response(
                200, headers={"content-type": "application/json"}, content=payload,
            )

        reference = self.make_resolver(handler).resolve_urls(
            ["https://example.com/deep.json"],
        )[0]
        self.assertEqual(reference.status, "failed")
        self.assertIn("层级过深", reference.detail)

    def test_proxy_mode_does_not_fetch_unpinnable_links(self):
        calls = []

        def handler(request):
            calls.append(str(request.url))
            return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"ok")

        resolver = self.make_resolver(handler, use_proxy=True, proxy_url="http://proxy.local")
        reference = resolver.resolve_urls(["https://example.com/course"])[0]
        self.assertEqual(reference.status, "failed")
        self.assertIn("代理", reference.detail)
        self.assertEqual(calls, [])

    def test_hostname_is_resolved_once_per_request(self):
        resolutions = []

        def resolve(host, port):
            resolutions.append((host, port))
            return ["93.184.216.34"]

        def handler(request):
            return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"ok")

        resolver = ContentResolver(
            AppConfig(), transport=httpx.MockTransport(handler), resolver=resolve,
        )
        reference = resolver.resolve_urls(["https://example.com/course"])[0]
        self.assertEqual(reference.status, "ok")
        self.assertEqual(resolutions, [("example.com", 443)])

    def test_dns_resolution_is_covered_by_absolute_deadline(self):
        clock = [100.0]
        calls = []

        def slow_resolve(host, port):
            clock[0] = 120.0
            return ["93.184.216.34"]

        def handler(request):
            calls.append(str(request.url))
            return httpx.Response(200, content=b"ok")

        resolver = ContentResolver(
            replace(AppConfig(), content_timeout=5.0),
            transport=httpx.MockTransport(handler), resolver=slow_resolve,
            monotonic=lambda: clock[0],
        )
        reference = resolver.resolve_urls(["https://example.com/course"])[0]
        self.assertEqual(reference.status, "failed")
        self.assertIn("超时", reference.detail)
        self.assertEqual(calls, [])

    def test_streaming_body_is_covered_by_absolute_deadline(self):
        clock = [100.0]

        class DeadlineStream(httpx.SyncByteStream):
            def __iter__(self):
                yield b"first"
                clock[0] = 120.0
                yield b"second"

        def handler(request):
            return httpx.Response(
                200, headers={"content-type": "text/plain"}, stream=DeadlineStream(),
            )

        resolver = ContentResolver(
            replace(AppConfig(), content_timeout=5.0),
            transport=httpx.MockTransport(handler),
            resolver=lambda host, port: ["93.184.216.34"],
            monotonic=lambda: clock[0],
        )
        reference = resolver.resolve_urls(["https://example.com/course"])[0]
        self.assertEqual(reference.status, "failed")
        self.assertIn("超时", reference.detail)

    def test_file_is_matched_by_name_and_parsed_locally(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "课程说明.txt"
            path.write_text("先确认年级。\n收费需要核实。", encoding="utf-8")
            resolver = self.make_resolver(
                lambda request: httpx.Response(500),
                received_files_dir=directory,
            )
            reference = resolver.resolve_file(
                FileHint(path.name, path.stat().st_size), since=time.time() - 60,
            )
            self.assertEqual(reference.status, "ok")
            self.assertIn("收费需要核实", reference.text)
            self.assertEqual(reference.source, path.name)

    def test_downloaded_wechat_file_is_copied_to_receive_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            source = home / "Documents" / "WeChat Files" / "account" / "FileStorage" / "课程说明.txt"
            source.parent.mkdir(parents=True)
            source.write_text("唯一标记：NUOCHAT-E2E-20261128", encoding="utf-8")
            received = root / "received"
            received.mkdir()
            resolver = self.make_resolver(
                lambda request: httpx.Response(500), received_files_dir=str(received),
            )
            hint = FileHint(source.name, source.stat().st_size)
            since = time.time() - 60
            with patch("nuochat.content.Path.home", return_value=home):
                not_saved = resolver.resolve_file(hint, since=since)
                reference = resolver.resolve_file(
                    hint, since=since, wait=0.05, save_to_received_dir=True,
                    stable_for=0.01,
                )
            self.assertEqual(not_saved.status, "failed")
            self.assertEqual(reference.status, "ok")
            copies = list(received.iterdir())
            self.assertEqual(len(copies), 1)
            self.assertEqual(copies[0].name, source.name)
            self.assertIn("NUOCHAT-E2E-20261128", copies[0].read_text(encoding="utf-8"))
            self.assertEqual(reference.source, copies[0].name)

    def test_receive_copy_does_not_overwrite_an_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            source = home / "Documents" / "WeChat Files" / "account" / "FileStorage" / "课程说明.txt"
            source.parent.mkdir(parents=True)
            source.write_text("新下载内容", encoding="utf-8")
            received = root / "received"
            received.mkdir()
            existing = received / source.name
            existing.write_text("必须保留的旧内容", encoding="utf-8")
            old = time.time() - 3600
            os.utime(existing, (old, old))
            resolver = self.make_resolver(
                lambda request: httpx.Response(500), received_files_dir=str(received),
            )
            with patch("nuochat.content.Path.home", return_value=home):
                reference = resolver.resolve_file(
                    FileHint(source.name, source.stat().st_size),
                    since=time.time() - 60, save_to_received_dir=True,
                )
            self.assertEqual(reference.status, "ok")
            self.assertEqual(existing.read_text(encoding="utf-8"), "必须保留的旧内容")
            copies = [path for path in received.iterdir() if path != existing]
            self.assertEqual(len(copies), 1)
            self.assertTrue(copies[0].name.startswith("课程说明__received-"))
            self.assertEqual(copies[0].read_text(encoding="utf-8"), "新下载内容")

    def test_unsupported_download_is_not_copied_to_receive_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            source = home / "Documents" / "WeChat Files" / "account" / "FileStorage" / "setup.exe"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"not-a-real-executable")
            received = root / "received"
            received.mkdir()
            resolver = self.make_resolver(
                lambda request: httpx.Response(500), received_files_dir=str(received),
            )
            with patch("nuochat.content.Path.home", return_value=home):
                reference = resolver.resolve_file(
                    FileHint(source.name, source.stat().st_size),
                    since=time.time() - 60, save_to_received_dir=True,
                )
            self.assertEqual(reference.status, "failed")
            self.assertIn("不支持", reference.detail)
            self.assertEqual(list(received.iterdir()), [])

    def test_oversized_download_is_not_copied_to_receive_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            source = home / "Documents" / "WeChat Files" / "account" / "FileStorage" / "过大.txt"
            source.parent.mkdir(parents=True)
            source.write_text("12345", encoding="utf-8")
            received = root / "received"
            received.mkdir()
            resolver = self.make_resolver(
                lambda request: httpx.Response(500), received_files_dir=str(received),
                content_max_bytes=4,
            )
            with patch("nuochat.content.Path.home", return_value=home):
                reference = resolver.resolve_file(
                    FileHint(source.name, source.stat().st_size),
                    since=time.time() - 60, save_to_received_dir=True,
                )
            self.assertEqual(reference.status, "failed")
            self.assertEqual(list(received.iterdir()), [])

    def test_receive_copy_rejects_source_outside_search_roots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "outside" / "课程.txt"
            source.parent.mkdir()
            source.write_text("不得复制", encoding="utf-8")
            allowed = root / "allowed"
            allowed.mkdir()
            received = root / "received"
            resolver = self.make_resolver(
                lambda request: httpx.Response(500), received_files_dir=str(received),
            )
            with self.assertRaises(OSError):
                resolver._save_to_received_dir(source, allowed_roots=[allowed])
            self.assertFalse(received.exists())

    def test_truncated_file_scan_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "a" / "同名.txt"
            second = root / "b" / "同名.txt"
            first.parent.mkdir()
            second.parent.mkdir()
            first.write_text("第一个", encoding="utf-8")
            second.write_text("第二个", encoding="utf-8")
            resolver = self.make_resolver(lambda request: httpx.Response(500))
            walk = [
                (str(first.parent), [], [first.name]),
                (str(second.parent), [], [second.name]),
            ]
            with patch("nuochat.content._MAX_FILE_SCAN_ENTRIES", 1), \
                    patch("nuochat.content.os.walk", return_value=iter(walk)):
                found = resolver.find_file(first.name, roots=[root])
            self.assertIsNone(found)

    def test_growing_download_is_not_published_as_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            source = home / "Documents" / "WeChat Files" / "account" / "FileStorage" / "增长.txt"
            source.parent.mkdir(parents=True)
            source.write_text("abc", encoding="utf-8")
            old = time.time() - 10
            os.utime(source, (old, old))
            received = root / "received"
            received.mkdir()

            def grow(_seconds):
                with source.open("a", encoding="utf-8") as stream:
                    stream.write("d")
                os.utime(source, None)

            config = replace(
                AppConfig(), understand_content=True,
                received_files_dir=str(received),
            )
            resolver = ContentResolver(
                config, transport=httpx.MockTransport(lambda request: httpx.Response(500)),
                sleep=grow,
            )
            with patch("nuochat.content.Path.home", return_value=home):
                reference = resolver.resolve_file(
                    FileHint(source.name, 3), since=time.time() - 60,
                    wait=0.01, save_to_received_dir=True, stable_for=0.001,
                )
            self.assertEqual(reference.status, "failed")
            self.assertEqual(list(received.iterdir()), [])

    def test_displayed_rounded_file_size_does_not_block_exact_name_match(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "课程说明.txt"
            path.write_text("A" * (17 * 1024 + 300), encoding="utf-8")
            resolver = self.make_resolver(
                lambda request: httpx.Response(500), received_files_dir=directory,
            )
            reference = resolver.resolve_file(
                extract_file_hint(f"[文件] {path.name} 17 KB"), since=time.time() - 60,
            )
            self.assertEqual(reference.status, "ok")
            self.assertIn("AAAA", reference.text)
            self.assertLess(len(reference.text), 18 * 1024)

    def test_wrong_size_and_ambiguous_same_name_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "a" / "nuochat-ambiguous-test.txt"
            second = root / "b" / "nuochat-ambiguous-test.txt"
            first.parent.mkdir()
            second.parent.mkdir()
            first.write_text("wrong file", encoding="utf-8")
            second.write_text("also wrong", encoding="utf-8")
            resolver = self.make_resolver(
                lambda request: httpx.Response(500), received_files_dir=directory,
            )
            since = time.time() - 60
            wrong_size = resolver.resolve_file(
                extract_file_hint(f"[文件] {first.name} 11 B"), since=since,
            )
            self.assertEqual(wrong_size.status, "failed")
            first.write_text("correct", encoding="utf-8")
            matching = resolver.resolve_file(
                extract_file_hint(f"[文件] {first.name} 7 B"), since=since,
            )
            self.assertEqual(matching.status, "ok")
            self.assertIn("correct", matching.text)
            second.write_text("correct", encoding="utf-8")
            ambiguous = resolver.resolve_file(
                extract_file_hint(f"[文件] {first.name} 7 B"), since=since,
            )
            self.assertEqual(ambiguous.status, "failed")

    def test_same_extension_and_size_never_substitute_for_exact_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wanted = root / "课程说明.txt"
            unrelated = root / "其他资料.txt"
            wanted.write_text("wrong", encoding="utf-8")
            unrelated.write_text("secret", encoding="utf-8")
            resolver = self.make_resolver(
                lambda request: httpx.Response(500), received_files_dir=directory,
            )
            reference = resolver.resolve_file(
                FileHint(wanted.name, unrelated.stat().st_size),
                since=time.time() - 60,
            )
            self.assertEqual(reference.status, "failed")
            self.assertNotIn("secret", reference.text)

    def test_old_files_and_unsupported_executables_are_not_used(self):
        with tempfile.TemporaryDirectory() as directory:
            old = Path(directory) / "旧文件.txt"
            old.write_text("旧内容", encoding="utf-8")
            os.utime(old, (time.time() - 3600, time.time() - 3600))
            executable = Path(directory) / "setup.exe"
            executable.write_bytes(b"not-a-real-executable")
            resolver = self.make_resolver(
                lambda request: httpx.Response(500), received_files_dir=directory,
            )
            old_reference = resolver.resolve_file(
                FileHint(old.name), since=time.time() - 60,
            )
            executable_reference = resolver.resolve_file(
                FileHint(executable.name), since=time.time() - 60,
            )
            self.assertEqual(old_reference.status, "failed")
            self.assertEqual(executable_reference.status, "failed")
            self.assertIn("不支持", executable_reference.detail)

    def test_path_traversal_in_ocr_filename_is_rejected(self):
        resolver = self.make_resolver(lambda request: httpx.Response(500))
        self.assertIsNone(resolver.find_file("../secret.txt", wait=0))


if __name__ == "__main__":
    unittest.main()
