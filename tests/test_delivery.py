import hashlib
import os
import tempfile
import unittest
import zipfile
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from nuochat.config import AppConfig
from nuochat.delivery import (
    DeliveryError, build_delivery_plan, default_generated_files_dir,
    purge_expired_artifacts,
)
from nuochat.training import load_document


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "generated-files"

    def tearDown(self):
        self.temporary.cleanup()

    def code(self, lines=12, language="python", filename=""):
        heading = f"### 文件：{filename}\n" if filename else ""
        body = "\n".join(f"print({index})" for index in range(lines))
        return heading + f"```{language}\n{body}\n```"

    def plan(self, reply, source, config=None, request_id="request-1"):
        return build_delivery_plan(
            reply, source, config or AppConfig(), request_id, root=self.root,
        )

    def test_short_code_stays_inline(self):
        config = AppConfig()
        reply = self.code(4)
        plan = self.plan(reply, "帮我写个示例")
        self.assertEqual(plan.caption, reply)
        self.assertEqual(plan.artifacts, ())
        self.assertFalse(self.root.exists())

    def test_long_code_becomes_attachment_and_keeps_caption(self):
        config = replace(AppConfig(), file_code_lines=10)
        reply = "下面是完整示例：\n\n" + self.code(12)
        plan = self.plan(reply, "帮我看看这段代码", config)
        self.assertEqual(plan.caption, "下面是完整示例：")
        self.assertEqual(len(plan.artifacts), 1)
        artifact = plan.artifacts[0]
        self.assertEqual(artifact.filename, "generated_code.py")
        self.assertEqual(artifact.language, "python")
        self.assertTrue(artifact.path.read_text(encoding="utf-8").startswith("print(0)\n"))
        self.assertNotIn("```", plan.caption)

    def test_explicit_file_request_accepts_short_code(self):
        reply = self.code(3, filename="demo.py")
        plan = self.plan(reply, "请生成代码文件")
        self.assertEqual([item.filename for item in plan.artifacts], ["demo.py"])
        self.assertEqual(plan.caption, "已整理成附件，请查收。")

    def test_explicit_file_request_without_code_writes_reply_text(self):
        plan = self.plan("第一行\n第二行", "请把说明生成文件")
        self.assertEqual(plan.caption, "已整理成附件，请查收。")
        self.assertEqual([item.filename for item in plan.artifacts], ["回复.txt"])
        self.assertEqual(plan.artifacts[0].path.read_text(encoding="utf-8"), "第一行\n第二行\n")

    def test_word_request_creates_readable_docx_from_markdown_block(self):
        reply = (
            "### 文件：作文.docx\n"
            "```markdown\n# 我的作文\n\n这是作文正文。\n\n"
            "- 第一个要点\n- 第二个要点\n```"
        )
        plan = self.plan(reply, "请生成一个500字的word作文文档")
        self.assertEqual([item.filename for item in plan.artifacts], ["作文.docx"])
        document = load_document(plan.artifacts[0].path)
        self.assertIn("我的作文", document.text)
        self.assertIn("这是作文正文。", document.text)
        self.assertIn("第一个要点", document.text)

    def test_word_request_coerces_untyped_markdown_block_to_docx(self):
        reply = "```markdown\n# 我的作文\n\n这是作文正文。\n```"
        plan = self.plan(reply, "请生成一个500字word作文")
        self.assertEqual([item.filename for item in plan.artifacts], ["回复.docx"])
        self.assertIn("我的作文", load_document(plan.artifacts[0].path).text)

    def test_word_request_without_code_block_still_creates_docx(self):
        plan = self.plan(
            "第一段正文。\n\n第二段正文。",
            "请生成一个500字word作文",
        )
        self.assertEqual([item.filename for item in plan.artifacts], ["回复.docx"])
        self.assertIn("第二段正文。", load_document(plan.artifacts[0].path).text)

    def test_legacy_doc_filename_is_coerced_to_docx(self):
        reply = self.code(2, language="text", filename="作文.doc")
        plan = self.plan(reply, "请生成word文档")
        self.assertEqual([item.filename for item in plan.artifacts], ["作文.docx"])
        self.assertIn("print(0)", load_document(plan.artifacts[0].path).text)

    def test_document_reading_request_does_not_create_word_file(self):
        plan = self.plan("文档摘要。", "请总结这个文档")
        self.assertEqual(plan.caption, "文档摘要。")
        self.assertEqual(plan.artifacts, ())
        self.assertFalse(self.root.exists())

    def test_word_refusal_is_not_packaged_as_document(self):
        reply = "我无法直接生成或发送 `.doc` Word 二进制文件。"
        plan = self.plan(reply, "请生成一个500字word作文")
        self.assertEqual(plan.caption, reply)
        self.assertEqual(plan.artifacts, ())
        self.assertFalse(self.root.exists())

    def test_docx_inside_zip_is_readable(self):
        reply = self.code(
            2, language="markdown", filename="docs/作文.docx",
        ) + "\n\n" + self.code(2, language="text", filename="说明.txt")
        plan = self.plan(reply, "请生成word文档和说明文件")
        self.assertEqual([item.filename for item in plan.artifacts], ["generated_files.zip"])
        with zipfile.ZipFile(plan.artifacts[0].path) as archive:
            extracted = self.root / "extracted.docx"
            extracted.write_bytes(archive.read("docs/作文.docx"))
        self.assertIn("print(0)", load_document(extracted).text)

    def test_docx_size_limit_checks_actual_package_size(self):
        config = replace(AppConfig(), file_max_bytes=64)
        reply = self.code(2, language="text", filename="作文.docx")
        with self.assertRaisesRegex(DeliveryError, "大小上限"):
            self.plan(reply, "请生成word文档", config)
        self.assertFalse((self.root / "request-1").exists())

    def test_code_file_request_with_clarification_stays_text(self):
        reply = "没问题，请告诉我你需要生成什么功能的 Python 文件。"
        plan = self.plan(reply, "帮我生成一个 Python 文件")
        self.assertEqual(plan.caption, reply)
        self.assertEqual(plan.artifacts, ())
        self.assertFalse(self.root.exists())

    def test_generic_file_request_with_clarification_stays_text(self):
        reply = "请问你希望附件包含哪些内容？"
        plan = self.plan(reply, "请生成附件")
        self.assertEqual(plan.caption, reply)
        self.assertEqual(plan.artifacts, ())
        self.assertFalse(self.root.exists())

    def test_file_headings_preserve_relative_paths_in_zip(self):
        reply = self.code(2, filename="src/app.py") + "\n\n" + self.code(
            2, filename="tests/test_app.py",
        )
        plan = self.plan(reply, "请生成完整代码文件")
        self.assertEqual([item.filename for item in plan.artifacts], ["generated_files.zip"])
        with zipfile.ZipFile(plan.artifacts[0].path) as archive:
            self.assertEqual(archive.namelist(), ["src/app.py", "tests/test_app.py"])
            self.assertIn("print(0)", archive.read("src/app.py").decode("utf-8"))
        self.assertNotIn("src/app.py", plan.caption)

    def test_file_count_limit_packs_zip(self):
        reply = "\n\n".join(
            self.code(2, filename=f"file_{index}.py") for index in range(4)
        )
        config = replace(AppConfig(), file_max_items=2)
        plan = self.plan(reply, "请生成代码文件", config)
        self.assertEqual([item.filename for item in plan.artifacts], ["generated_files.zip"])
        with zipfile.ZipFile(plan.artifacts[0].path) as archive:
            self.assertEqual(archive.namelist(), [
                "file_0.py", "file_1.py", "file_2.py", "file_3.py",
            ])

    def test_unsafe_names_and_executables_are_sanitized(self):
        reply = self.code(2, filename="../run.ps1")
        plan = self.plan(reply, "请生成代码文件", request_id="../../escape")
        artifact = plan.artifacts[0]
        self.assertEqual(artifact.filename, "run.py")
        self.assertNotIn(".ps1", artifact.path.name)
        self.assertTrue(artifact.path.resolve().is_relative_to(self.root.resolve()))
        self.assertEqual(len(list(self.root.iterdir())), 1)

    def test_duplicate_filenames_are_disambiguated(self):
        reply = self.code(2, filename="demo.py") + "\n\n" + self.code(3, filename="demo.py")
        plan = self.plan(reply, "请生成代码文件")
        self.assertEqual(
            [item.filename for item in plan.artifacts], ["demo.py", "demo_2.py"],
        )
        self.assertNotEqual(plan.artifacts[0].sha256, plan.artifacts[1].sha256)

    def test_oversized_attachment_is_rejected_and_cleaned(self):
        config = replace(AppConfig(), file_max_bytes=64 * 1024)
        reply = self.code(7000)
        with self.assertRaisesRegex(DeliveryError, "大小上限"):
            self.plan(reply, "请生成代码文件", config)
        self.assertFalse((self.root / "request-1").exists())

    def test_atomic_write_failure_cleans_request_directory(self):
        with patch("nuochat.delivery._write_text_atomic", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(DeliveryError, "附件生成失败"):
                self.plan(self.code(2), "请生成代码文件")
        self.assertFalse((self.root / "request-1").exists())

    def test_disabled_delivery_does_not_write(self):
        config = replace(AppConfig(), file_delivery_enabled=False)
        reply = self.code(20)
        plan = self.plan(reply, "请生成代码文件", config)
        self.assertEqual(plan.caption, reply)
        self.assertEqual(plan.artifacts, ())
        self.assertFalse(self.root.exists())

    def test_artifact_metadata_hash_matches_file(self):
        plan = self.plan(self.code(12), "请生成代码文件")
        artifact = plan.artifacts[0]
        self.assertEqual(artifact.size, artifact.path.stat().st_size)
        self.assertEqual(
            artifact.sha256, hashlib.sha256(artifact.path.read_bytes()).hexdigest(),
        )
        self.assertIn(artifact.filename, artifact.summary)

    def test_purge_expired_artifacts_protects_current_draft(self):
        now = datetime(2026, 11, 29, 12, tzinfo=timezone.utc)
        old = now - timedelta(hours=48)
        for name, modified in (("old", old), ("current", old), ("recent", now)):
            directory = self.root / name
            directory.mkdir(parents=True)
            (directory / "file.py").write_text("print(1)\n", encoding="utf-8")
            timestamp = modified.timestamp()
            os.utime(directory, (timestamp, timestamp))
        protected = self.root / "current" / "file.py"
        removed = purge_expired_artifacts(self.root, 24, [protected], now=now)
        self.assertEqual(removed, 1)
        self.assertFalse((self.root / "old").exists())
        self.assertTrue(protected.exists())
        self.assertTrue((self.root / "recent").is_dir())

    def test_dotfile_extension_is_preserved(self):
        plan = self.plan(self.code(2, language="text", filename=".gitignore"), "请生成代码文件")
        self.assertEqual([item.filename for item in plan.artifacts], [".gitignore"])

    def test_unclosed_fence_is_not_packaged_as_code_attachment(self):
        reply = "```python\nprint(1)\n"
        plan = self.plan(reply, "请生成代码文件")
        self.assertEqual(plan.caption, reply.rstrip())
        self.assertEqual(plan.artifacts, ())
        self.assertFalse(self.root.exists())

    def test_default_directory_follows_config_path(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"NUOCHAT_CONFIG": str(Path(directory) / "config.json")},
        ):
            self.assertEqual(default_generated_files_dir(), Path(directory) / "generated-files")


if __name__ == "__main__":
    unittest.main()
