import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from nuochat.config import (
    DEFAULT_CHAT_PROMPT, MAX_MODEL_CONFIG_BYTES, MODEL_CONFIG_SUFFIX,
    PROMPT_TEMPLATE_SUFFIX, PROMPT_TEMPLATES, AppConfig, app_root,
    default_config_path, load_config, load_model_config, load_prompt_template,
    save_config, save_model_config, save_prompt_template,
)
from nuochat.secrets import SecretStore
from nuochat.stats import default_stats_path


class ConfigTests(unittest.TestCase):
    def test_storage_defaults_to_the_application_directory(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NUOCHAT_HOME", None)
            os.environ.pop("NUOCHAT_CONFIG", None)
            self.assertEqual(default_config_path(), app_root() / "config.json")
            self.assertEqual(default_stats_path(), app_root() / "stats.json")
            self.assertEqual(SecretStore().path, app_root() / "secret.bin")

    def test_assistant_name_persists_and_is_length_limited(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"NUOCHAT_HOME": directory, "NUOCHAT_CONFIG": ""}):
            save_config(replace(AppConfig(), assistant_name="  我的群昵称  "))
            self.assertEqual(load_config().assistant_name, "我的群昵称")
            config = AppConfig.from_dict({"assistant_name": "名" * 150})
            self.assertEqual(len(config.assistant_name), 100)

    def test_storage_home_can_be_overridden(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = Path(directory).resolve()
            with patch.dict(os.environ, {"NUOCHAT_HOME": directory, "NUOCHAT_CONFIG": ""}):
                self.assertEqual(app_root(), expected)
                self.assertEqual(default_config_path(), expected / "config.json")
                self.assertEqual(default_stats_path(), expected / "stats.json")
                self.assertEqual(SecretStore().path.parent, expected)

    def test_frozen_build_uses_stable_user_storage_and_migrates_legacy_files(self):
        for folder in ("dist", "dist-v0.4.20"):
            with self.subTest(folder=folder), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(os.environ, {}, clear=False):
                os.environ.pop("NUOCHAT_HOME", None)
                os.environ.pop("NUOCHAT_CONFIG", None)
                root = Path(directory)
                local = root / "LocalAppData"
                os.environ["LOCALAPPDATA"] = str(local)
                project = root / "project"
                output = project / folder / "NuoChat.exe"
                output.parent.mkdir(parents=True)
                (project / "config.json").write_text("legacy-config", encoding="utf-8")
                (project / "secret.bin").write_bytes(b"legacy-secret")
                (project / "stats.json").write_text("legacy-stats", encoding="utf-8")
                with patch.object(sys, "frozen", True, create=True), \
                        patch.object(sys, "executable", str(output)):
                    self.assertEqual(app_root(), (local / "NuoChat").resolve())
                    self.assertEqual(default_config_path().read_text(encoding="utf-8"), "legacy-config")
                    self.assertEqual(default_config_path().with_name("secret.bin").read_bytes(), b"legacy-secret")
                    self.assertEqual(default_stats_path().read_text(encoding="utf-8"), "legacy-stats")

    def test_frozen_build_migrates_from_sibling_version_directory(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NUOCHAT_HOME", None)
            os.environ.pop("NUOCHAT_CONFIG", None)
            root = Path(directory)
            local = root / "LocalAppData"
            os.environ["LOCALAPPDATA"] = str(local)
            project = root / "project"
            legacy = project / "dist-v0.4.19"
            output = project / "dist-v0.4.20" / "NuoChat.exe"
            legacy.mkdir(parents=True)
            output.parent.mkdir(parents=True)
            (legacy / "config.json").write_text("sibling-config", encoding="utf-8")
            (legacy / "secret.bin").write_bytes(b"sibling-secret")
            (legacy / "stats.json").write_text("sibling-stats", encoding="utf-8")
            with patch.object(sys, "frozen", True, create=True), \
                    patch.object(sys, "executable", str(output)):
                self.assertEqual(default_config_path().read_text(encoding="utf-8"), "sibling-config")
                self.assertEqual(default_config_path().with_name("secret.bin").read_bytes(), b"sibling-secret")
                self.assertEqual(default_stats_path().read_text(encoding="utf-8"), "sibling-stats")

    def test_frozen_build_does_not_overwrite_existing_user_storage(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NUOCHAT_HOME", None)
            os.environ.pop("NUOCHAT_CONFIG", None)
            root = Path(directory)
            local = root / "LocalAppData"
            os.environ["LOCALAPPDATA"] = str(local)
            stable = local / "NuoChat"
            stable.mkdir(parents=True)
            (stable / "config.json").write_text("current-config", encoding="utf-8")
            project = root / "project"
            output = project / "dist" / "NuoChat.exe"
            output.parent.mkdir(parents=True)
            (project / "config.json").write_text("legacy-config", encoding="utf-8")
            with patch.object(sys, "frozen", True, create=True), \
                    patch.object(sys, "executable", str(output)):
                self.assertEqual(default_config_path().read_text(encoding="utf-8"), "current-config")

    def test_frozen_builds_share_user_storage_across_versions(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NUOCHAT_HOME", None)
            os.environ.pop("NUOCHAT_CONFIG", None)
            root = Path(directory)
            os.environ["LOCALAPPDATA"] = str(root / "LocalAppData")
            project = root / "project"
            first = project / "dist-v0.4.19" / "NuoChat.exe"
            second = project / "dist-v0.4.20" / "NuoChat.exe"
            first.parent.mkdir(parents=True)
            second.parent.mkdir(parents=True)
            with patch.object(sys, "frozen", True, create=True), \
                    patch.object(sys, "executable", str(first)):
                save_config(replace(AppConfig(), model="shared-model"))
                secret_path = SecretStore().path
            with patch.object(sys, "frozen", True, create=True), \
                    patch.object(sys, "executable", str(second)):
                self.assertEqual(load_config().model, "shared-model")
                self.assertEqual(SecretStore().path, secret_path)

    def test_atomic_round_trip_and_no_secret_field(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "config.json"
            config = replace(
                AppConfig(), model="local-model", auto_send=False, understand_images=True,
                dark_mode=True, training_document_name="岗前培训.txt",
                training_document_text="收费必须核实。",
                keep_display_awake_when_monitoring=True, pause_when_locked=False,
                context_messages=24,
            )
            save_config(config, path)
            self.assertEqual(load_config(path), config)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("api_key", data)
            self.assertEqual(list(path.parent.glob("config.json.*")), [])

    def test_invalid_values(self):
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"base_url": "not-a-url"})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"use_proxy": True, "proxy_url": ""})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"auto_send": "false"})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"test_mode": "false"})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"random_reply_delay": "false"})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"random_delay_min": 20, "random_delay_max": 10})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"keep_awake_when_monitoring": "false"})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"keep_display_awake_when_monitoring": "false"})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"pause_when_locked": "false"})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"understand_images": "false"})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"dark_mode": "false"})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"training_document_text": 123})
        self.assertEqual(AppConfig.from_dict({"hourly_limit": -5}).hourly_limit, 1)

    def test_context_message_count_defaults_and_clamps(self):
        self.assertEqual(AppConfig().context_messages, 16)
        self.assertEqual(AppConfig.from_dict({"context_messages": 0}).context_messages, 1)
        self.assertEqual(AppConfig.from_dict({"context_messages": 500}).context_messages, 100)
        self.assertEqual(AppConfig.from_dict({"context_messages": 32}).context_messages, 32)

    def test_file_delivery_defaults_round_trip_and_clamps(self):
        defaults = AppConfig()
        self.assertTrue(defaults.file_delivery_enabled)
        self.assertFalse(defaults.auto_send_files)
        self.assertFalse(defaults.file_allow_foreground)
        self.assertEqual(defaults.file_code_lines, 80)
        self.assertEqual(defaults.file_reply_chars, 3000)
        self.assertEqual(defaults.file_max_bytes, 1024 * 1024)
        self.assertEqual(defaults.file_max_items, 3)
        self.assertEqual(defaults.file_retention_hours, 24)

        lower = AppConfig.from_dict({
            "file_code_lines": 1, "file_reply_chars": 1,
            "file_max_bytes": 1, "file_max_items": 0,
            "file_retention_hours": 0,
        })
        self.assertEqual(lower.file_code_lines, 10)
        self.assertEqual(lower.file_reply_chars, 500)
        self.assertEqual(lower.file_max_bytes, 64 * 1024)
        self.assertEqual(lower.file_max_items, 1)
        self.assertEqual(lower.file_retention_hours, 1)
        upper = AppConfig.from_dict({
            "file_code_lines": 999, "file_reply_chars": 99999,
            "file_max_bytes": 999 * 1024 * 1024, "file_max_items": 99,
            "file_retention_hours": 9999,
        })
        self.assertEqual(upper.file_code_lines, 500)
        self.assertEqual(upper.file_reply_chars, 20_000)
        self.assertEqual(upper.file_max_bytes, 10 * 1024 * 1024)
        self.assertEqual(upper.file_max_items, 5)
        self.assertEqual(upper.file_retention_hours, 720)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = replace(
                defaults, file_delivery_enabled=False, auto_send_files=True,
                file_allow_foreground=True, file_code_lines=120,
                file_reply_chars=4500, file_max_bytes=2 * 1024 * 1024,
                file_max_items=4, file_retention_hours=48,
            )
            save_config(config, path)
            self.assertEqual(load_config(path), config)

    def test_file_delivery_rejects_non_boolean_strings(self):
        for name in ("file_delivery_enabled", "auto_send_files", "file_allow_foreground"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                AppConfig.from_dict({name: "false"})

    def test_content_understanding_defaults_and_round_trip(self):
        defaults = AppConfig()
        self.assertFalse(defaults.understand_content)
        self.assertTrue(defaults.fetch_links)
        self.assertTrue(defaults.understand_articles)
        self.assertTrue(defaults.understand_files)
        self.assertFalse(defaults.auto_download_files)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = replace(
                defaults, understand_content=True, fetch_links=False,
                understand_articles=False, understand_files=True,
                auto_download_files=True, received_files_dir="D:/received files",
                content_timeout=22.5, content_max_bytes=8 * 1024 * 1024,
                content_max_chars=12_000, content_max_items=4,
                content_cache_minutes=60, article_max_pages=6,
                file_download_wait=18.5,
            )
            save_config(config, path)
            self.assertEqual(load_config(path), config)

    def test_content_understanding_values_are_clamped(self):
        config = AppConfig.from_dict({
            "content_timeout": 1, "content_max_bytes": 1,
            "content_max_chars": 1, "content_max_items": 0,
            "content_cache_minutes": -1, "article_max_pages": 99,
            "file_download_wait": -5,
        })
        self.assertEqual(config.content_timeout, 5.0)
        self.assertEqual(config.content_max_bytes, 256 * 1024)
        self.assertEqual(config.content_max_chars, 2000)
        self.assertEqual(config.content_max_items, 1)
        self.assertEqual(config.content_cache_minutes, 0)
        self.assertEqual(config.article_max_pages, 8)
        self.assertEqual(config.file_download_wait, 0.0)
        upper = AppConfig.from_dict({
            "content_timeout": 100, "content_max_bytes": 100 * 1024 * 1024,
            "content_max_chars": 100_000, "content_max_items": 99,
            "content_cache_minutes": 100_000, "article_max_pages": 99,
            "file_download_wait": 100,
        })
        self.assertEqual(upper.content_timeout, 60.0)
        self.assertEqual(upper.content_max_bytes, 20 * 1024 * 1024)
        self.assertEqual(upper.content_max_chars, 50_000)
        self.assertEqual(upper.content_max_items, 5)
        self.assertEqual(upper.content_cache_minutes, 1440)
        self.assertEqual(upper.article_max_pages, 8)
        self.assertEqual(upper.file_download_wait, 60.0)

    def test_content_understanding_rejects_non_boolean_strings(self):
        for name in (
            "understand_content", "fetch_links", "understand_articles",
            "understand_files", "auto_download_files",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                AppConfig.from_dict({name: "false"})
        with self.assertRaises(ValueError):
            AppConfig.from_dict({"received_files_dir": 123})
        self.assertEqual(
            AppConfig.from_dict({"received_files_dir": "  D:/received  "}).received_files_dir,
            "D:/received",
        )

    def test_default_chat_prompt_is_simple_and_natural(self):
        self.assertEqual(AppConfig().system_prompt, DEFAULT_CHAT_PROMPT)
        self.assertIn("小柚", DEFAULT_CHAT_PROMPT)
        self.assertNotIn("客服", DEFAULT_CHAT_PROMPT)
        self.assertLessEqual(len(DEFAULT_CHAT_PROMPT), 500)

    def test_builtin_template_is_generic(self):
        prompt = PROMPT_TEMPLATES["简洁回复"]
        self.assertIn("简洁", prompt)
        self.assertIn("不要编造信息", prompt)

    def test_builtin_templates(self):
        self.assertEqual(set(PROMPT_TEMPLATES), {"简洁回复"})

    def test_prompt_template_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "业务模板"
            target = save_prompt_template(path, "示例客服", "先确认需求，再推进下一步。")
            self.assertTrue(target.name.endswith(PROMPT_TEMPLATE_SUFFIX))
            template = load_prompt_template(target)
            self.assertEqual(template.name, "示例客服")
            self.assertEqual(template.prompt, "先确认需求，再推进下一步。")
            data = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(set(data), {"type", "version", "name", "prompt"})
            self.assertNotIn("api_key", data)

    def test_prompt_template_rejects_invalid_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"invalid{PROMPT_TEMPLATE_SUFFIX}"
            path.write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_prompt_template(path)
            path.write_text(json.dumps({"type": "other", "version": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_prompt_template(path)
            with self.assertRaises(ValueError):
                save_prompt_template(path, "空模板", "")

    def test_model_config_round_trip_and_no_secret_field(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "模型通道"
            config = replace(
                AppConfig(),
                base_url="https://primary.example/v1",
                model="primary-model",
                backup_base_url="https://backup.example/v1",
                backup_model="backup-model",
                fallback_base_url="https://fallback.example/v1",
                fallback_model="fallback-model",
            )
            target = save_model_config(path, config, "我的模型通道")
            self.assertTrue(target.name.endswith(MODEL_CONFIG_SUFFIX))
            loaded = load_model_config(target)
            self.assertEqual(loaded.name, "我的模型通道")
            applied = loaded.apply_to(replace(
                AppConfig(), system_prompt="保留提示词", auto_send=True,
            ))
            self.assertEqual(applied.base_url, config.base_url)
            self.assertEqual(applied.model, config.model)
            self.assertEqual(applied.backup_base_url, config.backup_base_url)
            self.assertEqual(applied.backup_model, config.backup_model)
            self.assertEqual(applied.fallback_base_url, config.fallback_base_url)
            self.assertEqual(applied.fallback_model, config.fallback_model)
            self.assertEqual(applied.system_prompt, "保留提示词")
            self.assertTrue(applied.auto_send)
            data = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(set(data), {
                "type", "version", "name", "base_url", "model",
                "backup_base_url", "backup_model", "fallback_base_url", "fallback_model",
            })
            self.assertNotIn("api_key", data)

    def test_model_config_rejects_invalid_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"invalid{MODEL_CONFIG_SUFFIX}"
            path.write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model_config(path)
            invalid_payloads = [
                {"type": "other", "version": 1},
                {
                    "type": "nuochat-model-config", "version": 1,
                    "base_url": "https://api.example/v1", "model": "",
                },
                {
                    "type": "nuochat-model-config", "version": 1,
                    "base_url": "not-a-url", "model": "model",
                },
                {
                    "type": "nuochat-model-config", "version": 1,
                    "base_url": "https://api.example/v1", "model": "model",
                    "backup_base_url": "https://backup.example/v1",
                },
                {
                    "type": "nuochat-model-config", "version": 1,
                    "base_url": "https://api.example/v1", "model": "model",
                    "api_key": "do-not-import",
                },
                {
                    "type": "nuochat-model-config", "version": 1,
                    "base_url": "https://user:password@api.example/v1", "model": "model",
                },
                {
                    "type": "nuochat-model-config", "version": 1,
                    "base_url": "https://api.example/v1?api_key=do-not-export", "model": "model",
                },
            ]
            for payload in invalid_payloads:
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_model_config(path)
            path.write_bytes(b"x" * (MAX_MODEL_CONFIG_BYTES + 1))
            with self.assertRaises(ValueError):
                load_model_config(path)

    def test_training_document_is_added_to_model_prompt(self):
        config = replace(
            AppConfig(), system_prompt="基础客服规则",
            training_document_name="培训.txt", training_document_text="课程收费以运营方报价为准。",
        )
        self.assertIn("基础客服规则", config.model_system_prompt)
        self.assertIn("岗前培训资料", config.model_system_prompt)
        self.assertIn("课程收费以运营方报价为准", config.model_system_prompt)

    def test_dpapi_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "secret.bin"
            store = SecretStore(path)
            store.save("test-secret-value")
            self.assertNotIn(b"test-secret-value", path.read_bytes())
            self.assertEqual(store.load(), "test-secret-value")
            store.clear()
            self.assertEqual(store.load(), "")


if __name__ == "__main__":
    unittest.main()
