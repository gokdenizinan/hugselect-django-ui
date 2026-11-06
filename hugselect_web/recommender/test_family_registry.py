import json
import os
from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse

from .services import (
    AVAILABILITY_CANDIDATE_LIMIT,
    GeminiQuotaExhaustedError,
    _base_model_family_filter,
    base_model_family_options,
)

ENV = "HUGSELECT_EXTRA_BASE_MODEL_FAMILIES"
WHISPER = json.dumps({"whisper": {"label": "Whisper", "pattern": "openai/whisper-*"}})
FAMILY_SEARCH = {
    "query": "Speech recognition models",
    "search_scope": "family",
    "base_model_family": " Whisper ",
}
SEARCH_ARGUMENTS = {
    "limit": AVAILABILITY_CANDIDATE_LIMIT,
    "base_model_family": "whisper",
}


class ConfiguredFamilySearchTests(TestCase):
    def test_configured_label_and_filter_share_registry(self):
        with patch.dict(os.environ, {ENV: ""}):
            self.assertEqual(
                base_model_family_options(),
                [("llama", "Llama"), ("mistral", "Mistral"), ("qwen", "Qwen"), ("gemma", "Gemma")],
            )
            self.assertNotContains(self.client.get(reverse("search")), 'value="whisper"')
        with patch.dict(os.environ, {ENV: WHISPER}):
            self.assertContains(self.client.get(reverse("search")), '<option value="whisper">Whisper</option>')
            self.assertEqual(
                _base_model_family_filter(" Whisper "),
                {"wildcard": {"Metadata.basemodels": {"value": "openai/whisper-*", "case_insensitive": True}}},
            )

    def test_invalid_operator_config_is_rejected(self):
        invalid_configs = (
            "broken",
            "[]",
            '{"whisper": {}, "whisper": {}}',
            json.dumps({"llama": {"label": "Override", "pattern": "example/model"}}),
            json.dumps({"whisper": {"label": "Whisper", "pattern": "*whisper*"}}),
            json.dumps({"whisper": {"label": "", "pattern": "openai/whisper-*"}}),
            json.dumps({"Whisper": {"label": "Whisper", "pattern": "openai/whisper-*"}}),
        )
        for config in invalid_configs:
            with self.subTest(config=config), patch.dict(os.environ, {ENV: config}):
                with self.assertRaisesRegex(ValueError, ENV):
                    base_model_family_options()

    @patch("recommender.views.search_models_feature_based", return_value=[])
    def test_configured_family_reaches_structured_search(self, structured):
        with patch.dict(os.environ, {ENV: WHISPER}):
            response = self.client.post(reverse("search"), FAMILY_SEARCH, follow=True)
        structured.assert_called_once_with(FAMILY_SEARCH["query"], **SEARCH_ARGUMENTS)
        self.assertContains(response, "Base-model family: Whisper")

    @patch("recommender.views.search_models_basic", return_value=[])
    @patch("recommender.views.search_models_feature_based", side_effect=RuntimeError("synthetic extraction failure"))
    def test_basic_fallback_keeps_configured_scope(self, structured, basic):
        with patch.dict(os.environ, {ENV: WHISPER}):
            self.client.post(reverse("search"), FAMILY_SEARCH)
        structured.assert_called_once_with(FAMILY_SEARCH["query"], **SEARCH_ARGUMENTS)
        basic.assert_called_once_with(FAMILY_SEARCH["query"], **SEARCH_ARGUMENTS)

    @patch("recommender.views.search_models_feature_based", return_value=[])
    def test_browser_cannot_submit_a_lineage_pattern(self, structured):
        with patch.dict(os.environ, {ENV: WHISPER}):
            response = self.client.post(
                reverse("search"),
                {**FAMILY_SEARCH, "base_model_family": "openai/whisper-*"},
                follow=True,
            )
        self.assertContains(response, "Please select a supported base-model family.")
        structured.assert_not_called()

    @patch("recommender.views.search_models_feature_based")
    def test_openai_continuation_keeps_configured_scope(self, structured):
        structured.side_effect = [GeminiQuotaExhaustedError("synthetic quota failure"), []]
        with patch.dict(os.environ, {ENV: WHISPER}):
            self.client.post(reverse("search"), FAMILY_SEARCH)
            response = self.client.post(
                reverse("continue_search_with_openai"),
                {"openai_api_key": "test-key"},
                follow=True,
            )
        self.assertContains(response, "Base-model family: Whisper")
        self.assertEqual(structured.call_count, 2)
        structured.assert_called_with(
            FAMILY_SEARCH["query"], **SEARCH_ARGUMENTS,
            llm_provider="openai", llm_api_key="test-key",
        )

    @patch("recommender.views.search_models_feature_based", side_effect=GeminiQuotaExhaustedError("synthetic quota failure"))
    def test_removed_scope_blocks_pending_continuation(self, structured):
        with patch.dict(os.environ, {ENV: WHISPER}):
            self.client.post(reverse("search"), FAMILY_SEARCH)
        with patch.dict(os.environ, {ENV: ""}):
            response = self.client.post(
                reverse("continue_search_with_openai"),
                {"openai_api_key": "test-key"},
                follow=True,
            )
        self.assertContains(response, "The selected family is no longer configured.")
        structured.assert_called_once()
