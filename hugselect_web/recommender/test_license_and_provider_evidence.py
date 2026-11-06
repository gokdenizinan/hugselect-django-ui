from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from .services import (
    GeminiQuotaExhaustedError, _extract_feature_bundle, _make_feature_search_builder,
)
from EE_Query_Builder_Clean_modified_v3_dedupfix import FeatureGroup


class HardLicenseEvidenceTests(SimpleTestCase):
    def setUp(self):
        self.builder = _make_feature_search_builder(limit=30)

    def check(self, priority, metadata):
        group = FeatureGroup(
            feature_key="license_name", priority=priority, include=["apache-2.0"],
            fields=["Metadata.license", "Metadata.tags"],
            syn_by_value={"apache-2.0": [("mit", 0.90)]},
        )
        result = self.builder.compare_bundle_to_sample(
            None, {"Metadata": metadata}, prebuilt_groups=[group],
        )
        return result["hard_filters"][0]["constraint_status"], result["hard_filters_passed"]

    def test_only_exact_licence_or_prefixed_fallback_matches_inclusion(self):
        self.assertEqual(self.check("must", {"license": "APACHE-2.0"}), ("supported", True))
        self.assertEqual(self.check("must", {"tags": ["license:apache-2.0"]}), ("supported", True))
        self.assertEqual(self.check("must", {"tags": ["apache-2.0"]}), ("unknown", False))
        self.assertEqual(self.check("must", {
            "license": "mit", "tags": ["license:apache-2.0"],
        }), ("contradicted", False))

    def test_unclassified_licence_fields_and_tags_are_unknown(self):
        for value in ("other", " Other ", "no-info", "not-specified", "  "):
            for metadata in ({"license": value}, {"tags": [f"license:{value}"]}):
                with self.subTest(metadata=metadata):
                    self.assertEqual(self.check("must", metadata), ("unknown", False))
                    self.assertEqual(self.check("avoid", metadata), ("unknown", True))

    def test_unclassified_dedicated_field_preserves_exact_tag_prohibition(self):
        metadata = {"license": "other", "tags": ["license:apache-2.0"]}
        self.assertEqual(self.check("avoid", metadata), ("contradicted", False))
        self.assertEqual(self.check("must", metadata), ("unknown", False))

    def test_prohibition_rejects_recorded_forbidden_tag_and_discloses_unknown(self):
        self.assertEqual(self.check("avoid", {"license": "mit"}), ("supported", True))
        self.assertEqual(self.check("avoid", {"license": "unknown", "tags": ["gguf"]}), ("unknown", True))
        self.assertEqual(self.check("avoid", {
            "license": "mit", "tags": ["license:apache-2.0"],
        }), ("contradicted", False))


@patch.dict("os.environ", {"GEMINI_API_KEY": "test-only", "HUGSELECT_LOG_PROVIDER_TEXT": "0"})
class ProviderFailureTests(SimpleTestCase):
    @patch("EB_LLM_Client.LoggingLLMClient")
    @patch("EB_LLM_Client.time.sleep")
    @patch("EB_LLM_Client.genai.Client")
    def test_two_timeouts_propagate_without_diagnostic_logging(self, sdk, sleep, diagnostic):
        call = sdk.return_value.models.generate_content
        call.side_effect = TimeoutError("test timeout")
        with self.assertRaises(TimeoutError):
            _extract_feature_bundle("An example search")
        self.assertEqual(call.call_count, 2)
        sleep.assert_called_once_with(3.0)
        diagnostic.assert_not_called()

    @patch("EB_LLM_Client.time.sleep")
    @patch("EB_LLM_Client.genai.Client")
    def test_exhausted_quota_is_distinct_from_other_provider_failures(self, sdk, sleep):
        class QuotaError(Exception):
            code = 429

        call = sdk.return_value.models.generate_content
        call.side_effect = QuotaError()
        with self.assertRaises(GeminiQuotaExhaustedError):
            _extract_feature_bundle("An example search")
        self.assertEqual(call.call_count, 2)
        sleep.assert_called_once()

    @patch("EB_LLM_Client.LoggingLLMClient")
    @patch("EB_LLM_Client.genai.Client")
    def test_malformed_output_raises_a_sanitized_error(self, sdk, diagnostic):
        sdk.return_value.models.generate_content.return_value = SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason="STOP")], text="test private payload",
        )
        with self.assertRaises(ValueError) as error:
            _extract_feature_bundle("An example search")
        self.assertNotIn("test private payload", str(error.exception))
        diagnostic.assert_not_called()


class ProviderAndEvidenceViewTests(TestCase):
    def test_timeout_does_not_discard_a_user_supplied_hard_criterion(self):
        with patch("recommender.views.search_models_feature_based", side_effect=TimeoutError), \
             patch("recommender.views.search_models_basic") as basic:
            response = self.client.post(reverse("search"), {
                "query": "text generation",
                "requirement_feature": ["license_name"],
                "requirement_value": ["apache-2.0"],
                "requirement_priority": ["must"],
            }, follow=True)
        self.assertContains(response, "Try again to apply your required or excluded criteria.")
        basic.assert_not_called()

    @patch.dict("os.environ", {"HUGSELECT_LOG_PROVIDER_TEXT": "0"})
    def test_search_discloses_gemini_before_submission(self):
        response = self.client.get(reverse("search"))
        self.assertContains(response, "sends your request text to Google Gemini")
        self.assertNotContains(response, "also logs provider prompts")

    @patch.dict("os.environ", {"HUGSELECT_LOG_PROVIDER_TEXT": "1"})
    def test_search_discloses_diagnostic_logging_when_enabled(self):
        self.assertContains(self.client.get(reverse("search")), "logs provider prompts and responses locally")

    def test_detail_labels_hard_statuses_from_existing_session_evidence(self):
        items = [{
            "feature_key": "license_name", "user_value": value,
            "constraint_kind": "hard_negative", "moscow_priority": "Won't Have",
            "evidence_status": evidence, "passed": passed,
        } for value, evidence, passed in (
            ("mit", "non_match", True),
            ("apache-2.0", "matched", False),
            ("cc-by-nc-4.0", "missing_evidence", True),
        )]
        session = self.client.session
        session["hugselect_last_search"] = {
            "query": "example",
            "search_mode": "feature-based",
            "explanations": {"test/model": {"per_feature": [{"matches": items}]}},
        }
        session.save()
        with patch("recommender.views.get_model_by_id", return_value={"model_id": "test/model"}):
            response = self.client.get(reverse("model_detail", args=["test/model"]))
        for label in ("Supported", "Contradicted", "Unknown evidence"):
            self.assertContains(response, label)
