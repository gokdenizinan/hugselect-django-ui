import json
from types import SimpleNamespace
from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse
from google.genai.errors import ClientError

from .services import _extract_feature_bundle
from EA_Features import QualityFeatures
from EE_Query_Builder_Clean_modified_v3_dedupfix import ESQueryBuilderAdaptive


def gemini_output(text):
    return SimpleNamespace(candidates=[SimpleNamespace(finish_reason="STOP")], text=text)


@patch.dict("os.environ", {"GEMINI_API_KEY": "gemini-test-key", "HUGSELECT_LOG_PROVIDER_TEXT": "0"})
class ProviderRouteTests(TestCase):
    def setUp(self):
        self.gemini = self.enterContext(patch("EB_LLM_Client.genai.Client"))
        self.openai = self.enterContext(patch("EB_LLM_Client.OpenAI"))
        self.sleep = self.enterContext(patch("EB_LLM_Client.time.sleep"))
        self.es = self.enterContext(patch("recommender.services.Elasticsearch")).return_value
        self.es.indices.exists.return_value = True
        self.es.search.return_value = {"hits": {"hits": []}}
        # Exercise the real provider adapters and compiler without loading NLP weights.
        noun_phrases = self.enterContext(patch("EC_FunctionalFeatureExtractor.NounPhraseExtractor"))
        noun_phrases.return_value.extract.return_value = []
        self.enterContext(patch.object(ESQueryBuilderAdaptive, "_prepare_group_expansions", return_value=({}, {})))
        self.gemini_call = self.gemini.return_value.models.generate_content

    def test_sdk_quota_waits_for_user_then_continues_the_same_search(self):
        self.gemini_call.side_effect = ClientError(429, {
            "error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "fixture quota"},
        })
        query = "Find a text-generation model with Apache-2.0."
        first = self.client.post(reverse("search"), {
            "query": query,
            "search_scope": "family",
            "base_model_family": "qwen",
            "requirement_feature": "license_name",
            "requirement_value": "apache-2.0",
            "requirement_priority": "must",
        }, follow=True)
        self.assertContains(first, "Continue with your OpenAI API key")
        self.assertEqual(self.gemini_call.call_count, 2)
        self.openai.assert_not_called()
        self.es.search.assert_not_called()

        self.openai.return_value.responses.create.side_effect = [
            SimpleNamespace(output_text='{"task":{"include":["text-generation"],"priority":"must"}}',
                            status="completed"),
            SimpleNamespace(output_text="{}", status="completed"),
            SimpleNamespace(output_text="{}", status="completed"),
        ]
        key = "sk-fixture-only"
        continued = self.client.post(
            reverse("continue_search_with_openai"), {"openai_api_key": key}, follow=True,
        )
        self.assertContains(continued, "OpenAI fallback")
        state = self.client.session["hugselect_search_results"]
        self.assertEqual(state["query"], query)
        self.assertEqual(state["base_model_family"], "qwen")
        self.assertNotContains(continued, key)
        self.assertNotIn(key, repr(dict(self.client.session)))
        calls = self.openai.return_value.responses.create.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(call.kwargs["store"] is False and query in call.kwargs["input"] for call in calls))
        self.es.search.assert_called_once()
        compiled = json.dumps(self.es.search.call_args.kwargs["body"]["query"])
        for predicate in ("Metadata.pipeline_tag", "text-generation", "Metadata.license", "apache-2.0",
                          "Metadata.basemodels", "*qwen*"):
            self.assertIn(predicate, compiled)

    def test_sdk_timeout_without_explicit_constraints_uses_labelled_basic_retrieval(self):
        self.gemini_call.side_effect = TimeoutError("fixture timeout")
        response = self.client.post(reverse("search"), {"query": "text generation"}, follow=True)
        self.assertContains(response, "Basic fallback search")
        self.assertEqual(self.gemini_call.call_count, 2)
        self.es.search.assert_called_once()
        self.openai.assert_not_called()

    def test_malformed_extraction_does_not_drop_an_explicit_constraint(self):
        self.gemini_call.return_value = gemini_output('["private-response-sentinel"]')
        response = self.client.post(reverse("search"), {
            "query": "text generation",
            "requirement_feature": "license_name",
            "requirement_value": "apache-2.0",
            "requirement_priority": "must",
        }, follow=True)
        self.assertContains(response, "Try again to apply your required or excluded criteria.")
        self.assertNotContains(response, "private-response-sentinel")
        self.es.search.assert_not_called()
        self.openai.assert_not_called()

    def test_only_quality_failure_preserves_the_successful_extraction(self):
        for failed_quality in (
            [gemini_output('["private-response-sentinel"]')],
            [TimeoutError("quality timeout"), TimeoutError("quality timeout")],
        ):
            with self.subTest(failed_quality=type(failed_quality[0]).__name__):
                self.gemini_call.side_effect = [
                    gemini_output('{"task":{"include":["text-generation"],"priority":"must"}}'),
                    gemini_output('{"license_name":{"include":["apache-2.0"],"priority":"must"}}'),
                    *failed_quality,
                ]
                bundle = _extract_feature_bundle("A text-generation model with Apache-2.0.")
                self.assertEqual(bundle.essential.task.include, ["text-generation"])
                self.assertEqual(bundle.preferences.license_name.include, ["apache-2.0"])
                self.assertEqual(bundle.quality, QualityFeatures())
