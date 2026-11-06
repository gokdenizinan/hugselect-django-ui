from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from EC_EssentialFeatureExtractor import EssentialFeaturesExtractor
from EC_PreferenceFeatureExtractor import PreferenceFeaturesExtractor
from EC_QualityFeatureExtractor import QualityFeaturesExtractor
from EE_Query_Builder_Clean_modified_v3_dedupfix import (
    ESQueryBuilderAdaptive,
    FeatureGroup,
    RequirementClarification,
    query_mapping,
)


class IntentReviewTests(TestCase):
    def setUp(self):
        self.builder = ESQueryBuilderAdaptive(mapping=query_mapping, use_synonym_cache=False)

    def test_soft_clause_and_inferred_context_do_not_become_filters(self):
        groups = [
            FeatureGroup("task", "must", include=["text-generation"]),
            FeatureGroup("license_name", "must", include=["apache-2.0"]),
            FeatureGroup("language", "must", include=["en"]),
            FeatureGroup("objective", "must", include=["apache-2.0-license", "instruction tuned"]),
            FeatureGroup("domain", "must", include=["research notes"]),
        ]
        reviewed = self.builder.review_extracted_requirements(
            groups,
            "Find models for research notes. They must support text generation and use Apache-2.0. "
            "English is preferred. They could be instruction tuned.",
        )
        priorities = {group.feature_key: group.priority for group in reviewed}
        self.assertEqual(priorities, {
            "task": "must", "license_name": "must", "language": "strong_prefer",
            "objective": "prefer", "domain": "prefer",
        })

    def test_ambiguous_use_case_asks_for_task_confirmation(self):
        groups = [
            FeatureGroup("task", "prefer", include=["text-classification"]),
            FeatureGroup("domain", "must", include=["support tickets"]),
            FeatureGroup("objective", "must", include=["lightweight", "fast", "safe"]),
        ]
        with self.assertRaisesRegex(RequirementClarification, "Choose a Task"):
            self.builder.review_extracted_requirements(
                groups, "Find a lightweight model for support tickets. It should be fast and safe.",
            )

    def test_ambiguous_task_requires_confirmation_even_when_all_proposals_are_soft(self):
        for groups in (
            [FeatureGroup("task", "prefer", include=["text-classification"]),
             FeatureGroup("domain", "prefer", include=["customer-support"])],
            [FeatureGroup("domain", "prefer", include=["customer-support"])],
        ):
            with self.subTest(groups=groups), self.assertRaisesRegex(RequirementClarification, "Choose a Task"):
                self.builder.review_extracted_requirements(
                    groups, "Find a lightweight model for support tickets. It should be fast and safe.",
                )

    def test_confirmed_task_replaces_unstated_task_and_its_alias(self):
        explicit = FeatureGroup("task", "must", include=["text-generation"], explicit_priority="must")
        groups = [
            FeatureGroup("task", "must", include=["text-classification"]),
            FeatureGroup("task_alias", "prefer", include=["classifying tickets"]),
            explicit,
        ]
        reviewed = self.builder.review_extracted_requirements(groups, "Find a model for support tickets.")
        self.assertEqual(reviewed, [explicit])

    def test_confirmed_mandatory_capability_is_not_silently_weakened(self):
        groups = [
            FeatureGroup("task", "must", include=["text-generation"]),
            FeatureGroup("objective", "must", include=["streaming output"]),
        ]
        with self.assertRaisesRegex(RequirementClarification, "mandatory capability"):
            self.builder.review_extracted_requirements(
                groups, "I need text generation. It must support streaming output.",
            )
        explicit = FeatureGroup("objective", "must", include=["streaming output"], explicit_priority="must")
        self.assertEqual(self.builder.review_extracted_requirements(
            [groups[0], explicit], "I need text generation. It must support streaming output.",
        ), [groups[0], explicit])

    def test_translation_direction_cannot_be_inferred_from_languages_alone(self):
        groups = [FeatureGroup("task", "must", include=["translation"])]
        with self.assertRaisesRegex(RequirementClarification, "translation direction"):
            self.builder.review_extracted_requirements(
                groups, "It must support machine translation from English to German.",
            )
        for query in ("It must translate English to German.", "English-to-German translation is mandatory."):
            with self.subTest(query=query), self.assertRaisesRegex(RequirementClarification, "translation direction"):
                self.builder.review_extracted_requirements(groups, query)
        self.assertEqual(self.builder.review_extracted_requirements(
            groups, "Translation is mandatory. It should be easy to use.",
        ), groups)

    def test_iso_language_code_takes_precedence_over_a_colliding_name(self):
        groups = [
            FeatureGroup("task", "must", include=["text-generation"]),
            FeatureGroup("language", "must", include=["hu"]),
        ]
        reviewed = self.builder.review_extracted_requirements(
            groups, "Find a text-generation model. Hungarian is preferred.",
        )
        self.assertEqual(reviewed[-1].priority, "strong_prefer")

    def test_unselected_licence_cannot_enter_as_functional_synonym(self):
        task = FeatureGroup("task", "must", include=["text-to-speech"])
        groups = [
            task,
            FeatureGroup("functional", "prefer", include=["licence", "speech"],
                         syn_by_value={"speech": [("license:mit", 0.6), ("utterance", 0.9)]}),
        ]
        reviewed = self.builder.review_extracted_requirements(
            groups, "Text-to-speech is required. I have not chosen a licence.",
        )
        self.assertEqual(reviewed[1].include, ["speech"])
        self.assertEqual(reviewed[1].syn_by_value, {"speech": [("utterance", 0.9)]})

    def test_missing_hard_license_requests_confirmation_before_retrieval(self):
        task = FeatureGroup("task", "must", include=["text-generation"])
        request = "It must perform text generation and have an Apache-2.0 licence."
        with self.assertRaisesRegex(RequirementClarification, "confirm the required or excluded license"):
            self.builder.review_extracted_requirements([task], request)
        explicit = FeatureGroup("license_name", "must", include=["apache-2.0"], explicit_priority="must")
        self.assertEqual(self.builder.review_extracted_requirements([task, explicit], request), [task, explicit])
        self.assertEqual(self.builder.review_extracted_requirements(
            [task], "It must perform text generation. Apache-2.0 would be a bonus.",
        ), [task])


class ProviderObjectTests(TestCase):
    def test_malformed_or_non_object_output_fails_without_echoing_it(self):
        for extractor in (EssentialFeaturesExtractor, PreferenceFeaturesExtractor, QualityFeaturesExtractor):
            for output in ("private-response-sentinel", '["private-response-sentinel"]'):
                with self.subTest(extractor=extractor.__name__, output=output):
                    llm = Mock()
                    llm.generate.return_value = SimpleNamespace(text=output)
                    stdout = StringIO()
                    with redirect_stdout(stdout), self.assertRaisesRegex(ValueError, "valid JSON object") as error:
                        extractor(llm).extract("private-request-sentinel")
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertNotIn("sentinel", str(error.exception))
