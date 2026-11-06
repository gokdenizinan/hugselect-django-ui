from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from .services import _make_feature_search_builder, parse_explicit_requirements
from EA_Features import BoolFeature, CategoricalFeature
from EE_Query_Builder_Clean_modified_v3_dedupfix import FeatureGroup, HardRequirementConflict


class HardTaskAndGateTests(SimpleTestCase):
    def setUp(self):
        self.builder = _make_feature_search_builder(limit=30)

    def explain(self, group, metadata):
        explanation = self.builder.compare_bundle_to_sample(
            None, {"Metadata": metadata}, prebuilt_groups=[group]
        )
        return explanation["hard_filters"][0]

    def test_text_generation_does_not_accept_image_generation_synonym(self):
        task = FeatureGroup(
            feature_key="task", priority="must", include=["text generation"],
            fields=["Metadata.pipeline_tag", "Metadata.tags"],
            syn_by_value={"text generation": [("image-generation", 0.61)]},
        )
        query, _ = self.builder._hard_constraint_query_clauses([task])
        self.assertEqual(query[0]["bool"]["should"], [
            {"term": {"Metadata.pipeline_tag": {
                "value": "text-generation", "case_insensitive": True,
            }}},
        ])
        self.assertTrue(self.explain(task, {"pipeline_tag": "text-generation"})["passed"])
        self.assertEqual(self.explain(task, {
            "pipeline_tag": "text-to-image",
            "tags": ["image-generation", "text-generation"],
        })["evidence_status"], "non_match")
        self.assertEqual(self.explain(task, {"tags": ["text-generation"]})["evidence_status"],
                         "missing_evidence")

    def test_asr_abbreviation_matches_canonical_primary_task(self):
        task = FeatureGroup(
            feature_key="task", priority="must", include=["ASR"],
            fields=["Metadata.pipeline_tag"],
        )
        self.assertTrue(self.explain(task, {
            "pipeline_tag": "automatic-speech-recognition",
        })["passed"])

    def test_extracted_ungated_condition_filters_unknown_and_gated_records(self):
        bundle = SimpleNamespace(preferences=SimpleNamespace(
            gated=BoolFeature(value=False, priority="must"),
        ))
        gate, = self.builder.build_feature_groups(bundle)
        query, _ = self.builder._hard_constraint_query_clauses([gate])
        self.assertEqual(query[0]["bool"]["should"], [
            {"term": {"Metadata.gated": {"value": "false", "case_insensitive": True}}},
        ])
        for value, status in [
            (False, "matched"), ("False", "matched"), ("manual", "non_match"),
            ("auto", "non_match"), ("None", "missing_evidence"), (None, "missing_evidence"),
        ]:
            with self.subTest(value=value):
                check = self.explain(gate, {"gated": value})
                self.assertEqual(check["evidence_status"], status)
                self.assertEqual(check["passed"], status == "matched")

    def test_extracted_avoid_gated_uses_the_desired_state(self):
        bundle = SimpleNamespace(preferences=SimpleNamespace(
            gated=BoolFeature(value=False, priority="avoid"),
        ))
        gate, = self.builder.build_feature_groups(bundle)
        self.assertEqual(gate.priority, "must")
        self.assertTrue(self.explain(gate, {"gated": "False"})["passed"])
        self.assertFalse(self.explain(gate, {"gated": "auto"})["passed"])

    def test_invalid_explicit_hard_value_cannot_become_a_no_op_exclusion(self):
        for field, value in (("gated", "maybe"), ("last_modified_year", "recent")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                parse_explicit_requirements([field], [value], ["wont"])
        requirements = parse_explicit_requirements(
            ["gated", "last_modified_year"], ["manual", "2025"], ["wont", "must"],
        )
        self.assertEqual([requirement["value"] for requirement in requirements], ["manual", "2025"])

    def test_extracted_hard_license_exclusion_compiles_to_must_not(self):
        bundle = SimpleNamespace(preferences=SimpleNamespace(
            license_name=CategoricalFeature(
                include=[], exclude=["cc-by-nc-4.0"], priority="must",
            ),
        ))
        exclusion, = self.builder.build_feature_groups(bundle)
        filters, prohibitions = self.builder._hard_constraint_query_clauses([exclusion])
        self.assertEqual(filters, [])
        self.assertEqual(len(prohibitions), 1)
        self.assertFalse(self.explain(exclusion, {"license": "cc-by-nc-4.0"})["passed"])

    def test_conflicting_licenses_request_clarification(self):
        groups = [
            FeatureGroup(feature_key="license_name", priority=priority,
                         include=["apache-2.0"], fields=["Metadata.license"])
            for priority in ("must", "avoid")
        ]
        with self.assertRaisesRegex(HardRequirementConflict, "both required and excluded"):
            self.builder.build_query(groups)


class LicenseConflictViewTests(TestCase):
    def test_conflict_does_not_fall_back_to_basic_search(self):
        with patch("recommender.views.search_models_feature_based",
                   side_effect=HardRequirementConflict("Please clarify the license.")), \
             patch("recommender.views.search_models_basic") as basic:
            response = self.client.post(reverse("search"), {"query": "text generation"}, follow=True)
        self.assertContains(response, "Please clarify the license.")
        basic.assert_not_called()

    def test_continuation_conflict_asks_for_clarification(self):
        session = self.client.session
        session["hugselect_search_results"] = {
            "query": "text generation", "openai_fallback_required": True,
        }
        session.save()
        with patch("recommender.views.search_models_feature_based",
                   side_effect=HardRequirementConflict("Please clarify the license.")):
            response = self.client.post(
                reverse("continue_search_with_openai"), {"openai_api_key": "test-key"}, follow=True,
            )
        self.assertContains(response, "Please clarify the license.")
        self.assertFalse(self.client.session["hugselect_search_results"]["openai_fallback_required"])
