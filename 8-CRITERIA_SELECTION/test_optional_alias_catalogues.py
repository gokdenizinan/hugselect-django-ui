import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import EE_Alias_Creation_cached as aliases


class OptionalAliasCataloguesTests(TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.catalogues = Path(temp) / "alias_candidates"
        self.catalogues.mkdir()
        self.enterContext(patch.object(aliases, "__file__", str(Path(temp) / "provider.py")))
        self.enterContext(patch.dict(aliases._GLOBAL_CANDIDATES, clear=True))
        self.enterContext(patch.dict(aliases._GLOBAL_EMBEDDINGS, clear=True))

    def test_model_identifiers_without_catalogues_keep_grammatical_matches(self):
        with patch.object(aliases, "get_model") as get_model:
            resolver = aliases.AliasResolver(
                synonym_provider_factory=aliases.make_embedding_provider_factory()
            )
            terms = ["Owner/Model"]
            grams, (synonyms, _) = resolver.resolve(["modelID", "model_id"], terms)

        self.assertIn("owner/model", grams)
        self.assertEqual(synonyms, [])
        get_model.assert_not_called()

    def test_missing_optional_file_preserves_available_catalogues(self):
        (self.catalogues / "language.json").write_text(json.dumps(["english"]))
        (self.catalogues / "model_id.json").write_text(json.dumps(["owner/model"]))
        model = Mock()
        model.encode.side_effect = [
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            np.array([1.0, 0.0]),
        ]
        with patch.object(aliases, "get_model", return_value=model):
            provider = aliases.EmbeddingSynonymProvider(["language", "modelID", "model_id"])
            result = provider("English")

        self.assertEqual(provider.candidates, ["english", "owner/model"])
        self.assertEqual(result, [aliases.SynonymAlias("english", 1.0)])

    def test_missing_required_catalogue_remains_an_error(self):
        with self.assertRaises(FileNotFoundError):
            aliases.EmbeddingSynonymProvider(["language", "modelID"])

    def test_malformed_optional_catalogue_remains_an_error(self):
        (self.catalogues / "modelID.json").write_text("{")
        with self.assertRaises(json.JSONDecodeError):
            aliases.EmbeddingSynonymProvider(["modelID"])
