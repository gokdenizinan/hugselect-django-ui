# HugSelect SoftwareX revision candidate

HugSelect is a Django application that uses repository evidence and explicit priorities to support model selection on Hugging Face. This source tree is the deployable application for **v1.0.2-rc.1**. The SoftwareX evaluation uses the original, versioned 69,000-record archive as its baseline.

## Run the structured application

Use Python 3.14 with the native structured dependency profile. Start an isolated Elasticsearch 7.17.29 node. Obtain the exact index archive and checksum from the v1.0.1 release, verify the checksum, and restore it. Replace the path in the example with the downloaded archive.

```bash
python -m pip install -r requirements-structured.txt
python tools/elasticsearch_snapshot.py import \
  --url http://127.0.0.1:19200 --index models_t7 \
  --input /path/to/models_t7-2025-04-29.ndjson.gz
export HUGSELECT_ES_URL=http://127.0.0.1:19200
cd hugselect_web
python manage.py migrate
python manage.py check
python manage.py runserver
```

Configure `GEMINI_API_KEY` locally for hosted extraction. The application may download the embedding model during first setup. The form discloses transmission to Gemini. The OpenAI continuation is opt-in and requires a one-request key. Provider-text logging defaults to off. This candidate was verified in a provisioned native environment. The bundled Docker configuration retains the baseline dependency profile.

## Reproduction and attribution

- [v1.0.1 release and exact index archive](https://github.com/gokdenizinan/hugselect-django-ui/releases/tag/v1.0.1)
- [Permanent v1.0.1 archive](https://doi.org/10.5281/zenodo.22210820)
- [Source and test manifest](https://github.com/gokdenizinan/hugselect-django-ui/releases/tag/v1.0.2-rc.1)

The revision candidate uses language names and identifiers from the separately installed `pycountry` package, which wraps Debian's iso-codes data. See its [project attribution](https://pypi.org/project/pycountry/24.6.1/). Earlier offline experiments use the data and scripts tied to their respective archived inputs.

Run `python manage.py test recommender --noinput` from `hugselect_web`. Run `python -m unittest test_intent_review test_optional_alias_catalogues` from `8-CRITERIA_SELECTION`. See `CITATION.cff` for citation metadata.
