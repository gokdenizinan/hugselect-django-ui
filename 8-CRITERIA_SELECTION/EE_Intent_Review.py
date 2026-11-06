"""Conservative text checks for priorities proposed by the hosted extractor."""

from functools import lru_cache
import re


REQUIRED = re.compile(r"\b(?:must|require(?:s|d)?|mandatory|essential|only|forbid(?:den)?)\b")
PREFERRED = re.compile(
    r"\b(?:should|could|prefer(?:s|red|able)?|optional|bonus|nice extra|would be useful)\b"
)
NAMED_LICENSE = re.compile(
    r"\b(?:mit|apache 2 0|(?:a?gpl|lgpl|mpl) [123] 0|"
    r"bsd [234] clause|cc by(?: nc)?(?: sa| nd)? [1-4] 0|cc0 1 0)\b"
)
TASK_NAMES = {
    "text generation": {"generate text"},
    "text classification": {"text classifier", "classify text"},
    "automatic speech recognition": {"asr", "speech to text", "transcribe speech"},
    "text to speech": {"tts", "synthesize speech", "synthesise speech"},
    "translation": {"translate", "translating"},
}


def normalized_phrase(text):
    return " ".join(re.findall(r"[\w]+", str(text).casefold().replace("_", " ")))


def contains_phrase(text, value):
    return bool(value) and f" {value} " in f" {text} "


def request_clauses(text):
    # A decimal point in e.g. Apache-2.0 is not a sentence boundary.
    return [
        normalized_phrase(part)
        for part in re.split(r"(?<=[.!?])\s+|[;\n]|\b(?:but|whereas)\b", text, flags=re.I)
        if part.strip()
    ]


@lru_cache(maxsize=1)
def _language_names():
    from pycountry import languages

    names = {}
    codes = {}
    for language in languages:
        identifiers = {
            code for key in ("alpha_2", "alpha_3")
            if (code := getattr(language, key, None))
        }
        forms = identifiers | {normalized_phrase(language.name)}
        for form in forms:
            names[form] = forms
        for code in identifiers:
            codes[code] = forms
    return names | codes


def value_forms(value, feature_key):
    value = normalized_phrase(value)
    if feature_key == "task":
        # Resolve the recognized abbreviations when the extractor emits one.
        task = {"asr": "automatic speech recognition", "tts": "text to speech"}.get(value, value)
        return {value, task} | TASK_NAMES.get(task, set())
    if feature_key == "language":
        return _language_names().get(value, {value})
    if feature_key == "license_name":
        return {re.sub(r"^(?:license|licence) | (?:license|licence)$", "", value)}
    return {value}


def declared_priority(clauses, forms):
    """Only change priorities where the wording provides a clear cue."""
    # A two-letter language code such as 'it' must not match incidental prose.
    names = {form for form in forms if len(form) > 2} or forms
    mentioned = [clause for clause in clauses if any(contains_phrase(clause, name) for name in names)]
    if any(REQUIRED.search(clause) for clause in mentioned):
        return "must"
    if any(PREFERRED.search(clause) for clause in mentioned):
        return "prefer"
    return None


def required_named_licenses(clauses):
    """Recognize explicitly named common identifiers in unambiguously hard clauses."""
    return {
        match.group()
        for clause in clauses
        if REQUIRED.search(clause) and not PREFERRED.search(clause)
        for match in NAMED_LICENSE.finditer(clause)
    }


def mandatory_translation_direction(clauses):
    languages = _language_names()
    return any(
        REQUIRED.search(clause)
        and re.search(r"\btranslat(?:e|ion|ing)\b", clause)
        and (
            contains_phrase(clause, "in that direction")
            or any(source in languages and target in languages and source != target
                   for source, target in re.findall(r"\b(\w+) (?:to|into) (\w+)\b", clause))
        )
        for clause in clauses
    )
