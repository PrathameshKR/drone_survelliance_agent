
import json

from google import genai

from app.config import settings
from app.schemas import MonitoringConfig


SYSTEM = '''
You convert a user's surveillance monitoring instruction into a compact JSON configuration.

Return only JSON with keys:
action, target_object, detector_labels, clip_descriptions, attributes, alert_rules.

action must be track, detect, or alert.

detector_labels:
3-8 concise object category prompts suitable for YOLO-World.

clip_descriptions:
4-10 concise visual descriptions for CLIP, including the exact requested target and useful hard negatives.

attributes:
A list of visible attributes only (colour, clothing, type, carried item).
Return [] when no attributes are specified.

alert_rules:
A list of objects with kind, threshold, description.
Allowed kinds:
repeat_appearances, night_presence, restricted_zone, loitering.
Return [] if no alert is requested.

All list fields MUST be JSON arrays, never objects.
Do not invent facts about a video.
'''


def normalize_string_list(value, field_name):
    """Normalize Gemini output into a list of strings."""

    if value is None:
        return []

    if isinstance(value, list):
        return [
            str(item).strip()
            for item in value
            if isinstance(item, (str, int, float))
            and str(item).strip()
        ]

    if isinstance(value, str):
        return [value.strip()] if value.strip() else []

    if isinstance(value, dict):
        # Empty objects are treated as empty lists.
        # Non-empty objects are converted into readable
        # key/value descriptions rather than discarded.
        return [
            f"{key}: {item}"
            for key, item in value.items()
            if item is not None and item is not False
        ]

    raise ValueError(
        f"Gemini returned an unsupported value for {field_name}: "
        f"{type(value).__name__}"
    )


def normalize_alert_rules(value):
    """Ensure alert_rules is a list of valid rule objects."""

    if value is None or value == {}:
        return []

    if isinstance(value, dict):
        value = [value]

    if not isinstance(value, list):
        raise ValueError("Gemini alert_rules must be a list.")

    return value


def parse_instruction(instruction: str) -> MonitoringConfig:

    if not settings.gemini_api_key:

        words = instruction.lower().replace(",", " ").split()

        object_terms = [
            word for word in words
            if word in {
                "person", "car", "sedan", "truck", "van", "suv",
                "motorcycle", "bicycle", "backpack", "dog", "bus"
            }
        ]

        target = object_terms[-1] if object_terms else "object"

        colour_terms = [
            word for word in words
            if word in {
                "blue", "red", "white", "black", "green",
                "yellow", "gray", "grey"
            }
        ]

        desc = " ".join(colour_terms + [target]).strip()

        return MonitoringConfig(
            instruction=instruction,
            action="track",
            target_object=target,
            detector_labels=list(dict.fromkeys([
                target,
                "vehicle" if target in {
                    "sedan", "car", "truck", "van", "suv"
                } else target
            ])),
            clip_descriptions=[
                f"a {desc}",
                f"a {target}",
                f"a different {target}"
            ],
            attributes=colour_terms
        )

    client = genai.Client(api_key=settings.gemini_api_key)

    prompt = f"{SYSTEM}\n\nUser instruction: {instruction}"

    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    data = json.loads(response.text)

    if not isinstance(data, dict):
        raise ValueError("Gemini response must be a JSON object.")

    return MonitoringConfig(
        instruction=instruction,
        action=data.get("action", "track"),
        target_object=data.get("target_object", "object"),
        detector_labels=normalize_string_list(
            data.get("detector_labels"),
            "detector_labels"
        ),
        clip_descriptions=normalize_string_list(
            data.get("clip_descriptions"),
            "clip_descriptions"
        ),
        attributes=normalize_string_list(
            data.get("attributes"),
            "attributes"
        ),
        alert_rules=normalize_alert_rules(
            data.get("alert_rules")
        )
    )
