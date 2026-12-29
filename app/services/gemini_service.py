import json
from google import genai
from app.config import settings
from app.schemas import MonitoringConfig

SYSTEM = '''
You convert a user's surveillance monitoring instruction into a compact JSON configuration.
Return only JSON with keys:
action, target_object, detector_labels, clip_descriptions, attributes, alert_rules.
action must be track, detect, or alert.
detector_labels: 3-8 concise object category prompts suitable for YOLO-World.
Do not put colours or complex sentences in detector_labels unless needed; include the base object category.
clip_descriptions: 4-10 concise visual descriptions for CLIP, including the exact requested target and useful hard negatives.
attributes: visible attributes only (colour, clothing, type, carried item).
alert_rules: list of objects with kind, threshold, description. Allowed kinds:
repeat_appearances, night_presence, restricted_zone, loitering.
Do not invent facts about a video. If no alert is requested, return [].
'''

def parse_instruction(instruction: str) -> MonitoringConfig:
    if not settings.gemini_api_key:
        # Deterministic fallback keeps local computer-vision testing possible without Gemini.
        words = instruction.lower().replace(",", " ").split()
        object_terms = [w for w in words if w in {
            "person", "car", "sedan", "truck", "van", "suv", "motorcycle",
            "bicycle", "backpack", "dog", "bus"
        }]
        target = object_terms[-1] if object_terms else "object"
        colour_terms = [w for w in words if w in {
            "blue", "red", "white", "black", "green", "yellow", "gray", "grey"
        }]
        desc = " ".join(colour_terms + [target]).strip()
        return MonitoringConfig(
            instruction=instruction, action="track", target_object=target,
            detector_labels=list(dict.fromkeys([target, "vehicle" if target in {"sedan","car","truck","van","suv"} else target])),
            clip_descriptions=[f"a {desc}", f"a {target}", f"a different {target}"],
            attributes=colour_terms
        )

    client = genai.Client(api_key=settings.gemini_api_key)
    prompt = f"{SYSTEM}\n\nUser instruction: {instruction}"
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config={"response_mime_type": "application/json"}
    )
    data = json.loads(response.text)
    return MonitoringConfig(
        instruction=instruction,
        action=data.get("action", "track"),
        target_object=data.get("target_object", "object"),
        detector_labels=data.get("detector_labels", []),
        clip_descriptions=data.get("clip_descriptions", []),
        attributes=data.get("attributes", []),
        alert_rules=data.get("alert_rules", [])
    )
