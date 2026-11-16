import os
import re
import xml.etree.ElementTree as ET
from collections import Counter

DATA_DIR = "data/atco2_1h"

entity_pattern = re.compile(
    r"\[#(callsign|command|value)\](.*?)\[/#\1\]",
    re.IGNORECASE
)

entity_counts = Counter()
segments = []
xml_files = 0

for filename in os.listdir(DATA_DIR):
    if not filename.endswith(".xml"):
        continue

    xml_files += 1
    path = os.path.join(DATA_DIR, filename)

    tree = ET.parse(path)
    root = tree.getroot()

    for segment in root.findall("segment"):
        text_element = segment.find("text")

        if text_element is None or text_element.text is None:
            continue

        annotated_text = text_element.text.strip()

        entities = []

        for match in entity_pattern.finditer(annotated_text):
            entity_type = match.group(1).lower()
            entity_text = match.group(2).strip()

            entity_counts[entity_type] += 1

            entities.append({
                "type": entity_type,
                "text": entity_text
            })

        clean_text = re.sub(
            r"\[#(?:callsign|command|value)\](.*?)\[/#(?:callsign|command|value)\]",
            r"\1",
            annotated_text
        )

        segments.append({
            "text": clean_text,
            "annotated_text": annotated_text,
            "entities": entities
        })


print("ATCO2 Dataset Exploration")
print("-------------------------")

print(f"XML files: {xml_files}")
print(f"Segments: {len(segments)}")

print("\nEntity counts:")
for entity, count in entity_counts.items():
    print(f"{entity}: {count}")


print("\nExample annotations:")

for example in segments[:5]:

    print("\nTranscript:")
    print(example["text"])

    print("Entities:")

    for entity in example["entities"]:
        print(f"  {entity['text']} -> {entity['type']}")