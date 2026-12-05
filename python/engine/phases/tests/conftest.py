"""Phase-test data factories — ingestion-format sample files.

The hermetic autouse fixtures live one level up (engine/conftest.py)
and apply here automatically; this conftest holds only the test-data
factories the ingestion/extraction tests consume.
"""
from __future__ import annotations

import json
import zipfile

import pytest


WHATSAPP_CONTENT = """\
[1/15/24, 10:23:00 AM] Alice: Hey, are you free tomorrow?
[1/15/24, 10:25:00 AM] Bob: Yes, what time works for you?
[1/15/24, 10:26:00 AM] Alice: Let's say 3pm
<Media omitted>
[1/15/24, 10:27:00 AM] Bob: Sounds good!
"""

NOTION_MD_CONTENT = """\
# My Notion Page

This is exported from Notion.

## Section 1
Some content here.
"""

TXT_CONTENT = """\
Some plain text notes.
Nothing special about the format.
Could be anything.
"""

DAYONE_JSON_CONTENT = json.dumps({
    "entries": [
        {
            "uuid": "ABC123",
            "text": "First journal entry\\. Feeling good today\\.",
            "creationDate": "2024-03-01T08:00:00Z",
            "tags": ["personal", "morning"],
        },
        {
            "uuid": "DEF456",
            "text": "Second entry without tags\\.",
            "creationDate": "2024-03-02T09:30:00Z",
            "tags": [],
        },
    ]
})

@pytest.fixture
def whatsapp_txt(tmp_path):
    f = tmp_path / "WhatsApp Chat - Alice.txt"
    f.write_text(WHATSAPP_CONTENT, encoding="utf-8")
    return f

@pytest.fixture
def whatsapp_zip(tmp_path):
    zip_path = tmp_path / "WhatsApp Chat - Alice.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("WhatsApp Chat - Alice.txt", WHATSAPP_CONTENT)
    return zip_path

@pytest.fixture
def txt_file(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text(TXT_CONTENT, encoding="utf-8")
    return f

@pytest.fixture
def notion_md_file(tmp_path):
    # Notion exports have a 32-char hex hash in the filename
    f = tmp_path / "My Page 1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d.md"
    f.write_text(NOTION_MD_CONTENT, encoding="utf-8")
    return f

@pytest.fixture
def notion_zip(tmp_path):
    zip_path = tmp_path / "Export.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "My Page 1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d.md",
            NOTION_MD_CONTENT,
        )
        zf.writestr(
            "Another Page aabbccddeeff00112233445566778899.md",
            "# Another Page\nSome content.",
        )
    return zip_path

@pytest.fixture
def dayone_json_file(tmp_path):
    f = tmp_path / "Journal.json"
    f.write_text(DAYONE_JSON_CONTENT, encoding="utf-8")
    return f


@pytest.fixture
def html_file(tmp_path):
    f = tmp_path / "export.html"
    f.write_text("<html><body>Some content</body></html>", encoding="utf-8")
    return f
