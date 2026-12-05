"""
Tests for web search functionality.
"""

import pytest
from kernel.web_search import brave_web_search


@pytest.mark.integration
def test_brave_web_search():
    result = brave_web_search("Which is the capital of Germany?", 1)
    assert "Berlin" in str(result)
