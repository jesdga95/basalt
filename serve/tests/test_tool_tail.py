from serve.tool_calls import _tail


def test_partial_closing_tag_is_retained():
    assert _tail("</fu", "</function>") == "</fu"
