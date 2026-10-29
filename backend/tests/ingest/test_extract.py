from erudios.ingest.extract import clean_extracted_text, extract_html, normalise_whitespace


def test_normalise_whitespace():
    assert normalise_whitespace("  hello \n\t world   ") == "hello world"


def test_extract_html_success():
    words = " ".join([f"token{i}" for i in range(250)])
    html = f"""
    <!DOCTYPE html>
    <html>
      <head><title>Test Article Title</title></head>
      <body>
        <article>
          <h1>Test Article Title</h1>
          <p>{words}</p>
        </article>
      </body>
    </html>
    """.encode()

    result = extract_html(html, "https://example.com/post")
    assert result is not None
    assert result.word_count >= 200
    assert "token0" in result.text
    assert "token249" in result.text


def test_extract_html_rejects_short_doc():
    html = b"""
    <!DOCTYPE html>
    <html>
      <head><title>Short</title></head>
      <body>
        <p>This is a short paragraph with only a few words.</p>
      </body>
    </html>
    """

    result = extract_html(html, "https://example.com/short")
    assert result is None


def test_clean_extracted_text_pilcrow():
    """Pilcrow (¶) characters are stripped from extracted text."""
    text = "Introduction¶\nThis is content. More content here."
    cleaned = clean_extracted_text(text)
    assert "¶" not in cleaned
    assert "Introduction" in cleaned
    assert "This is content" in cleaned


def test_clean_extracted_text_read_time_line():
    """'[ tags ] · N min read' header lines are removed."""
    text = "[ eval learning cybersecurity ] · 19 min read\nHow do we evaluate models?"
    cleaned = clean_extracted_text(text)
    assert "19 min read" not in cleaned
    assert "How do we evaluate models?" in cleaned

    # Also works without leading tags
    text2 = "13 min read\nTranslations: Korean"
    cleaned2 = clean_extracted_text(text2)
    assert "13 min read" not in cleaned2
    assert "Translations" in cleaned2


def test_clean_extracted_text_date_line():
    """Standalone leading date lines like '28th October 2026' are removed."""
    text = "28th October 2026\nIn general, LLM performance is multidimensional."
    cleaned = clean_extracted_text(text)
    assert "28th October 2026" not in cleaned
    assert "LLM performance" in cleaned

    text2 = "28th October 2026 - Link Blog\nSome article content."
    cleaned2 = clean_extracted_text(text2)
    assert "28th October 2026" not in cleaned2
    assert "Some article content" in cleaned2

    text3 = "Wednesday, 28th October 2026\nIn general, LLM performance is multidimensional."
    cleaned3 = clean_extracted_text(text3)
    assert "28th October 2026" not in cleaned3
    assert "Wednesday" not in cleaned3
    assert "LLM performance" in cleaned3
