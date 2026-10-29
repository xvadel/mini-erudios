from erudios.ingest.extract import extract_html, normalise_whitespace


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
