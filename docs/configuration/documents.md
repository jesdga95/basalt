# Documents

A message can carry a document, as on the hosted APIs: a PDF, an Office file or a text file, in a user turn or in a tool result. The model reads it on
every model and every API. Claude Code's Read tool sends a PDF this way, so asking Claude Code to read a paper, a datasheet or a spec
works against Basalt.

| API | Part | Bytes |
|---|---|---|
| Anthropic Messages | `{"type": "document", "source": {...}, "title": "...", "context": "..."}` | `source` of type `base64` (PDF or text), `text`, `content` or `url` |
| Chat Completions | `{"type": "file", "file": {"filename": "...", "file_data": "data:application/pdf;base64,..."}}` | `file_data` |
| Responses | `{"type": "input_file", "filename": "...", "file_data": "data:application/pdf;base64,..."}` | `file_data` or `file_url` |

The base64 may be on one line or wrapped in lines, as MIME encoders write it; spaces and line breaks in it are skipped, as in an
image's `data:` URL.

A `url` source or a `file_url` is an `http(s)` URL, a `file:` URL or a path, read under the same rules as an image named that way
([image sources](image-sources.md)): from this machine any of them, from elsewhere only hosts and directories the server allows. A
harness on the same machine can name the file instead of sending its bytes on every turn.

## Pages

Basalt adds `"pages"` beside a document's other fields (`file.pages` in Chat Completions): pages and ranges such as `"1-5,8"`. Only
those pages are read, under their own numbers, and the frame says which (`read="1-5,8"`). With a path, a harness can hand the model
pages 40-55 of a long manual without parsing it.

## What the model sees

- A PDF's text layer, page by page, inside `<document name="..." pages="N">` with a `[page K]` line before each page, so the model can
  name pages. A `context` (Anthropic) comes first, in `<context>`.
- A page with no text whose content is an image (a scan) is that image, read by the vision encoder like any image in a message
  (`[page K: scanned, as an image]`). A page with under 200 characters of text (a slide, a stamped scan) gives its text and then its
  largest image, when that has at least 512 x 512 pixels (`[page K, with its image]`). Images need `--vision`; a system prompt cannot
  hold one. An image over the encoder's 64 megapixels or 32 MiB is halved in width and height until it fits. One over 18.75
  megapixels in colour is read only up to 64 megapixels, without a soft mask, and stored as a JPEG, as the rows of a PNG or as plain
  samples of up to 75 MB; one over 75 megapixels in grey only as a JPEG without a soft mask. Either gives way to an image within those
  limits that has at least 512 x 512 pixels. A page with neither text nor image says `[page K: no text]`.
- What a form's fields are filled in with follows their page under `[page K: filled form fields]`, one `name: value` line each in the
  order of the page. The name is the field's tooltip when it has one. A ticked box says `checked`, a group of options the one chosen.
  Empty and hidden fields are left out.
- Text typed onto a page in a PDF viewer, and comments, are put into the page's text at their place: after the words before them on
  their line (`Given name: [typed: Marta]`), after the words a comment marks (`within 30 days [comment by Ann: Make it 60]`), or beside
  the nearest words when they are on no line. On a page read as its image, one with no words near it follows the image on a line of
  its own, with its box in thousandths of the image (`{"bbox_2d": [left, top, right, bottom], "text_content": "Marta"}`). Hidden ones
  are left out. On a page with over 65,536 bytes of text, or with Hebrew or Arabic, all of them follow the text.
- A Word (`.docx`) file is its paragraphs and tables (cells split by ` | `, the rows of a table in a cell by `; `), with the text of
  content controls and text boxes in place and tracked changes as accepted. The numbers and bullets that Word shows in front of
  paragraphs (`3.2`, `(a)`, `Article 5`) are part of the text. A word with a pronunciation above it is read without
  the pronunciation. Footnotes, endnotes and comments stand where their marks do (`[footnote 2: ...]`, `[comment by NAME: ...]`). The
  headers of its pages come first and the footers last, each text once (`[header: ...]`, `[footer: ...]`). The text of SmartArt
  stands where the diagram does, a line for each of its texts; in the body each level, up to eight, is indented two spaces.
- A PowerPoint (`.pptx`) file is its slides' text and tables in presentation order (`[slide K]`, `slides="N"`), with the text of
  SmartArt where the diagram stands, as in Word. An Excel (`.xlsx`) file is each sheet's rows (`[sheet NAME]`, `sheets="N"`), a blank
  cell an empty place between its neighbours, a date as `2026-12-31`, a time as `14:30`, a time past 24 hours as `36:15` and a
  percentage as `41.5%`, whatever format the sheet shows them in, and other numbers without the digits that only their storing adds
  (`0.415`, not `0.41499999999999998`). A file saved as Strict Open XML reads the same.
- A sign that an Office file takes from a symbol font (Symbol, Wingdings, Webdings) is that sign: `50 μg`, not `50 mg`.
- A text document (`text/*`, JSON, YAML, XML) is its text. A `content` document (Anthropic) is its own text and image blocks.

The same bytes give the same text every time, and a parsed PDF is kept, so a conversation that resends its document on every turn keeps
its cached prefix and parses it once.

## Search results

An Anthropic `search_result` block (`{"type": "search_result", "source": "...", "title": "...", "content": [...]}`), in a user turn or in
a tool result, is its text blocks, one per line, inside `<search_result source="..." title="...">`. A block without a string `source` and
`title`, or whose `content` is not a list of text blocks, is a 400.

## Refusals

Each is a 400 that names the document: a password-protected or unreadable PDF, more than 600 pages read, a page past the end, `pages`
on a text document, more than 64 MiB, a media type
other than PDF or text, text that is not UTF-8, a URL or path the image rules refuse. The server keeps no files: a `file_id` or a
`file` source is refused with the field to send instead. Citations are not produced.

For Office files the server reads up to 1,000 XML parts and 64 MiB of unpacked XML in all. An Excel workbook counts once
for both the sheet list and the date system. Reading the same sheet or slide more than once counts each time. SmartArt is
counted apart, up to 1,000 parts and 8 MiB; what is over that is left out.

## Example

```sh
curl -s 127.0.0.1:8080/v1/messages -H 'content-type: application/json' -d @- <<EOF
{"model": "model.basalt", "max_tokens": 1024, "messages": [{"role": "user", "content": [
  {"type": "document", "title": "paper.pdf",
   "source": {"type": "base64", "media_type": "application/pdf", "data": "$(base64 -w0 paper.pdf)"}},
  {"type": "text", "text": "What does section 3 measure?"}]}]}
EOF
```
