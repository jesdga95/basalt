"""A region changes only the pixels on this use of an image UUID."""
import base64
import io
import json
import struct
import urllib.error
import zlib
from unittest.mock import patch

import pytest
from PIL import Image, ImageOps

from serve.api.openapi import spec
from serve.frontend import _image_source
from serve.image_ids import ImageIds
from serve.tests.test_image_ids import request
from serve.tests.test_openapi_image_ids import REFERENCE, validator


def picture(fmt="PNG", orientation=None):
    im = Image.new("RGBA" if fmt == "PNG" else "RGB", (12, 8))
    for y in range(8):
        for x in range(12):
            im.putpixel((x, y), (x * 20, y * 30, 25))
    if fmt == "PNG":
        im.putpixel((5, 4), (0, 0, 0, 0))
    stream = io.BytesIO()
    exif = Image.Exif()
    if orientation:
        exif[274] = orientation
    im.save(stream, format=fmt, exif=exif)
    return stream.getvalue()


class Reader:
    def __init__(self, data):
        self.data = data
        self.reads = 0

    def read(self, sources, allowed):
        self.reads += 1
        if sources != ["https://example.com/a"]:
            raise ValueError("refused")
        return [self.data]


def resolve(ids, reader, box, url=None, owner="a"):
    req = request("frame", url)
    if box is not None:
        req["messages"][0]["content"][0]["uuid_crop"] = box
    part = ids.request(req, owner, reader, None)["messages"][0]["content"][0]
    assert "uuid_crop" not in part
    return base64.b64decode(_image_source(part).split(",")[1])


def test_each_region_is_relative_to_the_complete_original():
    raw = picture()
    reader, ids = Reader(raw), ImageIds()
    first = resolve(ids, reader, [4, 3, 8, 6], "https://example.com/a")
    im = Image.open(io.BytesIO(first))
    assert im.size == (4, 3)
    assert im.getpixel((1, 1)) == (255, 255, 255)
    assert im.getpixel((0, 0)) == (80, 90, 25)
    assert im.getpixel((3, 2)) == (140, 150, 25)
    assert not im.getexif()
    assert resolve(ids, reader, [4, 3, 8, 6]) == first
    edge = resolve(ids, reader, [11, 7, 12, 8])
    assert Image.open(io.BytesIO(edge)).getpixel((0, 0)) == (220, 210, 25)
    assert resolve(ids, reader, None) == raw
    assert ids.size == len(raw) and reader.reads == 1
    with pytest.raises(ValueError, match="Cache miss"):
        resolve(ids, reader, [1, 1, 4, 4], owner="b")


def test_box_in_the_upright_pixel_space():
    raw = picture("JPEG", 6)
    actual = resolve(ImageIds(), Reader(raw), [0, 8, 8, 12], "https://example.com/a")
    with Image.open(io.BytesIO(raw)) as src:
        expected = ImageOps.exif_transpose(src).crop((0, 8, 8, 12))
    assert Image.open(io.BytesIO(actual)).tobytes() == expected.tobytes()


@pytest.mark.parametrize("orientation", [2, 6])
def test_png_crop_uses_the_same_axes_as_the_native_decoder(orientation):
    # PNG goes straight to the decoder, which reads the stored rows even when the file has EXIF.
    raw = picture(orientation=orientation)
    reader, ids = Reader(raw), ImageIds()
    box = [8, 3, 12, 7]
    crop = resolve(ids, reader, box, "https://example.com/a")
    with Image.open(io.BytesIO(crop)) as result, Image.open(io.BytesIO(raw)) as source:
        assert result.convert("RGB").tobytes() == source.crop(box).convert("RGB").tobytes()
        assert not result.getexif()
    assert resolve(ids, reader, None) == raw


@pytest.mark.parametrize("mode,key,foreground", [
    ("1", 0, 255), ("L", 42, 91), ("RGB", (2, 7, 11), (63, 91, 15)), ("I;16", 257, 0xA0FF),
])
def test_png_crop_preserves_transparent_samples_and_gray_depth(mode, key, foreground):
    image = Image.new(mode, (5, 3), key)
    image.putpixel((3, 1), foreground)
    buf = io.BytesIO()
    image.save(buf, format="PNG", transparency=key)
    crop = resolve(ImageIds(), Reader(buf.getvalue()), [2, 1, 4, 2], "https://example.com/a")
    with Image.open(io.BytesIO(crop)) as result:
        assert result.info["transparency"] == key
        assert result.getpixel((0, 0)) == key
        assert result.getpixel((1, 0)) == foreground
        if mode != "I;16":
            rgba = result.convert("RGBA")
            white = Image.new("RGB", result.size, "white")
            white.paste(rgba, mask=rgba.getchannel("A"))
            assert white.getpixel((0, 0)) == (255, 255, 255)
            assert white.getpixel((1, 0)) == image.convert("RGB").getpixel((3, 1))


def keyed_png(bits, colour, key, row):
    # Pillow cannot write packed greyscale or 16-bit RGB. Build a single unfiltered row.
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    header = struct.pack(">IIBBBBB", 2, 1, bits, colour, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"tRNS", key)
            + chunk(b"IDAT", zlib.compress(b"\0" + row)) + chunk(b"IEND", b""))


@pytest.mark.parametrize("bits,scale", [(2, 85), (4, 17)])
def test_packed_greyscale_transparency_scales_with_the_pixels(bits, scale):
    row = bytes([(1 << (8 - bits)) | (2 << (8 - 2 * bits))])
    raw = keyed_png(bits, 0, b"\0\1", row)
    crop = resolve(ImageIds(), Reader(raw), [0, 0, 2, 1], "https://example.com/a")
    with Image.open(io.BytesIO(crop)) as result:
        assert result.info["transparency"] == scale
        assert result.getpixel((0, 0)) == scale
        assert result.getpixel((1, 0)) == 2 * scale


def test_rgb16_key_is_not_guessed_from_truncated_pixels():
    # These colours have the same high bytes. Only the first one should be transparent.
    key = struct.pack(">3H", 257, 514, 771)
    raw = keyed_png(16, 2, key, key + struct.pack(">3H", 258, 515, 772))
    reader, ids = Reader(raw), ImageIds()
    with pytest.raises(ValueError, match="16-bit RGB"):
        resolve(ids, reader, [0, 0, 2, 1], "https://example.com/a")
    assert resolve(ids, reader, None) == raw


@pytest.mark.parametrize("box", [[], [0, 0, 1], [0, 0, 0, 1], [1, 2, 0, 3], [0, -1, 1, 2],
                                 [0, 0, 13, 1], [0, 0, 12, 9], "auto", [0.5, 0, 1, 1], [0, False, 1, 1]])
def test_invalid_box_is_not_clipped(box):
    with pytest.raises(ValueError, match="uuid_crop"):
        resolve(ImageIds(), Reader(picture()), box, "https://example.com/a")


def test_budgets_charge_source_pixels_before_load_and_count_result_bytes():
    data = picture()
    reader = Reader(data)
    req = request("frame", "https://example.com/a")
    part = req["messages"][0]["content"][0]
    part["uuid_crop"] = [0, 0, 1, 1]
    req["messages"][0]["content"].append(part.copy())
    with patch("serve.image_ids.IMAGE_MAX_PIXELS", 191), pytest.raises(ValueError, match="source pixel budget"):
        ImageIds().request(req, "a", reader, None)
    with pytest.raises(ValueError, match="cache byte limit"):
        resolve(ImageIds(byte_limit=len(data)), reader, [0, 0, 1, 1], "https://example.com/a")
    with patch("serve.image_ids.IMAGE_MAX_BYTES", 1), pytest.raises(ValueError, match="image byte limit"):
        resolve(ImageIds(), reader, [0, 0, 1, 1], "https://example.com/a")


def test_upload_access_checks_apply_and_missing_id_is_rejected():
    reader, ids = Reader(picture()), ImageIds()
    with pytest.raises(ValueError, match="refused"):
        resolve(ids, reader, [0, 0, 1, 1], "/local/path")
    assert ids.size == 0
    req = request("frame", "https://example.com/a")
    part = req["messages"][0]["content"][0]
    part.pop("uuid")
    part["uuid_crop"] = [1, 0, 2, 3]
    with pytest.raises(ValueError, match="needs an image UUID"):
        ids.requested(req)
    for name in ("ChatContentPart", "MessagesInputBlock"):
        schema = validator(spec(), name)
        assert not schema.is_valid(part)
        assert schema.is_valid({**REFERENCE, "uuid_crop": [0, 0, 1, 1]})
        assert not schema.is_valid({**REFERENCE, "uuid_crop": [0, -1, 1, 1]})


@pytest.fixture
def image_server():
    from serve.tests.test_openapi_image_ids import ImageContractOverHttp
    server = ImageContractOverHttp()
    server.setUp()
    try:
        server.service.vision = Reader(picture())
        body = {"model": "mock", **request("frame", "https://example.com/a")}
        session, _ = server._post("/v1/chat/completions", body)
        assert session
        yield server, session
    finally:
        server.tearDown()


def pixels(messages):
    source = messages[-1]["content"][0]["source"]
    return base64.b64decode(source.split(",")[1])


def test_http_reference_in_a_tool_result(image_server):
    server, session = image_server
    ref = {"type": "image", "uuid": "frame", "uuid_crop": [1, 2, 4, 6]}
    payload = {"model": "mock", "max_tokens": 8, "messages": [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "screen", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c", "content": [ref]}]}]}
    echoed, _ = server._post("/v1/messages", payload, session)
    assert session == echoed
    assert Image.open(io.BytesIO(pixels(server.seen[-1]))).size == (3, 4)
    ref["uuid_crop"][2] = 19
    with pytest.raises(urllib.error.HTTPError) as exc:
        server._post("/v1/messages", payload, session)
    assert exc.value.code == 400


def test_responses_tool_crop_matches_token_count_and_preserves_original(image_server):
    server, session = image_server
    ref = {"type": "input_image", "uuid": "frame", "image_url": None, "uuid_crop": [1, 2, 4, 6]}
    body = {"model": "mock", "max_output_tokens": 16, "input": [
        {"role": "user", "content": "read"},
        {"type": "function_call", "name": "screen", "call_id": "c", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c", "output": [ref]}]}
    echoed, _ = server._post("/v1/responses", body, session)
    assert echoed == session
    crop = pixels(server.seen[-1])
    assert Image.open(io.BytesIO(crop)).size == (3, 4)
    counted = []
    server.service.count_media_tokens = lambda *args: counted.append(args[0]) or 37
    count = {"model": "mock", "messages": [{"role": "user", "content": [ref]}]}
    echoed, data = server._post("/v1/messages/count_tokens", count, session)
    assert echoed == session and json.loads(data) == {"input_tokens": 37}
    assert pixels(counted[0]) == crop
    del ref["uuid_crop"]
    server._post("/v1/responses", body, session)
    assert pixels(server.seen[-1]) == picture()
    assert server.service.vision.reads == 1
