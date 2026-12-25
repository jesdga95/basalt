"""A region changes only the pixels on this use of an image UUID."""
import base64
import io
import json
import urllib.error
import urllib.request
from unittest.mock import patch

import pytest
from PIL import Image, ImageOps

from serve.api.openapi import spec
from serve.frontend import _image_source
from serve.image_ids import ImageIds
from serve.tests.test_image_ids import request
from serve.tests.test_openapi_image_ids import HEADER, REFERENCE, validator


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


def test_http_reference_in_a_tool_result():
    from serve.tests.test_openapi_image_ids import ImageContractOverHttp
    server = ImageContractOverHttp()
    server.setUp()
    try:
        server.service.vision = Reader(picture())
        def post(path, payload, token=None):
            headers = {"Content-Type": "application/json"}
            if token:
                headers[HEADER] = token
            req = urllib.request.Request(server.base + path, json.dumps(payload).encode(), headers)
            with urllib.request.urlopen(req, timeout=5) as res:
                return res.headers[HEADER], res.read()

        session, _ = post("/v1/chat/completions", {"model": "mock", **request("frame", "https://example.com/a")})
        ref = {"type": "image", "uuid": "frame", "uuid_crop": [1, 2, 4, 6]}
        payload = {"model": "mock", "max_tokens": 8, "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "screen", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c", "content": [ref]}]}]}
        echoed, _ = post("/v1/messages", payload, session)
        assert session == echoed
        data = server.seen[-1][-1]["content"][0]["source"]
        assert Image.open(io.BytesIO(base64.b64decode(data.split(",")[1]))).size == (3, 4)
        ref["uuid_crop"][2] = 19
        with pytest.raises(urllib.error.HTTPError) as exc:
            post("/v1/messages", payload, session)
        assert exc.value.code == 400
    finally:
        server.tearDown()
