"""Image references scoped by an API key or an unguessable HTTP conversation token."""
import base64
import copy
import hashlib
import re
import secrets
import threading
from collections import OrderedDict

from serve.engine.image_source import IMAGE_MAX_BYTES
from serve.engine.vision import IMAGE_MAX_PIXELS, Vision
from serve.frontend import IMAGE_PARTS, _image_source


def image_parts(req):
    """Image content parts in message order, including Anthropic tool-result content."""
    messages = req.get("messages")
    if not isinstance(messages, list):
        return
    for message in messages:
        if not isinstance(message, dict):
            continue
        pending = [message.get("content")]
        while pending:
            part = pending.pop()
            if isinstance(part, list):
                pending.extend(reversed(part))
            elif isinstance(part, dict):
                if part.get("type") in IMAGE_PARTS:
                    if "uuid_crop" in part and "uuid" not in part:
                        raise ValueError("uuid_crop needs an image UUID")
                    yield part
                elif part.get("type") == "tool_result":
                    pending.append(part.get("content"))


def owner(headers, authenticated_key):
    """Return a trusted owner and the session token to echo for unkeyed callers."""
    if authenticated_key:
        return ("api-key", hashlib.sha256(authenticated_key.encode()).hexdigest()), None
    session = headers.get("X-Basalt-Image-Session", "")
    if not re.fullmatch(r"[0-9a-f]{64}", session):
        session = secrets.token_hex(32)
    return ("conversation", hashlib.sha256(session.encode()).hexdigest()), session


class _Regions:
    """Bound the total source pixels decoded for crops in one request, even for small compressed inputs."""

    def __init__(self):
        self.remaining = IMAGE_MAX_PIXELS

    def reserve(self, pixels):
        if pixels > self.remaining:
            raise ValueError("UUID crops exceed the request's source pixel budget")
        self.remaining -= pixels

    def select(self, box):
        if not isinstance(box, list) or len(box) != 4 or not all(type(v) is int for v in box):
            raise ValueError("uuid_crop must contain four integer edges")
        left, top, right, bottom = box
        if not (0 <= left < right and 0 <= top < bottom):
            raise ValueError("uuid_crop needs a nonempty rectangle at nonnegative coordinates")
        self.box = tuple(box)

    def extract(self, image):
        if self.box[2] > image.width or self.box[3] > image.height:
            raise ValueError("uuid_crop is outside the image")
        result = image.crop(self.box)
        result.info.clear()
        return result


class ImageIds:
    def __init__(self, capacity=64, byte_limit=64 << 20):
        self.capacity, self.byte_limit = capacity, byte_limit
        self.items = OrderedDict()
        self.size = 0
        self.lock = threading.RLock()

    def resolve(self, scope, uid, source, index, read):
        if not isinstance(uid, str) or not uid or len(uid) > 1024:
            raise ValueError("Image uuid must be a nonempty string of at most 1024 characters")
        key = (scope, uid)
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        if not source:
            raise ValueError(f"Cache miss for image at index {index} but data is not provided.")
        data = read(source)
        if len(data) > self.byte_limit:
            raise ValueError("Image is too large for the UUID cache")
        with self.lock:
            # A concurrent upload cannot rebind a UUID already retained by its owner.
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
            self.items[key] = data
            self.size += len(data)
            while len(self.items) > self.capacity or self.size > self.byte_limit:
                _, removed = self.items.popitem(last=False)
                self.size -= len(removed)
        return data

    @staticmethod
    def requested(req):
        return any("uuid" in part for part in image_parts(req))

    def request(self, req, scope, vision, allowed):
        """Resolve OpenAI/Anthropic image content before the model's dialect normalizes it."""
        result = copy.deepcopy(req)
        regions = None
        resolved_bytes = 0
        for index, part in enumerate(image_parts(result)):
            if "uuid" not in part:
                continue
            if vision is None:
                raise ValueError("this server was started without image input (--vision)")
            if "uuid_crop" in part:
                regions = regions or _Regions()
                regions.select(part["uuid_crop"])
            data = self.resolve(scope, part["uuid"], _image_source(part), index,
                                lambda source: vision.read([source], allowed)[0])
            resolved_bytes += len(data)
            if resolved_bytes > self.byte_limit:
                raise ValueError("The request's UUID images exceed the image cache byte limit")
            if "uuid_crop" in part:
                data = Vision.normalize(data, crop=regions)
                if len(data) > IMAGE_MAX_BYTES:
                    raise ValueError("UUID crop exceeds the image byte limit")
                resolved_bytes += len(data)
                if resolved_bytes > self.byte_limit:
                    raise ValueError("The request's UUID images exceed the image cache byte limit")
                del part["uuid_crop"]
            mime = "image/png"
            if data[:3] == b"\xff\xd8\xff":
                mime = "image/jpeg"
            elif data[:2] == b"BM":
                mime = "image/bmp"
            elif data[:6] in (b"GIF87a", b"GIF89a"):
                mime = "image/gif"
            encoded = base64.b64encode(data).decode("ascii")
            if part["type"] == "image":
                part.clear()
                part.update(type="image", source={"type": "base64", "media_type": mime, "data": encoded})
            else:
                part["image_url"] = {"url": f"data:{mime};base64,{encoded}"}
        return result
