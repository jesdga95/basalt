"""NemoChonk's Pixtral tower in vision/mmproj. BF16 in forward order, with no tensor padding."""
import math


MAGIC = b"NCPIXTL1"


def vision_layout():
    yield "vision_encoder.patch_conv.weight", [2048, 3, 14, 14]
    yield "vision_encoder.ln_pre.weight", [2048]
    for i in range(30):
        prefix = f"vision_encoder.transformer.layers.{i}."
        yield prefix + "attention_norm.weight", [2048]
        for projection in ("wq", "wk", "wv", "wo"):
            yield prefix + f"attention.{projection}.weight", [2048, 2048]
        yield prefix + "ffn_norm.weight", [2048]
        yield prefix + "feed_forward.w1.weight", [6144, 2048]
        yield prefix + "feed_forward.w3.weight", [6144, 2048]
        yield prefix + "feed_forward.w2.weight", [2048, 6144]
    yield "pre_mm_projector_norm.weight", [2048]
    yield "patch_merger.merging_layer.weight", [2048, 8192]
    yield "vision_language_adapter.w_in.weight", [3072, 2048]
    yield "vision_language_adapter.w_out.weight", [3072, 3072]


def add_vision(writer, entries):
    """Validate all shapes before copying the original tensor ranges in the order read by vision.cu."""
    parts = [MAGIC]
    for key, shape in vision_layout():
        if key not in entries:
            raise ValueError(f"missing vision tensor {key}")
        path, offset, size, dtype, dims = entries[key]
        if dims != shape or dtype != "BF16" or size != 2 * math.prod(shape):
            raise ValueError(f"{key}: expected BF16 {shape}, got {dtype} {dims} and {size} bytes")
        parts.append((path, offset, size))
    writer.add_parts("vision/mmproj", parts, align=1)
