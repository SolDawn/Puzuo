"""Decode bounded inline images without resolving filesystem paths or URLs."""


def decode(value):
    import base64
    import io
    from PIL import Image, ImageOps

    if not isinstance(value, str) or len(value) > 11184848:
        raise ValueError("expected a PNG or JPEG data URI of at most 8 MiB")
    header, _, payload = value.partition(",")
    formats = {"data:image/png;base64": "PNG", "data:image/jpeg;base64": "JPEG"}
    if header not in formats:
        raise ValueError(
            "use a PNG or JPEG data URI from puzuo.media.image_input(path)"
        )
    try:
        data = base64.b64decode(payload, validate=True)
        if len(data) > 8388608:
            raise ValueError("image exceeds 8 MiB")
        with Image.open(io.BytesIO(data), formats=[formats[header]]) as image:
            if image.width * image.height > 16777216 or getattr(
                image, "is_animated", False
            ):
                raise ValueError("expected one image of at most 16 megapixels")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError, ValueError) as exc:
        raise ValueError(f"invalid image data ({exc})") from exc


class RGB:
    """Decode a PNG or JPEG, apply EXIF orientation and resize to a fixed RGB grid."""

    interface_version = 1
    modality = "image"
    parameters = {
        "size": {"type": "integer", "minimum": 32, "maximum": 1024, "default": 224}
    }

    def validate_input(self, value, options):
        decode(value)

    def batch(self, values, options):
        import torch
        from PIL import Image

        size = options["size"]
        images = []
        for value in values:
            image = decode(value).resize((size, size), Image.Resampling.BICUBIC)
            images.append(
                torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(
                    size, size, 3
                )
            )
        return torch.stack(images).permute(0, 3, 1, 2)


COMPONENTS = {"rgb": RGB}
