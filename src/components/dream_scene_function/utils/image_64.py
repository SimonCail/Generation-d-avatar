import base64
import io


def image_to_base64(image):
    """Convertit une image PIL → base64."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
