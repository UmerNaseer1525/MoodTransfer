"""Local web frontend and image-processing bridge for Mood Transfer."""

import argparse
import base64
import io
import json
import mimetypes
import os
import threading
import time
import webbrowser
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch
from PIL import Image

from moodtransfer.data import fit_for_model, pil_to_tensor, tensor_to_pil
from moodtransfer.lab import lab_to_rgb, rgb_to_lab
from moodtransfer.model import MoodTransferNet
from moodtransfer.paths import SAMPLE_DIR, WEIGHTS_PATH
from moodtransfer.reinhard import reinhard

ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
PORT = 8765

PRESETS = [
    {
        "name": "Sunset",
        "content": "content/01.png",
        "reference": "reference/01.png",
    },
    {
        "name": "Shade",
        "content": "content/02.png",
        "reference": "reference/02.png",
    },
    {
        "name": "Vivid",
        "content": "content/03.png",
        "reference": "reference/03.png",
    },
    {
        "name": "Fog",
        "content": "content/04.png",
        "reference": "reference/04.png",
    },
    {
        "name": "Same photo",
        "content": "content/05.png",
        "reference": "reference/05.png",
    },
]


def _load_model():
    weights_path = Path(WEIGHTS_PATH)
    if not weights_path.exists():
        raise RuntimeError(f"Missing weights at {WEIGHTS_PATH}. Run train.py first.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MoodTransferNet().to(device)
    model.load_head(weights_path, map_location=device)
    model.eval()
    return model, device


def _image_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _load_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def _prepare_pair(content, reference):
    content_image = fit_for_model(content, max_side=512)
    reference_image = fit_for_model(reference, max_side=512)
    return (
        pil_to_tensor(content_image).unsqueeze(0),
        pil_to_tensor(reference_image).unsqueeze(0),
        content_image,
        reference_image,
    )


class Application:
    def __init__(self):
        self.model, self.device = _load_model()

    def process(self, content, reference, strength=100, include_baseline=False):
        content_tensor, reference_tensor, content_image, reference_image = _prepare_pair(
            content, reference
        )
        content_tensor = content_tensor.to(self.device)
        reference_tensor = reference_tensor.to(self.device)
        with torch.no_grad():
            if include_baseline:
                baseline = tensor_to_pil(reinhard(content_tensor, reference_tensor)[0])
            else:
                baseline = None
            lab_out, *_ = self.model.forward_lab(
                content_tensor,
                reference_tensor,
                alpha=max(0.0, min(1.0, float(strength) / 100.0)),
            )
            result = tensor_to_pil(lab_to_rgb(lab_out).clamp(0, 1)[0])
        response = {
            "content": _image_data_url(content_image),
            "reference": _image_data_url(reference_image),
            "result": _image_data_url(result),
        }
        if baseline is not None:
            response["baseline"] = _image_data_url(baseline)
        return response


class MoodTransferHandler(BaseHTTPRequestHandler):
    server_version = "MoodTransfer/1.0"

    def log_message(self, format_string, *args):
        return

    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path):
        if not path.is_file():
            self.send_error(404)
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/presets":
            self._send_json({"presets": [{"name": item["name"]} for item in PRESETS]})
            return
        if parsed.path == "/api/health":
            self._send_json({"status": "ok"})
            return
        if parsed.path == "/":
            self._send_file(FRONTEND_DIR / "index.html")
            return
        relative = parsed.path.lstrip("/")
        if relative in {"styles.css", "app.js"}:
            self._send_file(FRONTEND_DIR / relative)
            return
        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/shutdown":
            self._send_json({"status": "closing"})
            self.server.running = False
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if parsed.path != "/api/process":
            self.send_error(404)
            return
        try:
            content, reference, strength, include_baseline = self._read_process_request()
            response = self.server.application.process(
                content,
                reference,
                strength=strength,
                include_baseline=include_baseline,
            )
            self._send_json(response)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)

    def _read_process_request(self):
        content_type = self.headers.get("Content-Type", "")
        if content_type.startswith("multipart/form-data"):
            fields = self._read_multipart()
            content = fields["content"]
            reference = fields["reference"]
            strength = int(fields.get("strength", ["100"])[0])
            include_baseline = fields.get("includeBaseline", ["false"])[0] == "true"
            return content, reference, strength, include_baseline

        if content_type.startswith("application/json"):
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1024:
                raise ValueError("Request is too large.")
            payload = json.loads(self.rfile.read(length))
            preset_index = int(payload["preset"])
            if preset_index < 0 or preset_index >= len(PRESETS):
                raise ValueError("Unknown preset.")
            preset = PRESETS[preset_index]
            content = _load_image(Path(SAMPLE_DIR) / preset["content"])
            reference = _load_image(Path(SAMPLE_DIR) / preset["reference"])
            strength = int(payload.get("strength", 100))
            include_baseline = bool(payload.get("includeBaseline", False))
            return content, reference, strength, include_baseline

        raise ValueError("Unsupported request type.")

    def _read_multipart(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            raise ValueError("The upload is empty or larger than 20 MB.")
        body = self.rfile.read(length)
        message = BytesParser(policy=default).parsebytes(
            (
                f"Content-Type: {self.headers.get('Content-Type')}\r\n"
                "MIME-Version: 1.0\r\n\r\n"
            ).encode("ascii")
            + body
        )
        fields = {}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            payload = part.get_payload(decode=True)
            if part.get_filename():
                fields[name] = Image.open(io.BytesIO(payload)).convert("RGB")
            else:
                fields[name] = [payload.decode("utf-8")]
        if "content" not in fields or "reference" not in fields:
            raise ValueError("Both content and reference images are required.")
        return fields


class MoodTransferServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, application):
        super().__init__(address, MoodTransferHandler)
        self.application = application
        self.running = True


def main(view="demo"):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--view", choices=("demo", "compare"), default=view)
    args = parser.parse_args()
    application = Application()
    server = MoodTransferServer(("127.0.0.1", PORT), application)
    url = f"http://127.0.0.1:{PORT}/?view={args.view}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    webbrowser.open(url)
    print(f"Mood Transfer is running at {url}", flush=True)
    try:
        while server.running:
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
