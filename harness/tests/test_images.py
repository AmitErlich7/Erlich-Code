import base64
import json

import httpx
import pytest

from erlich_code import cli
from erlich_code.images import (
    IMAGE_MODEL,
    Picture,
    extension_of,
    file_name,
    generate_image,
    save_image,
)
from erlich_code.openrouter import OpenRouterError

PNG = b"\x89PNG\r\n\x1a\n" + b"pixels" * 10


def image_reply(data=PNG, mime="image/png", **extra):
    url = f"data:{mime};base64," + base64.b64encode(data).decode()
    message = {"role": "assistant", "content": "Here it is.",
               "images": [{"type": "image_url", "image_url": {"url": url}}]}
    return {"choices": [{"message": message}], "usage": {"cost": 0.039}, **extra}


class Server(httpx.MockTransport):
    def __init__(self, status=200, body=None):
        self.requests = []

        def handle(request):
            self.requests.append(json.loads(request.content))
            return httpx.Response(status, json=image_reply() if body is None else body)

        super().__init__(handle)


def test_asks_for_an_image_and_returns_it():
    server = Server()

    picture = generate_image("key", IMAGE_MODEL, "a red kite", server)

    sent = server.requests[0]
    assert sent["model"] == IMAGE_MODEL == "google/gemini-2.5-flash-image"
    assert sent["modalities"] == ["image", "text"]
    assert sent["messages"] == [{"role": "user", "content": "a red kite"}]
    assert (picture.data, picture.extension) == (PNG, ".png")
    assert picture.cost == 0.039 and picture.note == "Here it is."


@pytest.mark.parametrize(
    "body",
    [
        {"choices": [{"message": {"content": "I cannot draw that."}}]},
        {"choices": []},
        {"choices": [{"message": {"images": [{"image_url": {"url": "https://x/y.png"}}]}}]},
        image_reply(data=b"not an image at all"),
        image_reply(data=b"\x89PNG\r\n\x1a\n" + b"x" * 10_000_001),
    ],
)
def test_a_reply_without_a_usable_image_is_an_error(body):
    with pytest.raises(OpenRouterError):
        generate_image("key", IMAGE_MODEL, "a red kite", Server(body=body))


def test_an_api_error_is_reported_with_its_message():
    server = Server(402, {"error": {"message": "Insufficient credits"}})

    with pytest.raises(OpenRouterError, match="402: Insufficient credits"):
        generate_image("key", IMAGE_MODEL, "a red kite", server)


def test_the_extension_follows_the_real_content():
    assert extension_of(PNG) == ".png"
    assert extension_of(b"\xff\xd8\xff\xe0data") == ".jpg"
    assert extension_of(b"RIFF1234WEBPdata") == ".webp"
    assert extension_of(b"<svg>") is None


def test_file_names_are_short_and_safe():
    assert file_name("A Red Kite, flying!") == "a-red-kite-flying"
    assert file_name("../../etc/passwd") == "etc-passwd"
    assert file_name("???") == "image"
    assert len(file_name("word " * 50)) <= 40


def test_saving_puts_the_image_in_assets_and_never_replaces_a_file(tmp_path):
    picture = Picture(PNG, ".png", 1.0, None, "")

    first = save_image(tmp_path, "a red kite", picture)
    second = save_image(tmp_path, "a red kite", Picture(PNG + b"2", ".png", 1.0, None, ""))

    assert (first, second) == ("assets/a-red-kite.png", "assets/a-red-kite-2.png")
    assert (tmp_path / first).read_bytes() == PNG
    assert (tmp_path / second).read_bytes() == PNG + b"2"


def test_saving_refuses_a_assets_folder_that_leads_elsewhere(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    try:
        (workspace / "assets").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not allowed here")

    with pytest.raises(OSError):
        save_image(workspace, "kite", Picture(PNG, ".png", 1.0, None, ""))
    assert list(outside.iterdir()) == []


def run_session(tmp_path, typed, server, *lines, extra=("--model", "vendor/coder")):
    typed(*lines)
    return cli.main(["--workspace", str(tmp_path), *extra], transport=server)


def test_the_command_switches_to_the_image_model_makes_the_image_and_switches_back(
    tmp_path, typed, capsys
):
    server = Server()

    run_session(tmp_path, typed, server, "/image-generate a red kite")

    out = capsys.readouterr().out
    assert [r["model"] for r in server.requests] == [IMAGE_MODEL]
    assert (tmp_path / "assets" / "a-red-kite.png").read_bytes() == PNG
    assert out.index("Model: google/gemini-2.5-flash-image (image generation)") < out.index(
        "Saved assets/a-red-kite.png"
    )
    assert out.index("Saved assets/a-red-kite.png") < out.index(
        "Model: vendor/coder (back to the model you were using)"
    )


def test_the_next_request_uses_the_model_from_before_the_image(
    tmp_path, typed, capsys
):
    server = Server()
    # Fails as a chat reply, which is fine: only the model named in it matters
    run_session(
        tmp_path, typed, server, "/model acme/other", "/image-generate a kite", "hello"
    )

    assert [r["model"] for r in server.requests] == [IMAGE_MODEL, "acme/other"]


def test_a_failed_image_still_switches_back(tmp_path, typed, capsys):
    server = Server(500, {"error": {"message": "overloaded"}})

    run_session(tmp_path, typed, server, "/image-generate a red kite", "hello")

    captured = capsys.readouterr()
    assert "500: overloaded" in captured.err
    assert not (tmp_path / "assets").exists()
    assert "Model: vendor/coder (back to the model you were using)" in captured.out
    assert [r["model"] for r in server.requests] == [IMAGE_MODEL, "vendor/coder"]


def test_the_command_needs_a_description(tmp_path, typed, capsys):
    server = Server()

    run_session(tmp_path, typed, server, "/image-generate")

    assert "Usage: /image-generate" in capsys.readouterr().out
    assert server.requests == []


def test_help_lists_the_image_command(tmp_path, typed, capsys):
    run_session(tmp_path, typed, Server(), "/help")

    assert "/image-generate" in capsys.readouterr().out
