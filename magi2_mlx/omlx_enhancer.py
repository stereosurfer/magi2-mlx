"""Pure-stdlib offline OpenAI-compatible prompt enhancer client targeting local oMLX."""
from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.request

from .prompt import json_to_compact_markdown, strip_empty

DEFAULT_OMLX_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_OMLX_MODEL = "default"
DEFAULT_MAX_TOKENS = 16384
DEFAULT_TIMEOUT = 180.0

_BUNDLED_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_UPSTREAM_PROMPTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "upstream_ref"
    / "inference"
    / "prompt_enhancement"
    / "prompts"
)
_DEFAULT_PROMPTS_DIR = (
    _BUNDLED_PROMPTS_DIR if _BUNDLED_PROMPTS_DIR.is_dir() else _UPSTREAM_PROMPTS_DIR
)

T2V_REQUIRED_KEYS: tuple[str, ...] = ("global_layer", "dynamic_layer")
I2V_REQUIRED_KEYS: tuple[str, ...] = (
    "global_caption",
    "reference_bank",
    "shot_timeline",
    "audio_event_timeline",
    "visible_text",
    "generation_requirements",
)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL | re.IGNORECASE)


class OMLXEnhancerError(RuntimeError):
    """Raised when an oMLX prompt enhancement request or response fails."""


@dataclass(frozen=True)
class PromptTaskSpec:
    """Task template and output validation spec for T2V / I2V enhancement."""

    name: str
    template_filename: str
    required_top_level_keys: tuple[str, ...]


T2V_TASK = PromptTaskSpec(
    name="t2v",
    template_filename="t2v.md",
    required_top_level_keys=T2V_REQUIRED_KEYS,
)
I2V_TASK = PromptTaskSpec(
    name="i2v",
    template_filename="i2v.md",
    required_top_level_keys=I2V_REQUIRED_KEYS,
)


def resolve_base_url(base_url: str | None = None) -> str:
    """Resolve OpenAI-compatible base URL from explicit arg or env vars."""
    raw = (
        base_url
        if base_url is not None and base_url.strip()
        else (
            os.environ.get("MAGI2_PE_BASE_URL")
            or os.environ.get("OMLX_BASE_URL")
            or DEFAULT_OMLX_BASE_URL
        )
    )
    return raw.strip().rstrip("/")


def resolve_api_key(api_key: str | None = None) -> str:
    """Resolve optional Bearer API key strictly from explicit arg or env vars."""
    if api_key is not None:
        return api_key.strip()
    return (
        os.environ.get("OMLX_API_KEY")
        or os.environ.get("MAGI2_PE_API_KEY")
        or ""
    ).strip()


def resolve_model_name(model: str | None = None) -> str:
    """Resolve target model name from explicit arg or env vars."""
    if model is not None and model.strip():
        return model.strip()
    return (
        os.environ.get("MAGI2_PE_MODEL")
        or os.environ.get("OMLX_MODEL")
        or DEFAULT_OMLX_MODEL
    ).strip()


def to_image_url(image: str | Path | bytes | Any) -> str:
    """Convert a local image path, URL, raw bytes, or PIL-like image into a URL/data URL."""
    if isinstance(image, str):
        if image.startswith(("http://", "https://", "data:")):
            return image
        path = Path(image).expanduser()
    elif isinstance(image, Path):
        path = image.expanduser()
    elif isinstance(image, (bytes, bytearray)):
        encoded = base64.b64encode(bytes(image)).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    elif hasattr(image, "convert") and hasattr(image, "save"):
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    else:
        raise TypeError(f"Unsupported image type for I2V prompt enhancement: {type(image)!r}")

    if not path.is_file():
        raise FileNotFoundError(f"I2V reference image not found: {path}")
    mime = {
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(path.suffix.lower(), "image/jpeg")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _is_primitive(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _render_md_node(
    key: str | None,
    value: Any,
    *,
    level: int,
    lines: list[str],
) -> None:
    if _is_primitive(value):
        text = "null" if value is None else ("true" if value is True else ("false" if value is False else str(value)))
        lines.append(text if key is None else f"{key}:{text}")
        return

    if isinstance(value, list):
        if not value:
            return
        if key is not None and all(_is_primitive(item) for item in value):
            inline = " | ".join(
                "null" if v is None else ("true" if v is True else ("false" if v is False else str(v)))
                for v in value
            )
            lines.append(f"{key}:{inline}")
            return
        if key is not None:
            lines.append(f"{'#' * min(level, 6)} {key}")
            lines.append("")
        for idx, item in enumerate(value, start=1):
            item_title = f"{key}{idx}" if key else f"item{idx}"
            if _is_primitive(item):
                lines.append(f"{item_title}:{item}")
            elif isinstance(item, dict):
                lines.append(f"{'#' * min(level + 1, 6)} {item_title}")
                lines.append("")
                _render_md_object(item, level=level + 2, lines=lines)
                lines.append("")
            elif isinstance(item, list):
                lines.append(f"{'#' * min(level + 1, 6)} {item_title}")
                lines.append("")
                _render_md_node(None, item, level=level + 2, lines=lines)
        return

    if isinstance(value, dict):
        if key is not None:
            lines.append(f"{'#' * min(level, 6)} {key}")
            lines.append("")
        _render_md_object(value, level=level + (1 if key is not None else 0), lines=lines)


def _render_md_object(obj: dict[str, Any], *, level: int, lines: list[str]) -> None:
    simple = [
        (k, v)
        for k, v in obj.items()
        if _is_primitive(v) or (isinstance(v, list) and all(_is_primitive(i) for i in v))
    ]
    complex_items = [
        (k, v)
        for k, v in obj.items()
        if not (_is_primitive(v) or (isinstance(v, list) and all(_is_primitive(i) for i in v)))
    ]
    first = True
    for k, v in simple + complex_items:
        if not first and isinstance(v, (dict, list)):
            if lines and lines[-1] != "":
                lines.append("")
        _render_md_node(k, v, level=level, lines=lines)
        first = False


def render_pe_markdown(data: dict[str, Any]) -> str:
    """Render structured T2V/I2V JSON output into readable Markdown matching upstream."""
    cleaned = strip_empty(data)
    if not isinstance(cleaned, dict) or not cleaned:
        return ""
    lines: list[str] = []
    for idx, (k, v) in enumerate(cleaned.items()):
        if idx > 0:
            lines.append("")
        _render_md_node(k, v, level=1, lines=lines)
    out: list[str] = []
    blanks = 0
    for line in lines:
        if line == "":
            blanks += 1
            if blanks <= 1:
                out.append(line)
        else:
            blanks = 0
            out.append(line.rstrip())
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out) + ("\n" if out else "")


def _parse_json_object(raw_text: str, task_name: str) -> dict[str, Any]:
    text = raw_text.strip()
    m = _CODE_FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        snippet = raw_text[:240].replace("\n", " ")
        raise OMLXEnhancerError(
            f"Failed to parse {task_name} PE JSON: {exc}; response={snippet!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise OMLXEnhancerError(
            f"{task_name} PE response must be a JSON object, got {type(parsed).__name__}"
        )
    return parsed


class OMLXPromptEnhancer:
    """Pure-stdlib OpenAI-compatible prompt enhancer targeting a local oMLX endpoint."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        prompts_dir: str | Path | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = 0.2,
    ) -> None:
        self.base_url = resolve_base_url(base_url)
        self.api_key = resolve_api_key(api_key)
        self.model = resolve_model_name(model)
        self.prompts_dir = Path(prompts_dir) if prompts_dir is not None else _DEFAULT_PROMPTS_DIR
        self.timeout = float(timeout)
        self.max_tokens = int(max_tokens)
        self.temperature = temperature

    def _task_spec(self, task: str) -> PromptTaskSpec:
        norm = task.strip().lower()
        if norm == "t2v":
            return T2V_TASK
        if norm == "i2v":
            return I2V_TASK
        raise ValueError(f"Unsupported prompt enhancement task: {task!r} (expected 't2v' or 'i2v')")

    def load_system_prompt(self, task: str = "t2v") -> str:
        """Load the upstream T2V or I2V prompt template markdown."""
        spec = self._task_spec(task)
        tmpl_path = self.prompts_dir / spec.template_filename
        if not tmpl_path.is_file():
            raise FileNotFoundError(f"Prompt enhancement template not found: {tmpl_path}")
        return tmpl_path.read_text(encoding="utf-8")

    def build_prompt(
        self,
        prompt: str,
        *,
        task: str = "t2v",
        variation_seed: str = "",
    ) -> str:
        """Render the upstream template with ``{user_input_text}`` and ``{variation_seed}``."""
        template = self.load_system_prompt(task)
        return (
            template.replace("{user_input_text}", prompt)
            .replace("{variation_seed}", variation_seed)
        )

    def build_messages(
        self,
        prompt: str,
        *,
        image: str | Path | bytes | Any | None = None,
        variation_seed: str = "",
    ) -> tuple[PromptTaskSpec, list[dict[str, Any]]]:
        """Build OpenAI chat-completions messages for T2V (text) or I2V (text + image_url)."""
        task = I2V_TASK if image is not None else T2V_TASK
        rendered = self.build_prompt(prompt, task=task.name, variation_seed=variation_seed)
        if image is None:
            content: str | list[dict[str, Any]] = rendered
        else:
            content = [
                {"type": "text", "text": rendered},
                {"type": "image_url", "image_url": {"url": to_image_url(image)}},
            ]
        return task, [{"role": "user", "content": content}]

    def _request_json(
        self,
        endpoint: str,
        payload: dict[str, Any] | None = None,
        *,
        method: str = "POST",
    ) -> dict[str, Any]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise OMLXEnhancerError(
                f"oMLX HTTP {exc.code} ({exc.reason}) from {url}: {err_body}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OMLXEnhancerError(f"Failed to reach oMLX endpoint {url}: {exc}") from exc

        try:
            parsed = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise OMLXEnhancerError(
                f"Invalid JSON response from {url}: {exc}; body={raw_body[:240]!r}"
            ) from exc
        if not isinstance(parsed, dict):
            raise OMLXEnhancerError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
        return parsed

    def list_models(self) -> list[str]:
        """Query ``GET /models`` on the oMLX OpenAI-compatible server."""
        resp = self._request_json("models", payload=None, method="GET")
        data = resp.get("data", [])
        if not isinstance(data, list):
            return []
        return [str(item["id"]) for item in data if isinstance(item, dict) and "id" in item]

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Send ``POST /chat/completions`` and return assistant text content."""
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
        }
        eff_temp = self.temperature if temperature is None else temperature
        if eff_temp is not None:
            payload["temperature"] = float(eff_temp)
        if response_format is not None:
            payload["response_format"] = response_format

        resp = self._request_json("chat/completions", payload=payload, method="POST")
        choices = resp.get("choices")
        if not isinstance(choices, list) or not choices:
            raise OMLXEnhancerError(f"oMLX response missing 'choices': {resp!r}")
        first = choices[0]
        if not isinstance(first, dict):
            raise OMLXEnhancerError(f"Malformed choice entry in oMLX response: {first!r}")
        msg = first.get("message")
        if not isinstance(msg, dict) or "content" not in msg:
            raise OMLXEnhancerError(f"oMLX choice missing message.content: {first!r}")
        content = msg["content"]
        if isinstance(content, list):
            parts = [str(p.get("text", "")) for p in content if isinstance(p, dict)]
            return "".join(parts)
        return "" if content is None else str(content)

    def enhance_json(
        self,
        prompt: str,
        image: str | Path | bytes | Any | None = None,
        *,
        variation_seed: str = "",
        model: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run T2V or I2V prompt enhancement and return validated JSON dict."""
        task, messages = self.build_messages(
            prompt,
            image=image,
            variation_seed=variation_seed,
        )
        raw_text = self.chat_completion(
            messages,
            model=model,
            response_format=response_format,
        )
        pe_result = _parse_json_object(raw_text, task.name)
        missing = [k for k in task.required_top_level_keys if k not in pe_result]
        if missing:
            raise OMLXEnhancerError(
                f"{task.name} PE response missing required fields {missing}: {raw_text[:240]!r}"
            )
        return pe_result

    def enhance(
        self,
        prompt: str,
        image: str | Path | bytes | Any | None = None,
        *,
        variation_seed: str = "",
        model: str | None = None,
        output_format: str = "markdown",
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Enhance ``prompt`` via oMLX (I2V if ``image`` is provided, else T2V)."""
        pe_result = self.enhance_json(
            prompt,
            image=image,
            variation_seed=variation_seed,
            model=model,
            response_format=response_format,
        )
        fmt = output_format.strip().lower()
        if fmt == "json":
            return json.dumps(pe_result, ensure_ascii=False)
        if fmt == "compact_markdown":
            if "global_layer" in pe_result:
                return json_to_compact_markdown(pe_result)
            return render_pe_markdown(pe_result)
        if fmt == "markdown":
            return render_pe_markdown(pe_result)
        raise ValueError(
            f"Unsupported output_format: {output_format!r} (expected 'markdown', 'compact_markdown', or 'json')"
        )


def enhance_prompt(
    prompt: str,
    image: str | Path | bytes | Any | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    variation_seed: str = "",
    output_format: str = "markdown",
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """Convenience helper for one-shot T2V/I2V prompt enhancement via local oMLX."""
    enhancer = OMLXPromptEnhancer(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout=timeout,
    )
    return enhancer.enhance(
        prompt,
        image=image,
        variation_seed=variation_seed,
        output_format=output_format,
    )


__all__ = [
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_OMLX_BASE_URL",
    "DEFAULT_OMLX_MODEL",
    "DEFAULT_TIMEOUT",
    "I2V_REQUIRED_KEYS",
    "I2V_TASK",
    "OMLXEnhancerError",
    "OMLXPromptEnhancer",
    "PromptTaskSpec",
    "T2V_REQUIRED_KEYS",
    "T2V_TASK",
    "enhance_prompt",
    "render_pe_markdown",
    "resolve_api_key",
    "resolve_base_url",
    "resolve_model_name",
    "to_image_url",
]
