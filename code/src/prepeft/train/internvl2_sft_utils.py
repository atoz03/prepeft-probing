from __future__ import annotations

from typing import Any

from prepeft.utils.hash import ImageRef


def build_internvl2_prompt_pair(
    model: Any, get_conv_template: Any, prompt: str, answer: str, n_tiles: int
) -> tuple[str, str]:
    """
    构造 InternVL2 的 SFT 文本对：
    - prefix：到 assistant 开始但不含答案（用于 label mask）
    - full：包含答案的完整对话（用于 input_ids/labels）
    """
    question = str(prompt)
    if "<image>" not in question:
        question = "<image>\n" + question

    template = get_conv_template(model.template)
    template.system_message = model.system_message
    template.append_message(template.roles[0], question)
    template.append_message(template.roles[1], None)
    prefix = template.get_prompt()

    template2 = get_conv_template(model.template)
    template2.system_message = model.system_message
    template2.append_message(template2.roles[0], question)
    template2.append_message(template2.roles[1], str(answer))
    full = template2.get_prompt()

    img_tokens = "<img>" + "<IMG_CONTEXT>" * int(model.num_image_token) * int(n_tiles) + "</img>"
    prefix = prefix.replace("<image>", img_tokens, 1)
    full = full.replace("<image>", img_tokens, 1)
    return prefix, full


def load_image_from_ref(ref: ImageRef):
    try:
        from PIL import Image
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "未安装 pillow。请先执行："
            'cd "code" && "../.venv/bin/python" -m pip install -e ".[bench]"'
        ) from e

    import io

    raw = ref.load_bytes()
    return Image.open(io.BytesIO(raw)).convert("RGB")
