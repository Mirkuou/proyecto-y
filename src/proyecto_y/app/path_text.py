"""Permite partir rutas largas en varias líneas."""


def wrap_path(path: str) -> str:
    zero_width = chr(0x200B)
    return path.replace("\\", "\\" + zero_width)


def wrap_free_text(text: str, each: int = 40) -> str:
    zero_width = chr(0x200B)
    return zero_width.join(text[i : i + each] for i in range(0, len(text), each))
