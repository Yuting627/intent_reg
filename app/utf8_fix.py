"""
在 Windows 上避免 GBK 解码 UTF-8 文件导致 UnicodeDecodeError。
在程序入口最先 import 本模块，使未指定 encoding 的 open() 默认使用 utf-8。
"""
import builtins
import sys

if sys.platform == "win32":
    _orig_open = builtins.open

    def _open_utf8(file, mode="r", *args, **kwargs):
        if "encoding" not in kwargs and "b" not in mode:
            kwargs["encoding"] = "utf-8"
        return _orig_open(file, mode, *args, **kwargs)

    builtins.open = _open_utf8
