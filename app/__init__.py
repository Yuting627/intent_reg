# app
# Windows 下避免 open() 使用 gbk 导致 UnicodeDecodeError，入口最先加载
import app.utf8_fix  # noqa: F401