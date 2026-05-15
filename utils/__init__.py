"""
结构化日志工具 (Structured Logger)

提供统一的日志配置和格式化输出。
支持控制台 + 文件双输出，可选 JSON 格式。
"""

from __future__ import annotations

import logging
import sys
import os
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[str] = None,
    fmt: Optional[str] = None,
    json_output: bool = False,
) -> logging.Logger:
    """创建并返回结构化日志器.

    Args:
        name: 日志器名称 (通常用模块名)
        level: 日志级别 ("DEBUG"|"INFO"|"WARNING"|"ERROR")
        log_file: 日志文件路径 (None=仅输出到控制台)
        fmt: 自定义格式字符串
        json_output: 是否使用 JSON 格式

    Returns:
        配置好的 Logger 实例
    """
    logger = logging.getLogger(name)

    # 防止重复添加 handler
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 默认格式
    if fmt is None:
        fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_formatter = logging.Formatter(fmt, datefmt="%H:%M:%S")
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # 文件 handler (可选)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)

        if json_output:
            file_formatter = logging.Formatter(
                '{"time":"%(asctime)s","level":"%(levelname)s",'
                '"logger":"%(name)s","msg":"%(message)s"}',
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        else:
            file_formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger
