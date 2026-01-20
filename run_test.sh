#!/bin/bash

# 定义环境路径
ENV_PATH="/root/software/miniconda3/envs/fast-ocr"
PYTHON_BIN="$ENV_PATH/bin/python"

# 加入环境的 lib 路径
export LD_LIBRARY_PATH="$ENV_PATH/lib:$LD_LIBRARY_PATH"

echo "LD_LIBRARY_PATH 已设置为: $LD_LIBRARY_PATH"

# 运行测试脚本
$PYTHON_BIN test_official.py
