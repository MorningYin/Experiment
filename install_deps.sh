#!/bin/bash
# 重新安装兼容的依赖版本，修复 numpy 递归错误

echo "正在重新安装兼容的依赖版本..."

# 首先卸载可能有问题的 numpy 版本
pip uninstall -y numpy

# 安装兼容的 numpy 版本（避免 2.0+）
pip install "numpy>=1.24.0,<2.0.0"

# 安装其他依赖
pip install -r requirements.txt

echo "安装完成！"
echo ""
echo "验证安装的版本："
python -c "import numpy; print(f'numpy: {numpy.__version__}')"
python -c "import torch; print(f'torch: {torch.__version__}')"
python -c "import sklearn; print(f'sklearn: {sklearn.__version__}')"







