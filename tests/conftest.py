"""Cấu hình chung cho pytest: thêm src/ vào sys.path để test import thẳng các module.

Chạy toàn bộ test từ thư mục gốc repo:  python -m pytest -q
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
