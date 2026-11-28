"""모듈 A (해마 위축): from hippo import analyze"""
import os
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
from .hippo_report import analyze
