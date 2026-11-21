"""On macOS, torch (which ships its own libomp) and XGBoost (Homebrew's libomp) in one process
crash when torch is loaded first, and hang when torch uses several CPU threads after XGBoost
ran. So on a Mac XGBoost is loaded before torch and torch keeps one CPU thread; the networks
themselves run on MPS. Linux/Colab is not affected."""
import sys

if sys.platform == "darwin":
    import xgboost  # noqa: F401  (must be loaded before torch)
    import torch

    torch.set_num_threads(1)
