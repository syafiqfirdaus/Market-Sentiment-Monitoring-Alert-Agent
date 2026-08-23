"""
Quick installation test for the Quant Research Agent System
"""

import sys

print("Testing Quant Research Agent Installation...")
print("=" * 60)

# Test imports
try:
    print("\n1. Testing core library imports...")
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    print("   [OK] Core libraries OK")
except ImportError as e:
    print(f"   [FAIL] Missing core library: {e}")
    sys.exit(1)

try:
    print("\n2. Testing yfinance...")
    import yfinance as yf
    print("   [OK] yfinance OK")
except ImportError as e:
    print(f"   [FAIL] yfinance not installed: {e}")
    print("   Run: pip install yfinance")
    sys.exit(1)

try:
    print("\n3. Testing agent imports...")
    from agents.main_agent import MainAgent
    from agents.data_agent import DataAgent
    from agents.feature_agent import FeatureAgent
    from agents.analysis_agent import AnalysisAgent
    from agents.visualization_agent import VisualizationAgent
    from agents.report_agent import ReportAgent
    from agents.portfolio_agent import PortfolioAgent
    from agents.multi_asset_agent import MultiAssetAgent
    from agents.ml_agent import MLAgent
    from agents.alert_agent import AlertAgent
    print("   [OK] All agents imported successfully")
except ImportError as e:
    print(f"   [FAIL] Agent import failed: {e}")
    sys.exit(1)

try:
    print("\n4. Testing tool imports...")
    from tools.data_loader import DataLoader
    from tools.indicators import TechnicalIndicators
    from tools.plotting import Plotter
    from tools.market_stream import MarketDataStreamer
    from tools.data_utils import extract_close_prices
    print("   [OK] All tools imported successfully")
except ImportError as e:
    print(f"   [FAIL] Tool import failed: {e}")
    sys.exit(1)

try:
    print("\n5. Testing utils...")
    from utils import setup_logging
    print("   [OK] Utils imported successfully")
except ImportError as e:
    print(f"   [FAIL] Utils import failed: {e}")
    sys.exit(1)

try:
    print("\n6. Initializing main agent...")
    agent = MainAgent()
    print("   [OK] Main agent initialized successfully")
except Exception as e:
    print(f"   [FAIL] Agent initialization failed: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("[OK] ALL TESTS PASSED!")
print("=" * 60)
print("\nThe Quant Research Agent system is ready to use.")
print("\nQuick start:")
print("  from agents.main_agent import MainAgent")
print("  agent = MainAgent()")
print("  results = agent.analyze(ticker='SPY', strategy='momentum')")
print("\nSee notebooks/example_usage.py for more examples.")
print("=" * 60)
