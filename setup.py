from setuptools import setup, find_packages

setup(
    name="stock-price-prediction",
    version="1.0.0",
    description="End-to-end ML pipeline for RELIANCE NSE stock price prediction",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "yfinance>=0.2.36",
        "pandas>=2.1.4",
        "numpy>=1.26.2",
        "scikit-learn>=1.3.2",
        "tensorflow>=2.15.0",
        "plotly>=5.18.0",
        "pyyaml>=6.0.1",
        "joblib>=1.3.2",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
    ],
)