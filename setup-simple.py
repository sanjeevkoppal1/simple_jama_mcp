#!/usr/bin/env python3
"""
Setup script for Simple JAMA MCP Server
"""

from setuptools import setup, find_packages

with open("README-simple.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="simple-jama-mcp-server",
    version="1.0.0",
    author="Claude Code Assistant",
    description="A simple MCP server for JAMA requirements with NLP search capabilities",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-repo/simple-jama-mcp-server",
    py_modules=["simple-jama-mcp-server"],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "mcp>=1.0.0",
        "requests>=2.28.0",
        "pandas>=1.5.0",
        "numpy>=1.21.0",
        "spacy>=3.4.0",
        "sentence-transformers>=2.2.0",
        "scikit-learn>=1.1.0",
        "pydantic>=1.10.0",
        "python-dotenv>=0.19.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-asyncio>=0.20.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "simple-jama-mcp=simple-jama-mcp-server:main",
        ],
    },
)