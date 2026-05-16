"""
Minimal setup for the gen2 package.

Install in development mode:
    pip install -e .
"""

from setuptools import setup, find_packages

setup(
    name="gen2",
    version="2.0.0",
    description="Signal Diffusion Transformer V2 — broadband seismic signal generation",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "numpy",
        "scipy",
        "matplotlib",
        "tensorboard",
    ],
)
