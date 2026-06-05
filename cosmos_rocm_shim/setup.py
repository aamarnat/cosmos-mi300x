from setuptools import setup, find_packages

setup(
    name="cosmos-rocm-shim",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch",
    ],
    python_requires=">=3.8",
)
