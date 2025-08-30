# setup.py
from setuptools import setup, find_packages

setup(
    name="myproject",
    version="0.1",
    packages=find_packages(where="."),
    install_requires=[
        # leave empty here, requirements live in requirements.txt
    ],
)
