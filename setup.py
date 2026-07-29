"""
Package configuration for Multi-Modal Misinformation Detection Framework.
"""

from setuptools import setup, find_packages

setup(
    name="multimodal_misinformation",
    version="1.0.0",
    author="B.Tech Major Project Team",
    author_email="project@university.edu",
    description="A 3-stage deep learning framework for multimodal misinformation detection.",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/major-project/multimodal-misinformation",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "open_clip_torch>=2.20.0",
        "librosa>=0.10.0",
        "scikit-learn>=1.2.0",
        "flask>=2.3.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
    ],
)
