from setuptools import setup, find_packages

setup(
    name="movie-recommendation-system",
    version="1.0.0",
    description="A Machine Learning movie recommendation system with Netflix-style web interface",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(),
    install_requires=[
        "pandas>=1.3.0",
        "numpy>=1.21.0",
        "scikit-learn>=1.0.0",
        "flask>=2.0.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0"
    ],
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
)