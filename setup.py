"""
Setup configuration for budget-rag-shared package.

This package contains shared modules used by both the ingestion
and chatbot-agent services.
"""

from setuptools import setup, find_packages

setup(
    name="budget-rag-shared",
    version="1.0.0",
    description="Shared modules for Budget RAG system (database, embedding, config)",
    author="Budget RAG Team",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "psycopg2-binary==2.9.9",
        "pgvector==0.3.5",
        "openai>=1.54.0",
        "boto3==1.35.77",
        "botocore==1.35.77",
        "numpy==1.26.4",
        "python-dotenv==1.0.1",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
