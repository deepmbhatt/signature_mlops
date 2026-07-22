from setuptools import find_packages, setup


setup(
    name="signature-verification-platform",
    version="0.1.0",
    description="Signature verification backend and shared ML package",
    packages=find_packages(where="..", include=["backend*", "ml*"]),
    package_dir={"": ".."},
    install_requires=[
        "fastapi>=0.115,<1",
        "uvicorn[standard]>=0.30,<1",
        "pydantic-settings>=2.6,<3",
        "python-multipart>=0.0.18,<1",
        "httpx>=0.27,<1",
        "pyjwt[crypto]>=2.9,<3",
        "supabase>=2.10,<3",
        "numpy>=1.26,<3",
        "pillow>=10.4,<12",
        "opencv-python-headless>=4.10,<5",
        "scipy>=1.13,<2",
        "scikit-learn>=1.5,<2",
        "torch>=2.2,<3",
        "torchvision>=0.17,<1",
        "pyyaml>=6,<7",
    ],
    extras_require={
        "dev": [
            "pytest>=8,<9",
            "pytest-asyncio>=0.24,<1",
            "ruff>=0.8,<1",
            "mypy>=1.13,<2",
        ]
    },
)