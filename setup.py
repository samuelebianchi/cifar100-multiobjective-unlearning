from pathlib import Path

from setuptools import find_packages, setup

here = Path(__file__).parent

setup(
    name="unlearning",
    version="1.0.0",
    description="Pareto HyperNetworks for multi-objective machine unlearning on CIFAR-100",
    long_description=(here / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=(here / "requirements.txt").read_text().split(),
)
