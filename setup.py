from setuptools import setup, find_packages

setup(
    name="bluescan-ai",
    version="1.0.0",
    description="Marine Debris Monitoring & Cleanup Optimization System",
    author="Ayush Gourav",
    license="MIT",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=open("requirements.txt").read().splitlines(),
    entry_points={
        "console_scripts": [
            "bluescan=integration.pipeline:main",
        ]
    },
)
