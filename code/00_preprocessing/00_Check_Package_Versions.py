# -*- coding: utf-8 -*-
"""
Preprocessing - Reports the Python version and installed versions of the core analysis dependencies for the manuscript Methods section.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: 00_Check_Package_Versions.py
"""
import sys
import platform

# Define the list of packages whose versions need to be checked (cnmf added)
packages_to_check = [
    "scanpy",
    "liana",
    "infercnvpy",
    "cnmf",          # <--- newly added cNMF check
    "harmonypy",
    "gprofiler",
    "lifelines",
    "sklearn",
    "pandas",
    "numpy",
    "scipy",
    "matplotlib",
    "seaborn",
    "plotly"
]

print("="*50)
print("Core runtime environment and dependency version check report for the Methods section")
print("="*50)

# 1. Print the Python version
print(f"Python Version: {platform.python_version()}")
print("-" * 50)

# 2. Check the version of each package
for pkg in packages_to_check:
    try:
        # Dynamically import the package
        module = __import__(pkg)

        # Try to get the version number (most packages use __version__)
        if hasattr(module, '__version__'):
            version = module.__version__
        else:
            version = "Installed (but unable to read the __version__ attribute directly)"

        print(f"{pkg.ljust(15)} : v{version}")

    except ImportError:
        print(f"{pkg.ljust(15)} : Not Installed")
    except Exception as e:
        print(f"{pkg.ljust(15)} : Error reading version ({e})")

print("="*50)
