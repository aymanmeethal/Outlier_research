"""
Build script for the Cython cover tree implementation.

Usage:
    python setup.py build_ext --inplace
"""
import numpy as np
import sys
from setuptools import setup, Extension

try:
    from Cython.Build import cythonize
    USE_CYTHON = True
except ImportError:
    USE_CYTHON = False

if sys.platform == "win32":
    extra_compile_args = ['/O2', '/fp:fast', '/arch:AVX2']
else:
    extra_compile_args = ['-O3', '-ffast-math', '-march=native', '-mavx2']

if USE_CYTHON:
    extensions = [
        Extension(
            "_cover_tree",
            sources=["_cover_tree.pyx"],
            include_dirs=[np.get_include()],
            language="c++",
            extra_compile_args=extra_compile_args,
            define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
        )
    ]
    ext_modules = cythonize(
        extensions,
        compiler_directives={
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "initializedcheck": False,
            "language_level": "3",
        },
    )
else:
    raise RuntimeError(
        "Cython is required to build this package. "
        "Install it with: pip install cython"
    )

setup(
    name="cover_tree",
    ext_modules=ext_modules,
    zip_safe=False,
)
