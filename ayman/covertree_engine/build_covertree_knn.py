import sys
import numpy
from setuptools import Extension, setup
from Cython.Build import cythonize

win = sys.platform == "win32"
ext = Extension(
    "covertree_knn",
    ["covertree_knn.pyx"],
    include_dirs=[numpy.get_include()],
    extra_compile_args=(["/O2", "/openmp"] if win else ["-O3", "-fopenmp"]),
    extra_link_args=([] if win else ["-fopenmp"]),
)
setup(
    ext_modules=cythonize([ext], compiler_directives={"language_level": "3"}, force=True),
    script_args=["build_ext", "--inplace"],
)
