import sys
import numpy
from setuptools import Extension, setup
from Cython.Build import cythonize

win = sys.platform == "win32"
if win:
    cargs = ["/O2", "/fp:fast", "/arch:AVX2", "/openmp"]
    largs = []
else:
    cargs = ["-O3", "-ffast-math", "-march=native", "-funroll-loops", "-fopenmp"]
    largs = ["-fopenmp"]

exts = [
    Extension("covertree_knn", ["covertree_knn.pyx"], include_dirs=[numpy.get_include(), "."],
              extra_compile_args=cargs, extra_link_args=largs),
    Extension("covertree_dualtree_knn", ["covertree_dualtree_knn.pyx"], include_dirs=[numpy.get_include(), "."],
              language="c++", extra_compile_args=cargs, extra_link_args=largs),
]
setup(ext_modules=cythonize(exts, compiler_directives={"language_level": "3"}, force=True),
      script_args=["build_ext", "--inplace"])
