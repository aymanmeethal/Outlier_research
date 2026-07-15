import os
import sys
import numpy
from setuptools import Extension, setup
from Cython.Build import cythonize

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "covertree_engine")
os.chdir(ENG)

if sys.platform == "win32":
    cargs = ["/O2", "/fp:fast", "/arch:AVX2"]
else:
    cargs = ["-O3", "-ffast-math", "-march=native"]

ext = Extension("hdbscan.dist_metrics", ["hdbscan/dist_metrics.pyx"],
                include_dirs=[numpy.get_include(), ENG], extra_compile_args=cargs)
setup(ext_modules=cythonize([ext], force=True, compiler_directives={"language_level": "3"}),
      script_args=["build_ext", "--inplace"])
