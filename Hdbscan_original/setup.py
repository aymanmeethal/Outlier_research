import sys
import os
import numpy
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from Cython.Build import cythonize

if sys.platform == "win32":
    extra_compile_args = ['/O2', '/fp:fast', '/arch:AVX2']
else:
    extra_compile_args = ['-O3', '-ffast-math', '-march=native', '-mavx2']

covertree_parent = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

class CustomBuildExtCommand(build_ext):
    def run(self):
        self.include_dirs.append(numpy.get_include())
        self.include_dirs.append(covertree_parent)
        self.include_dirs.append(os.path.join(covertree_parent, "CoverTree"))
        super().run()


extensions = [
    Extension("hdbscan._hdbscan_tree", ["hdbscan/_hdbscan_tree.pyx"],
              language="c++",
              extra_compile_args=extra_compile_args),
    Extension("hdbscan._hdbscan_linkage", ["hdbscan/_hdbscan_linkage.pyx"],
              language="c++",
              extra_compile_args=extra_compile_args),
    Extension("hdbscan._hdbscan_boruvka", ["hdbscan/_hdbscan_boruvka.pyx"],
              language="c++",
              extra_compile_args=extra_compile_args,
              include_dirs=[numpy.get_include(), covertree_parent]),
    Extension("hdbscan._hdbscan_reachability", ["hdbscan/_hdbscan_reachability.pyx"],
              language="c++",
              extra_compile_args=extra_compile_args),
    Extension("hdbscan._prediction_utils", ["hdbscan/_prediction_utils.pyx"],
              language="c++",
              extra_compile_args=extra_compile_args),
    Extension("hdbscan.dist_metrics", ["hdbscan/dist_metrics.pyx"],
              language="c++",
              extra_compile_args=extra_compile_args),
]

setup(
    ext_modules=cythonize(extensions, include_path=[covertree_parent]),
    cmdclass={"build_ext": CustomBuildExtCommand},
)