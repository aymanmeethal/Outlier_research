import os
import numpy
from setuptools import Extension, setup
from Cython.Build import cythonize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TIRTH = os.path.join(ROOT, "tirth")
HD = os.path.join(TIRTH, "Hdbscan_original")
os.chdir(HD)

inc = [numpy.get_include(), TIRTH]
c_mods = ["_hdbscan_tree", "_hdbscan_linkage", "_hdbscan_reachability",
          "_prediction_utils", "dist_metrics"]
exts = [Extension("hdbscan." + n, ["hdbscan/%s.pyx" % n], include_dirs=inc) for n in c_mods]
exts.append(Extension("hdbscan._hdbscan_boruvka", ["hdbscan/_hdbscan_boruvka.pyx"],
                      include_dirs=inc, language="c++"))
setup(ext_modules=cythonize(exts, include_path=[TIRTH], force=True),
      script_args=["build_ext", "--inplace"])
