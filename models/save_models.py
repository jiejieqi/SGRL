import os
import orbax.checkpoint as ocp

try:
    print(os.path.abspath(ocp.test_utils.__file__))
except AttributeError:
    print("test_utils not found in orbax.checkpoint")