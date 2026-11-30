import platform
import sys
import types

import hdf5plugin
import numpy as np

from dcnum.common import get_library_versions_dict, get_system_info


def test_get_library_versions_dict(monkeypatch):
    # module without `__version__`, but with a `version` submodule
    fake = types.ModuleType("dcnum_fake_library_1")
    fake.version = types.ModuleType("dcnum_fake_library_1.version")
    monkeypatch.setitem(sys.modules, "dcnum_fake_library_1", fake)
    versions = get_library_versions_dict(["numpy",
                                          "hdf5plugin",
                                          "dcnum_fake_library_1",
                                          "dcnum_does_not_exist",
                                          ])
    assert versions == {"numpy": np.__version__,
                        # hdf5plugin defines `version`, not `__version__`
                        "hdf5plugin": hdf5plugin.version,
                        "dcnum_fake_library_1": None,
                        "dcnum_does_not_exist": None,
                        }


def test_get_system_info():
    info = get_system_info(["numpy"])
    assert info["python"]["libraries"] == {"numpy": np.__version__}
    assert info["python"]["version"] == platform.python_version()
    assert info["python"]["implementation"] == \
        platform.python_implementation()
    assert info["system"]["name"] == platform.system()
    assert info["system"]["machine"] == platform.machine()
    assert sorted(info["system"].keys()) == [
        "info", "machine", "name", "release", "version"]
