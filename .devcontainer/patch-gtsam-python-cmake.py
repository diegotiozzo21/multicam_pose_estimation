#!/usr/bin/env python3
"""Fix GTSAM 4.2.0 python/CMakeLists.txt copy destinations (wrong CMake variables)."""
from pathlib import Path

p = Path("/tmp/gtsam/python/CMakeLists.txt")
t = p.read_text()
repls = [
    (
        """foreach(util_file ${GTSAM_PYTHON_UTIL_FILES})
        configure_file(${util_file} "${GTSAM_MODULE_PATH}/utils/${test_file}" COPYONLY)
endforeach()""",
        """foreach(util_file ${GTSAM_PYTHON_UTIL_FILES})
        get_filename_component(_gtsam_util_bn ${util_file} NAME)
        configure_file(${util_file} "${GTSAM_MODULE_PATH}/utils/${_gtsam_util_bn}" COPYONLY)
endforeach()""",
    ),
    (
        """foreach(util_file ${GTSAM_PYTHON_PREAMBLE_FILES})
        configure_file(${util_file} "${GTSAM_MODULE_PATH}/preamble/${test_file}" COPYONLY)
endforeach()""",
        """foreach(util_file ${GTSAM_PYTHON_PREAMBLE_FILES})
        get_filename_component(_gtsam_preamble_bn ${util_file} NAME)
        configure_file(${util_file} "${GTSAM_MODULE_PATH}/preamble/${_gtsam_preamble_bn}" COPYONLY)
endforeach()""",
    ),
    (
        """foreach(util_file ${GTSAM_PYTHON_SPECIALIZATION_FILES})
        configure_file(${util_file} "${GTSAM_MODULE_PATH}/specializations/${test_file}" COPYONLY)
endforeach()""",
        """foreach(util_file ${GTSAM_PYTHON_SPECIALIZATION_FILES})
        get_filename_component(_gtsam_spec_bn ${util_file} NAME)
        configure_file(${util_file} "${GTSAM_MODULE_PATH}/specializations/${_gtsam_spec_bn}" COPYONLY)
endforeach()""",
    ),
]
for old, new in repls:
    if old not in t:
        raise SystemExit(
            "GTSAM python/CMakeLists.txt missing expected text; drop patch or bump GTSAM tag"
        )
    t = t.replace(old, new, 1)

old_u = """    foreach(test_file ${GTSAM_UNSTABLE_PYTHON_TEST_FILES})
        configure_file(${test_file} "${GTSAM_UNSTABLE_MODULE_PATH}/tests/${test_file}" COPYONLY)
    endforeach()"""
new_u = """    foreach(test_file ${GTSAM_UNSTABLE_PYTHON_TEST_FILES})
        get_filename_component(_gtsam_unstable_test_bn ${test_file} NAME)
        configure_file(${test_file} "${GTSAM_UNSTABLE_MODULE_PATH}/tests/${_gtsam_unstable_test_bn}" COPYONLY)
    endforeach()"""
if old_u not in t:
    raise SystemExit(
        "GTSAM python/CMakeLists.txt missing unstable test block; drop patch or bump GTSAM tag"
    )
t = t.replace(old_u, new_u, 1)
p.write_text(t)
