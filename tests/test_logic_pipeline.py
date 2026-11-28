import atexit
import errno
import json
import pathlib
import platform
import threading
import time

import h5py
import numpy as np

import pytest

from dcnum import logic, read, segm, write
from dcnum.feat import QueueEventExtractor
from dcnum.meta import ppid

from helper_methods import retrieve_data


def get_log(hd: read.hdf5_data.HDF5Data,
            startswith: str):
    """Return log entry that starts with `startswith`"""
    for key in hd.logs:
        if key.startswith(startswith):
            return hd.logs[key]
    raise KeyError(f"Log starting with {startswith} not found!")


@pytest.mark.parametrize("override_attrs,delete_keys,meas_id", [
    # standard
    [{"experiment:run identifier": "peter"},
     [],
     "peter"],
    # from metadata (input file)
    [{"experiment:run identifier": ""},
     [],
     "d5a40aed-0b6c-0412-e87c-59789fdd28d0"],
    # from metadata (input file)
    [{},
     ["experiment:run identifier"],
     "d5a40aed-0b6c-0412-e87c-59789fdd28d0"],
    # from metadata (manual)
    [{"experiment:time": "12:01",
      "experiment:date": "2024-06-23",
      "setup:identifier": "RC-peter-pan-and-friends",
      },
     ["experiment:run identifier"],
     "f0cfdc6f-93c7-c093-d135-a20f3e5bdbfa"],
    # delete everything, this should yield only the pipeline ID
    [{},
     ["setup:identifier", "experiment:time", "experiment:run identifier"],
     None],
])
def test_basin_experiment_identifier_correct(
        override_attrs, delete_keys, meas_id):
    """Make sure the measurement identifier computed by dcnum is correct"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path_out = path_orig.with_name("out.rtdc")

    # modify input file
    with h5py.File(path_orig, "a") as h5in:
        for key in override_attrs:
            h5in.attrs[key] = override_attrs[key]
        for key in delete_keys:
            if key in h5in.attrs:
                h5in.attrs.pop(key)

    job = logic.DCNumPipelineJob(path_in=path_orig,
                                 path_out=path_out,
                                 background_code="copy",
                                 segmenter_code="thresh",
                                 segmenter_kwargs={"thresh": -5},
                                 feature_kwargs={"volume": False,
                                                 "haralick": False,
                                                 "brightness": False,
                                                 },
                                 basin_strategy="tap",
                                 debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with h5py.File(path_out) as hout:
        appid = hout.attrs["pipeline:dcnum hash"]
        if meas_id is not None:
            eri_exp = f"{meas_id}_dcn-{appid[:7]}"
        else:
            eri_exp = f"dcn-{appid[:7]}"
        # this is the actual test
        assert hout.attrs["experiment:run identifier"] == eri_exp


def test_basin_strategy_drain_mapped_input():
    """When basin strategy is "drain", features are mapped from the input

    This test also makes sure that basin index mapping works for input files
    that are opened with the "index_mapping" keyword argument of HDF5Data.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path_out = path_orig.with_name("out.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    job = logic.DCNumPipelineJob(path_in=path,
                                 path_out=path_out,
                                 data_kwargs={"index_mapping": slice(2, 5)},
                                 basin_strategy="drain",
                                 debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with h5py.File(path_out) as ho, h5py.File(path) as hi:
        assert "image_bg" not in ho["events"]
        assert "image_bg" in ho["basin_events"]
        assert "image" in ho["events"]
        assert "bg_off" in ho["events"]
        assert "deform" in ho["events"]
        assert "basinmap0" in ho["events"]
        basinmap0 = np.array([2, 2, 3, 3, 4, 4, 4])
        assert np.all(ho["events/basinmap0"][:] == basinmap0)
        assert np.all(hi["events/frame"][:][basinmap0]
                      == ho["events/frame"][:])

        for feat in ho["events"]:
            assert len(ho["events"][feat]) == 7


def test_basin_strategy_drain_mapped_input_rollmed():
    """When basin strategy is "drain", features are mapped from the input

    This test also makes sure that basin index mapping works for input files
    that are opened with the "index_mapping" keyword argument of HDF5Data.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path_out = path_orig.with_name("out.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    job = logic.DCNumPipelineJob(path_in=path,
                                 path_out=path_out,
                                 background_code="rollmed",
                                 background_kwargs={"kernel_size": 80,
                                                    "batch_size": 150},
                                 data_kwargs={"index_mapping": slice(2, 5)},
                                 basin_strategy="drain",
                                 debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with h5py.File(path_out) as ho, h5py.File(path) as hi:
        assert "image_bg" in ho["events"]
        assert "basin_events" not in ho, "rollmed does not do internal basins"
        assert "bg_off" not in ho["events"], "rollmed does not do bg_off"
        assert "image" in ho["events"]
        assert "deform" in ho["events"]
        assert "basinmap0" in ho["events"]
        basinmap0 = np.array([2, 2, 3, 3, 4, 4, 4])
        assert np.all(ho["events/basinmap0"][:] == basinmap0)
        assert np.all(hi["events/frame"][:][basinmap0]
                      == ho["events/frame"][:])

        for feat in ho["events"]:
            assert len(ho["events"][feat]) == 7


def test_basin_strategy_tap():
    """When basin strategy is "tap", features are mapped from the input"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path_out = path_orig.with_name("out.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    job = logic.DCNumPipelineJob(path_in=path,
                                 path_out=path_out,
                                 background_kwargs={"kernel_size": 150},
                                 basin_strategy="tap",
                                 debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with h5py.File(path_out) as h5:
        assert h5.attrs["pipeline:dcnum background"] \
            == "sparsemed:k=150^s=1^t=0^f=0.8^o=1"
        assert "image_bg" not in h5["events"]
        assert "image_bg" in h5["basin_events"]
        assert "bg_off" in h5["events"]
        assert "deform" in h5["events"]
        # the rest of the original features are basins!
        assert "time" not in h5["events"]
        assert "image" not in h5["events"]
        for feat in h5["events"]:
            assert len(h5["events"][feat]) == 275
        # Make sure the correct basin identifier is stored
        # (must be the original identifier plus a dcn pipeline hash tag)
        assert h5.attrs["experiment:run identifier"] \
            == "d5a40aed-0b6c-0412-e87c-59789fdd28d0_dcn-3902cff"

        # The other features are accessed via basins
        hd = read.HDF5Data(h5)
        assert "image" in hd
        # Check whether the basin identifier is set correctly.
        for bn in hd.basins:
            print(bn)
            if bn["type"] == "file":
                assert bn["identifier"] \
                   == "d5a40aed-0b6c-0412-e87c-59789fdd28d0"
                break
        else:
            assert False, "Something went wrong, the basin is missing"


@pytest.mark.parametrize("basin_strategy", ["drain", "tap"])
@pytest.mark.parametrize("index_mapping", [None, slice(0, 100)])
def test_basin_strategy_tap_input(basin_strategy, index_mapping):
    """Process an output file that was created with "tap" strategy

    In dcnum 0.31.2, the features that the input file only provided
    via basins (e.g. "image" or "frame") were missing in the output.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass
    path_tap = path_orig.with_name("tap.rtdc")
    path_out = path_orig.with_name("out.rtdc")

    job1 = logic.DCNumPipelineJob(path_in=path,
                                  path_out=path_tap,
                                  basin_strategy="tap",
                                  debug=True)
    with logic.DCNumJobRunner(job=job1) as runner:
        runner.run()

    with h5py.File(path_tap) as h5:
        assert "image" not in h5["events"], "sanity check"
        assert "frame" not in h5["events"], "sanity check"

    # The log names contain the start time in seconds.
    time.sleep(1.1)

    job2 = logic.DCNumPipelineJob(path_in=path_tap,
                                  path_out=path_out,
                                  segmenter_kwargs={"thresh": -4},
                                  data_kwargs={"index_mapping": index_mapping},
                                  basin_strategy=basin_strategy,
                                  debug=True)
    with logic.DCNumJobRunner(job=job2) as runner:
        runner.run()

    with h5py.File(path_out) as h5:
        for feat in ["image", "frame"]:
            assert (feat in h5["events"]) == (basin_strategy == "drain")

    with read.HDF5Data(path) as hd_in, read.HDF5Data(path_out) as hd:
        assert len(hd) > 0
        frame_in = hd_in["frame"][:]
        assert "image" in hd
        assert "frame" in hd
        # The images must match the frame numbers
        for idx in range(len(hd)):
            idx_in = np.where(frame_in == hd["frame"][idx])[0][0]
            assert np.array_equal(hd["image"][idx], hd_in["image"][idx_in])


def test_basin_strategy_tap_rollmed():
    """When basin strategy is "tap", features are mapped from the input"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path_out = path_orig.with_name("out.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    job = logic.DCNumPipelineJob(path_in=path,
                                 path_out=path_out,
                                 background_code="rollmed",
                                 background_kwargs={"kernel_size": 150,
                                                    "batch_size": 200},
                                 basin_strategy="tap",
                                 debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with h5py.File(path_out) as h5:
        assert h5.attrs["pipeline:dcnum background"] \
            == "rollmed:k=150^b=200"
        assert "image_bg" in h5["events"]
        assert "basin_events" not in h5, "rollmed does not do internal basins"
        assert "bg_off" not in h5["events"], "rollmed does not do bg_off"
        assert "deform" in h5["events"]
        # the rest of the original features are basins!
        assert "time" not in h5["events"]
        assert "image" not in h5["events"]
        for feat in h5["events"]:
            assert len(h5["events"][feat]) == 280
        # The other features are accessed via basins
        hd = read.HDF5Data(h5)
        assert "image" in hd


def test_basin_relative_path():
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path_out = path_orig.with_name("out.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    job = logic.DCNumPipelineJob(path_in=path,
                                 path_out=path_out,
                                 background_kwargs={"kernel_size": 150},
                                 basin_strategy="tap",
                                 debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    dir_new = path_orig.parent / "another_directory"
    dir_new.mkdir()
    path_new = dir_new / path.name
    path_out_new = dir_new / path_out.name
    path.rename(path_new)
    path_out.rename(path_out_new)

    # Everything should just work, because we have relative paths in the basin.
    with h5py.File(path_out_new) as h5:
        assert h5.attrs["pipeline:dcnum background"] \
            == "sparsemed:k=150^s=1^t=0^f=0.8^o=1"
        assert "image_bg" not in h5["events"]
        assert "image_bg" in h5["basin_events"]
        assert "bg_off" in h5["events"]
        assert "deform" in h5["events"]
        # the rest of the original features are basins!
        assert "time" not in h5["events"]
        assert "image" not in h5["events"]
        for feat in h5["events"]:
            assert len(h5["events"][feat]) == 275
        # The other features are accessed via basins
        hd = read.HDF5Data(h5)
        assert "image" in hd


def test_basin_relative_path_in_with_path_out_in_other_directory(
        monkeypatch):
    """Relative `path_in` with `path_out` in a different directory"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2024.zip")
    # work with paths relative to the input directory
    monkeypatch.chdir(path_orig.parent)
    path_in = pathlib.Path(path_orig.name)
    path_out = pathlib.Path("sub") / "out.rtdc"
    path_out.parent.mkdir()

    job = logic.DCNumPipelineJob(path_in=path_in,
                                 path_out=path_out,
                                 background_kwargs={"kernel_size": 150},
                                 debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()
        assert runner.get_status()["state"] == "done"

    with h5py.File(path_out) as h5:
        assert "deform" in h5["events"]
        hd = read.HDF5Data(h5)
        assert "image" in hd


def test_chained_pipeline():
    """Test running two pipelines consecutively"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path2 = path.with_name("path_intermediate.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    job = logic.DCNumPipelineJob(path_in=path,
                                 path_out=path2,
                                 background_kwargs={"kernel_size": 150},
                                 debug=True)

    # perform the initial pipeline
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with h5py.File(path2) as h5:
        assert h5.attrs["pipeline:dcnum background"] \
            == "sparsemed:k=150^s=1^t=0^f=0.8^o=1"
        assert "image" in h5["events"]
        assert "image_bg" not in h5["events"]
        assert "image_bg" in h5["basin_events"]
        for feat in h5["events"]:
            assert len(h5["events"][feat]) == 275

    # now when we do everything again, the pipeline changes
    job2 = logic.DCNumPipelineJob(path_in=path2,
                                  path_out=path2.with_name("final_out.rtdc"),
                                  background_kwargs={"kernel_size": 250},
                                  debug=True)

    with logic.DCNumJobRunner(job=job2) as runner2:
        runner2.run()

    with h5py.File(job2["path_out"]) as h5:
        assert "deform" in h5["events"]
        assert "image" in h5["events"]
        assert "image_bg" not in h5["events"]
        assert "image_bg" in h5["basin_events"]
        assert len(h5["events/deform"]) == 285
        assert h5.attrs["pipeline:dcnum background"] \
            == "sparsemed:k=250^s=1^t=0^f=0.8^o=1"
        for feat in h5["events"]:
            assert len(h5["events"][feat]) == 285


def test_compression():
    """Compression level in job info must be honored"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path_out = path_orig.with_name("output.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    with read.HDF5Data(path) as hd:
        assert len(hd) == 200, "sanity check"

    job = logic.DCNumPipelineJob(
        path_in=path,
        path_out=path_out,
        compression="zstd-3",
        basin_strategy="drain",
    )
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with h5py.File(path_out) as h5:
        # Deformation is a new feature and should have been compressed
        # with clevel=3.
        deform = h5["events/deform"]
        deform_create_plist = deform.id.get_create_plist()
        deform_filter_args = deform_create_plist.get_filter_by_id(32015)
        assert deform_filter_args[1] == (3,)


def test_compression_redo_low():
    """Data are not recompressed when new compression level is lower"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path_mid = path_orig.with_name("middle.rtdc")
    path_out = path_orig.with_name("output.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    with read.HDF5Data(path) as hd:
        assert len(hd) == 200, "sanity check"

    job = logic.DCNumPipelineJob(
        path_in=path,
        path_out=path_mid,
        compression="zstd-4",
        basin_strategy="drain",
    )
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    job2 = logic.DCNumPipelineJob(
        path_in=path_mid,
        path_out=path_out,
        compression="zstd-3",
        basin_strategy="drain",
    )
    with logic.DCNumJobRunner(job=job2) as runner2:
        runner2.run()

    with h5py.File(path_out) as h5:
        # Since no segmentation took place in the second job, all data
        # should still have the initial compression level 4.
        deform = h5["events/deform"]
        deform_create_plist = deform.id.get_create_plist()
        deform_filter_args = deform_create_plist.get_filter_by_id(32015)
        assert deform_filter_args[1] == (4,)


def test_duplicate_pipeline():
    """Test running the same pipeline twice

    When the pipeline is run on a file that has been run with the same
    pipeline identifier, then we do not run the pipeline. Instead, we
    copy the data from the first file.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path2 = path.with_name("path_intermediate.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass
    job = logic.DCNumPipelineJob(
        path_in=path,
        path_out=path2,
        background_code="copy",
        segmenter_code="thresh",
        segmenter_kwargs={"thresh": -6,
                          "kwargs_mask": {"closing_disk": 0}},
        debug=True)
    assert job.kwargs["data_kwargs"].get("index_mapping") is None

    # perform the initial pipeline
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()
    # Sanity checks for initial job
    with read.HDF5Data(job["path_out"]) as hd:
        # Check the logs
        logdat = " ".join(get_log(hd, time.strftime("dcnum-log-%Y")))
        assert "Starting background computation" in logdat
        assert "Finished background computation" in logdat
        assert "Starting segmentation and feature extraction" in logdat
        assert "Flushing data to disk" in logdat
        assert "Finished segmentation and feature extraction" in logdat

    # get the first image for reference
    with h5py.File(path) as h5:
        im0 = h5["/events/image"][0]

    # remove all logs just to be sure nothing interferes
    with h5py.File(path2, "a") as h5:
        assert h5.attrs["pipeline:dcnum mapping"] == "0"
        assert len(h5["events/deform"]) == 395
        del h5["logs"]

    # now when we do everything again, not a thing should be done
    job2 = logic.DCNumPipelineJob(
        path_in=path2,
        path_out=path2.with_name("final_out.rtdc"),
        background_code="copy",
        segmenter_code="thresh",
        segmenter_kwargs={"thresh": -6,
                          "kwargs_mask": {"closing_disk": 0}},
        debug=True)
    with logic.DCNumJobRunner(job=job2) as runner2:
        runner2.run()
    # Real check for second run (not the `not`s [sic]!)
    with read.HDF5Data(job2["path_out"]) as hd:
        # Check the logs
        logdat = " ".join(get_log(hd, time.strftime("dcnum-log-%Y")))
        assert "Starting background computation" not in logdat
        assert "Finished background computation" not in logdat
        assert "Starting segmentation and feature extraction" not in logdat
        assert "Flushing data to disk" not in logdat
        assert "Finished segmentation and feature extraction" not in logdat

    with h5py.File(job2["path_out"]) as h5:
        assert "deform" in h5["events"]
        assert "image" in h5["events"]
        # image_bg is in "events", because the background was copied
        assert "image_bg" in h5["events"]
        assert len(h5["events/deform"]) == 395
        assert h5.attrs["pipeline:dcnum mapping"] == "0"
        assert np.all(h5["events/image"][0] == im0)


def test_duplicate_pipeline_same_second(monkeypatch):
    """Running dcnum on its own output within the same second

    In dcnum 0.31.2, this failed, because the logs of the input file
    (copied to the output file) had the same names as the new logs.
    """
    gmtime = time.gmtime()
    monkeypatch.setattr(time, "gmtime", lambda *args: gmtime)
    time_string = time.strftime("%Y-%m-%d-%H.%M.%S", time.gmtime())

    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path_out1 = path_orig.with_name("out1.rtdc")
    path_out2 = path_orig.with_name("out2.rtdc")
    for path_in, path_out in [(path_orig, path_out1),
                              (path_out1, path_out2)]:
        job = logic.DCNumPipelineJob(path_in=path_in,
                                     path_out=path_out,
                                     debug=True)
        with logic.DCNumJobRunner(job=job) as runner:
            runner.run()
        assert runner.state == "done"

    with read.HDF5Data(path_out2) as hd:
        logs = sorted(hd.logs)
        for prefix in ["dcnum-job", "dcnum-log"]:
            assert f"{prefix}-{time_string}" in logs
            assert f"{prefix}-{time_string}-1" in logs


def test_duplicate_pipeline_redo_index_mapping():
    """Test running the same pipeline twice

    When the pipeline is run on a file that has been run with the same
    pipeline identifier, then we do not run the pipeline. Instead, we
    copy the data from the first file.

    However, if something is odd, such as index mapping defined in the
    pipeline then redo the computations.
    This is the purpose of this test.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path2 = path.with_name("path_intermediate.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass
    job = logic.DCNumPipelineJob(
        path_in=path,
        path_out=path2,
        data_kwargs={"index_mapping": 10},
        background_code="copy",
        segmenter_code="thresh",
        segmenter_kwargs={"thresh": -6,
                          "kwargs_mask": {"closing_disk": 0}},
        debug=True)
    assert job.kwargs["data_kwargs"].get("index_mapping") == 10

    # perform the initial pipeline
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()
    # Sanity checks for initial job
    with read.HDF5Data(job["path_out"]) as hd:
        # Check the logs
        logdat = " ".join(get_log(hd, time.strftime("dcnum-log-%Y")))
        assert "Starting background computation" in logdat
        assert "Finished background computation" in logdat
        assert "Starting segmentation and feature extraction" in logdat
        assert "Flushing data to disk" in logdat
        assert "Finished segmentation and feature extraction" in logdat

    with h5py.File(path2, "a") as h5:
        # sanity checks
        assert h5.attrs["pipeline:dcnum mapping"] == "10"
        assert len(h5["events/deform"]) == 24
        assert h5.attrs["pipeline:dcnum yield"] == 24
        # remove all logs just to be sure nothing interferes
        del h5["logs"]
        # Modify the yield, triggering a new pipeline run
        h5.attrs["pipeline:dcnum yield"] = 111111

    # now when we do everything again, not a thing should be done
    job2 = logic.DCNumPipelineJob(
        path_in=path2,
        path_out=path2.with_name("final_out.rtdc"),

        data_kwargs={"index_mapping": 10},
        background_code="copy",
        segmenter_code="thresh",
        segmenter_kwargs={"thresh": -6,
                          "kwargs_mask": {"closing_disk": 0}},
        debug=True)
    with logic.DCNumJobRunner(job=job2) as runner2:
        runner2.run()
    # Real check for second run (not the `not`s [sic]!)
    with read.HDF5Data(job2["path_out"]) as hd:
        # Check the logs
        logdat = " ".join(get_log(hd, time.strftime("dcnum-log-%Y")))
        # Background computation is not repeated
        assert "Starting background computation" not in logdat
        assert "Finished background computation" not in logdat
        # Segmentation is repeated
        assert "Starting segmentation and feature extraction" in logdat
        assert "Flushing data to disk" in logdat
        assert "Finished segmentation and feature extraction" in logdat

    with h5py.File(job2["path_out"]) as h5:
        assert "deform" in h5["events"]
        assert "image" in h5["events"]
        # image_bg is in "events", because the background was copied
        assert "image_bg" in h5["events"]
        # We have not 24 here, because the index mapping enumerates events,
        # not frames.
        assert len(h5["events/deform"]) == 11
        assert h5.attrs["pipeline:dcnum mapping"] == "10"
        assert h5.attrs["pipeline:dcnum yield"] == 11


def test_duplicate_pipeline_redo_yield():
    """Test running the same pipeline twice

    When the pipeline is run on a file that has been run with the same
    pipeline identifier, then we do not run the pipeline. Instead, we
    copy the data from the first file.

    However, if something is odd, such as the yield of the pipeline not
    matching the data in the output file, then redo the computations.
    This is the purpose of this test.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path2 = path.with_name("path_intermediate.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass
    job = logic.DCNumPipelineJob(
        path_in=path,
        path_out=path2,
        background_code="copy",
        segmenter_code="thresh",
        segmenter_kwargs={"thresh": -6,
                          "kwargs_mask": {"closing_disk": 0}},
        debug=True)
    assert job.kwargs["data_kwargs"].get("index_mapping") is None

    # perform the initial pipeline
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()
    # Sanity checks for initial job
    with read.HDF5Data(job["path_out"]) as hd:
        # Check the logs
        logdat = " ".join(get_log(hd, time.strftime("dcnum-log-%Y")))
        assert "Starting background computation" in logdat
        assert "Finished background computation" in logdat
        assert "Starting segmentation and feature extraction" in logdat
        assert "Flushing data to disk" in logdat
        assert "Finished segmentation and feature extraction" in logdat

    with h5py.File(path2, "a") as h5:
        # sanity checks
        assert h5.attrs["pipeline:dcnum mapping"] == "0"
        assert len(h5["events/deform"]) == 395
        assert h5.attrs["pipeline:dcnum yield"] == 395
        # remove all logs just to be sure nothing interferes
        del h5["logs"]
        # Modify the yield, triggering a new pipeline run
        h5.attrs["pipeline:dcnum yield"] = 111111

    # now when we do everything again, not a thing should be done
    job2 = logic.DCNumPipelineJob(
        path_in=path2,
        path_out=path2.with_name("final_out.rtdc"),
        background_code="copy",
        segmenter_code="thresh",
        segmenter_kwargs={"thresh": -6,
                          "kwargs_mask": {"closing_disk": 0}},
        debug=True)
    with logic.DCNumJobRunner(job=job2) as runner2:
        runner2.run()
    # Real check for second run (not the `not`s [sic]!)
    with read.HDF5Data(job2["path_out"]) as hd:
        # Check the logs
        logdat = " ".join(get_log(hd, time.strftime("dcnum-log-%Y")))
        # Background computation is not repeated
        assert "Starting background computation" not in logdat
        assert "Finished background computation" not in logdat
        # Segmentation is repeated
        assert "Starting segmentation and feature extraction" in logdat
        assert "Flushing data to disk" in logdat
        assert "Finished segmentation and feature extraction" in logdat

    with h5py.File(job2["path_out"]) as h5:
        assert "deform" in h5["events"]
        assert "image" in h5["events"]
        # image_bg is in "events", because the background was copied
        assert "image_bg" in h5["events"]
        assert len(h5["events/deform"]) == 395
        assert h5.attrs["pipeline:dcnum mapping"] == "0"
        assert h5.attrs["pipeline:dcnum yield"] == 395


@pytest.mark.parametrize("index_mapping,size,mapping_out", [
    (5, 11, "5"),
    (slice(3, 5, None), 6, "3-5-n"),
    ([3, 5, 6, 7], 7, "h-6e582938"),
    (np.array([3, 5, 6, 7]), 7, "h-6e582938"),
])
def test_index_mapping_pipeline(index_mapping, size, mapping_out):
    """Test running the same pipeline twice

    When the pipeline is run on a file with the same pipeline
    identifier, data are just copied over. Nothing much fancy else.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path2 = path.with_name("path_intermediate.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass
    job = logic.DCNumPipelineJob(
        path_in=path,
        path_out=path2,
        data_kwargs={"index_mapping": index_mapping},
        background_code="copy",
        segmenter_code="thresh",
        segmenter_kwargs={"thresh": -6,
                          "kwargs_mask": {"closing_disk": 0}},
        debug=True)
    assert np.all(job.kwargs["data_kwargs"]["index_mapping"] == index_mapping)

    # perform the initial pipeline
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()
    # Sanity checks for initial job
    with read.HDF5Data(job["path_out"]) as hd:
        # Check the logs
        logdat = " ".join(get_log(hd, time.strftime("dcnum-log-%Y")))
        assert "Starting background computation" in logdat
        assert "Finished background computation" in logdat
        assert "Starting segmentation and feature extraction" in logdat
        assert "Flushing data to disk" in logdat
        assert "Finished segmentation and feature extraction" in logdat

    with h5py.File(job["path_out"]) as h5:
        assert "deform" in h5["events"]
        assert "image" in h5["events"]
        # image_bg is in "events", because the background was copied
        assert "image_bg" in h5["events"]
        assert len(h5["events/deform"]) == size
        assert h5.attrs["pipeline:dcnum mapping"] == mapping_out


@pytest.mark.parametrize("index_mapping,mapping_out", [
    (slice(190, None), "190-n-n"),
    (slice(190, 1000), "190-1000-n"),
])
def test_index_mapping_pipeline_beyond_dataset(index_mapping, mapping_out):
    """Open-ended slices are limited to the dataset size internally

    The pipeline identifier contains the mapping specified by the user.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    results = []
    for im in [index_mapping, slice(190, 200)]:
        job = logic.DCNumPipelineJob(
            path_in=path,
            path_out=path.with_name(f"out_{len(results)}.rtdc"),
            data_kwargs={"index_mapping": im},
            background_code="copy",
            segmenter_code="thresh",
            segmenter_kwargs={"thresh": -6,
                              "kwargs_mask": {"closing_disk": 0}},
            debug=True)
        with logic.DCNumJobRunner(job=job) as runner:
            runner.run()
        with h5py.File(job["path_out"]) as h5:
            results.append({
                "mapping": h5.attrs["pipeline:dcnum mapping"],
                "data": h5.attrs["pipeline:dcnum data"],
                "basinmap0": h5["events/basinmap0"][:],
                "deform": h5["events/deform"][:],
            })

    res, ref = results
    assert res["mapping"] == mapping_out
    assert res["data"].endswith(f"i={mapping_out}")
    assert ref["mapping"] == "190-200-n"
    assert len(ref["deform"])
    assert np.all(res["basinmap0"] == ref["basinmap0"])
    assert np.all(res["basinmap0"] >= 190)
    assert np.all(res["deform"] == ref["deform"])


def test_duplicate_transfer_basin_data():
    """task_transfer_basin_data should not copy basin data from input"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    path2 = path.with_name("path_intermediate.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    with write.HDF5Writer(path) as hw:
        path_basin = path.with_name("data_basin.rtdc")
        # store the basin in the original file
        hw.store_basin(name="test", paths=[path_basin], features=["peter"])
        # store the peter data in the basin
        with h5py.File(path_basin, "a") as hb:
            hb["events/peter"] = 3.14 * hw.h5["events/deform"][:]

    job = logic.DCNumPipelineJob(path_in=path, path_out=path2, debug=True)

    # perform the initial pipeline
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with h5py.File(path2) as h5:
        # The feature comes from the input file and will *not* be copied.
        # The "peter" feature is also not part of the PROTECTED_FEATURES,
        # so there should never be a "peter" feature from any input file
        # in any output file.
        assert "peter" not in h5["events"]


def test_error_file_exists():
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass
    path_out = path.with_name("test_out.rtdc")
    job = logic.DCNumPipelineJob(path_in=path,
                                 path_out=path_out,
                                 debug=True)
    path_out.touch()
    with (logic.DCNumJobRunner(job=job) as runner,
          pytest.raises(FileExistsError, match=path_out.name)):
        runner.run()


def test_error_file_exists_in_thread():
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass
    path_out = path.with_name("test_out.rtdc")
    job = logic.DCNumPipelineJob(path_in=path,
                                 path_out=path_out,
                                 debug=True)
    path_out.touch()
    runner = logic.DCNumJobRunner(job=job)
    runner.start()
    runner.join()
    assert runner.error_tb is not None
    assert "FileExistsError" in runner.error_tb


def test_error_pipeline_log_file_remains():
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    job = logic.DCNumPipelineJob(path_in=path,
                                 path_out=path.with_name("test1.rtdc"),
                                 debug=True)

    # control
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()
    assert not runner.path_log.exists(), "no log file expected"

    job2 = logic.DCNumPipelineJob(path_in=path,
                                  path_out=path.with_name("test2.rtdc"),
                                  debug=True)

    with (pytest.raises(ValueError, match="My Test Error In The Context"),
          logic.DCNumJobRunner(job=job2) as runner):
        runner.run()
        raise ValueError("My Test Error In The Context")
    # log file should still be there
    assert runner.path_log.exists(), "log file expected"


@pytest.mark.parametrize("delete_temporary_files,log_exists", [
    (None, True),
    (True, False),
    (False, True),
])
def test_error_pipeline_log_file_remains_in_thread(
        monkeypatch, delete_temporary_files, log_exists):
    """`join` must not delete the log file when the job failed

    In dcnum 0.31.2, the log file was deleted by `join`.
    """
    path = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")

    def basin_strategy_error(self):
        raise ValueError("My Test Error In The Basin Strategy")

    monkeypatch.setattr(logic.DCNumJobRunner, "task_enforce_basin_strategy",
                        basin_strategy_error)

    job = logic.DCNumPipelineJob(path_in=path,
                                 path_out=path.with_name("test_out.rtdc"),
                                 debug=True)
    runner = logic.DCNumJobRunner(job=job)
    runner.start()
    if delete_temporary_files is None:
        runner.join()
    else:
        runner.join(delete_temporary_files=delete_temporary_files)
    assert runner.state == "error"
    assert "My Test Error In The Basin Strategy" in runner.error_tb
    assert runner.path_log.exists() == log_exists


def test_pipeline_log_file_deleted_in_thread():
    path = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    job = logic.DCNumPipelineJob(path_in=path,
                                 path_out=path.with_name("test_out.rtdc"),
                                 debug=True)
    runner = logic.DCNumJobRunner(job=job)
    runner.start()
    runner.join()
    assert runner.state == "done"
    assert not runner.path_log.exists(), "no log file expected"


def test_simple_pipeline_bg_off_padded_batch():
    """In dcnum 0.31.0, bg_off was ignored for padded batches

    Batches are padded for UNISegmenters with a `required_batch_size`
    when the chunk size is not a multiple of the batch size.
    """
    class SegmentThreshBatch(segm.UNISegmenter):
        mask_postprocessing = True
        mask_default_kwargs = \
            segm.segm_thresh.SegmentThresh.mask_default_kwargs
        requires_background_correction = True
        required_batch_size = 7

        @staticmethod
        def segment_algorithm(images, *,
                              thresh: float = -6):
            return images < thresh

    segm.get_available_segmenters.cache_clear()
    segm.get_segmenters.cache_clear()

    try:
        path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
        path = path_orig.with_name("input.rtdc")
        with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
            pass

        with h5py.File(path, "a") as h5:
            # artificially brighten every second frame (simulates flickering)
            images = h5["events/image"][:]
            del h5["events/image"]
            images[::2] += 5
            h5["events/image"] = images
            num_frames = len(images)

        masks = {}
        for code in ["thresh", "threshbatch"]:
            job = logic.DCNumPipelineJob(
                path_in=path,
                path_out=path.with_name(f"out_{code}.rtdc"),
                segmenter_code=code,
                segmenter_kwargs={"thresh": -6},
                debug=True,
            )
            with logic.DCNumJobRunner(job=job) as runner:
                runner.run()
            with h5py.File(job["path_out"]) as h5:
                assert np.any(np.abs(h5["events/bg_off"][:]) > 3)
                masks[code] = h5["events/mask"][:]

        # Make sure that there are padded batches.
        assert num_frames % SegmentThreshBatch.required_batch_size
        assert masks["thresh"].shape == masks["threshbatch"].shape
        assert np.all(masks["thresh"] == masks["threshbatch"])
    finally:
        del SegmentThreshBatch
        segm.get_available_segmenters.cache_clear()
        segm.get_segmenters.cache_clear()


def test_get_status():
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass
    job = logic.DCNumPipelineJob(path_in=path, debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        assert runner.get_status() == {
            "progress": 0,
            "segm rate": 0,
            "state": "init",
        }
        runner.run()
        final_status = runner.get_status()
        assert final_status["progress"] == 1
        assert final_status["segm rate"] > 0
        assert final_status["state"] == "done"


def test_get_status_progress_cleanup():
    """In dcnum < 0.31.1, plumbing progress was counted twice"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    job = logic.DCNumPipelineJob(path_in=path_orig, debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()
        # Pretend we are still cleaning up after plumbing
        runner.state = "cleanup"
        progress = runner.get_status()["progress"]
        assert 0.9 < progress < 1


def test_invalid_events():
    path = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")

    # Modify the file and introduce an invalid event
    with h5py.File(path, "a") as h5:
        h5["events/image"][0, 40, 220:232] = 90

    job = logic.DCNumPipelineJob(
        path_in=path,
        debug=True,
        segmenter_kwargs={"kwargs_mask": {"closing_disk": 0}},
    )

    with logic.DCNumJobRunner(job=job) as runner:
        assert len(runner.draw) == 40
        runner.run()

        assert job["path_out"].exists(), "output file must exist"
        assert runner.path_temp_in.exists(), "tmp input still exists"

    assert not runner.path_temp_in.exists(), "tmp input file mustn't exist"
    assert not runner.path_temp_out.exists(), "tmp out file must not exist"

    with read.HDF5Data(job["path_out"]) as hd:
        log_string = "".join(list(hd.logs.values())[1])
        assert "Encountered 1 invalid masks" in log_string
        assert "Encountered problem in feature extraction" not in log_string


def test_logs_in_pipeline():
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    job = logic.DCNumPipelineJob(path_in=path, debug=True)

    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with read.HDF5Data(job["path_out"]) as hd:
        # Check the logs
        logdat = " ".join(get_log(hd, time.strftime("dcnum-log-%Y")))
        assert "Starting background computation" in logdat
        assert "Finished background computation" in logdat
        assert "Starting segmentation and feature extraction" in logdat
        assert "Flushing data to disk" in logdat
        assert "Finished segmentation and feature extraction" in logdat
        assert "Run duration" in logdat

        jobdat = " ".join(get_log(hd, time.strftime("dcnum-job-%Y")))
        assert "identifiers" in jobdat
        jobinfo = json.loads(
            "\n".join(get_log(hd, time.strftime("dcnum-job-%Y"))))
        assert jobinfo["python"]["libraries"]["numpy"] == np.__version__
        assert jobinfo["python"]["version"] == platform.python_version()
        assert jobinfo["system"]["name"] == platform.system()


def test_no_events_found():
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    # Set image data to zero (no events)
    with h5py.File(path, "a") as h5:
        zeros = np.zeros_like(h5["events/image"][:])
        del h5["events/image"]
        h5["events/image"] = zeros

    job = logic.DCNumPipelineJob(path_in=path, debug=True)

    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with read.HDF5Data(job["path_out"]) as hd:
        assert len(hd) == 0
        # Check the logs
        logdat = " ".join(get_log(hd, time.strftime("dcnum-log-%Y")))
        assert "No events found" in logdat


def test_simple_pipeline_load_error(monkeypatch):
    """A data loading error must stop the pipeline

    In dcnum 0.31.2, the error was logged and loading was retried
    indefinitely (the pipeline hung).
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")

    def load_error(self, idx):
        raise OSError(f"Cannot load chunk {idx}")

    monkeypatch.setattr(logic.chunk_slot.ChunkSlot, "load", load_error)

    job = logic.DCNumPipelineJob(path_in=path_orig, debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.start()
        runner.join(timeout=60)
        assert not runner.is_alive()
        assert runner.state == "error"
        assert "Universal worker failed" in runner.error_tb
    assert not job["path_out"].exists()


def test_simple_pipeline_feature_extraction_error(monkeypatch):
    """An unexpected feature extraction error must stop the pipeline

    In dcnum 0.31.2, the error was logged and the frame was never sent
    to the writer (the pipeline hung).
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    process_label_orig = QueueEventExtractor.process_label

    def process_label_error(self, index):
        if index == 5:
            raise ValueError("Unexpected error in frame 5")
        return process_label_orig(self, index=index)

    monkeypatch.setattr(QueueEventExtractor, "process_label",
                        process_label_error)

    job = logic.DCNumPipelineJob(path_in=path_orig, debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.start()
        runner.join(timeout=60)
        assert not runner.is_alive()
        assert runner.state == "error"
        assert "Universal worker failed" in runner.error_tb
    assert not job["path_out"].exists()


def test_simple_pipeline_spawn_error(monkeypatch):
    """Universal workers that fail to spawn must stop the pipeline

    In dcnum 0.31.2, the runner returned silently in the "segmentation"
    state and the writer kept running.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")

    def start_never(self):
        pass

    monkeypatch.setattr(logic.universal_worker.UniversalWorkerThread,
                        "start", start_never)

    job = logic.DCNumPipelineJob(path_in=path_orig, debug=True,
                                 num_procs=1)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.start()
        runner.join(timeout=60)
        assert not runner.is_alive()
        assert runner.state == "error"
        assert "Universal workers failed to spawn" in runner.error_tb
    assert not job["path_out"].exists()
    assert not [t for t in threading.enumerate()
                if isinstance(t, write.QueueWriterThread)]


def test_simple_pipeline_slow_spawn(monkeypatch):
    """Universal workers that take long to start must not stop the pipeline

    Up to dcnum 0.31.3, the runner waited only 10 s per universal worker
    for the workers to start and then stopped the pipeline with
    "Universal workers failed to spawn" (e.g. on a slow system or when
    the worker processes were suspended).
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    start_orig = logic.universal_worker.UniversalWorkerThread.start

    def start_slow(self):
        time.sleep(12)
        start_orig(self)

    monkeypatch.setattr(logic.universal_worker.UniversalWorkerThread,
                        "start", start_slow)

    job = logic.DCNumPipelineJob(path_in=path_orig, debug=True,
                                 num_procs=1)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()
        assert runner.state == "done"
        assert runner.error_tb is None
    assert job["path_out"].exists()


def test_simple_pipeline_write_error(monkeypatch):
    """An error when writing to the output file must stop the pipeline

    In dcnum 0.31.2, the error was logged and the pipeline finished
    with an incomplete output file.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    store_feature_chunk_orig = write.HDF5Writer.store_feature_chunk

    def store_error(self, feat, data, group_name="events"):
        if isinstance(threading.current_thread(), write.ChunkWriter):
            raise OSError(errno.ENOSPC, "No space left on device")
        return store_feature_chunk_orig(self, feat, data, group_name)

    monkeypatch.setattr(write.HDF5Writer, "store_feature_chunk",
                        store_error)

    job = logic.DCNumPipelineJob(path_in=path_orig, debug=True)
    with logic.DCNumJobRunner(job=job) as runner:
        runner.start()
        runner.join(timeout=60)
        assert not runner.is_alive()
        assert runner.state == "error"
        assert "Writer failed" in runner.error_tb
    assert not job["path_out"].exists()


@pytest.mark.parametrize("debug", [True, False])
def test_simple_pipeline(debug):
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    with read.HDF5Data(path) as hd:
        assert len(hd) == 200, "sanity check"

    # this is the default pipeline
    gen_id = ppid.DCNUM_PPID_GENERATION
    dat_id = "hdf:p=0.2645^i=0"
    bg_id = "sparsemed:k=200^s=1^t=0^f=0.8^o=1"
    seg_id = "thresh:t=-6:cle=1^f=1^clo=0"
    feat_id = "legacy:b=1^h=1^v=1"
    gate_id = "norm:o=0^s=10"
    jobid = f"{gen_id}|{dat_id}|{bg_id}|{seg_id}|{feat_id}|{gate_id}"

    job = logic.DCNumPipelineJob(
        path_in=path,
        debug=debug,
        segmenter_kwargs={"kwargs_mask": {"closing_disk": 0}},
    )
    assert job.get_ppid() == jobid

    with logic.DCNumJobRunner(job=job) as runner:
        assert len(runner.draw) == 200
        runner.run()

        assert job["path_out"].exists(), "output file must exist"
        assert runner.path_temp_in.exists(), "tmp input still exists"

    assert not runner.path_temp_in.exists(), "tmp input file mustn't exist"
    assert not runner.path_temp_out.exists(), "tmp out file must not exist"

    with read.HDF5Data(job["path_out"]) as hd:
        assert "image" in hd
        assert "image_bg" in hd
        assert "deform" in hd
        assert "inert_ratio_prnc" in hd
        assert len(hd) == 395
        assert hd["nevents"][0] == 1
        assert hd["nevents"][1] == 2
        assert np.all(hd["nevents"][:11] == [1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3])
        assert np.all(hd["frame"][:11] == [1, 2, 2, 4, 4, 5, 5, 5, 6, 6, 6])
        assert np.allclose(hd["area_um"][2], 36.694151125,
                           atol=0.5, rtol=0)
        assert np.allclose(hd["deform"][2], 0.29053587689236526,
                           atol=0.001, rtol=0)

    with h5py.File(job["path_out"]) as h5:
        assert h5.attrs["pipeline:dcnum generation"] == gen_id
        assert h5.attrs["pipeline:dcnum data"] == dat_id
        assert h5.attrs["pipeline:dcnum background"] == bg_id
        assert h5.attrs["pipeline:dcnum segmenter"] == seg_id
        assert h5.attrs["pipeline:dcnum feature"] == feat_id
        assert h5.attrs["pipeline:dcnum gate"] == gate_id
        assert h5.attrs["pipeline:dcnum yield"] == 395
        assert h5.attrs["experiment:event count"] == 395
        pp_hash = h5.attrs["pipeline:dcnum hash"]
        # test for general metadata
        assert h5.attrs["experiment:sample"] == "data"
        assert h5.attrs["experiment:date"] == "2022-04-21"
        assert h5.attrs["experiment:run identifier"] == \
            (f"d5a40aed-0b6c-0412-e87c-59789fdd28d0_"
             f"dcn-{pp_hash[:7]}")


@pytest.mark.parametrize("debug", [True, False])
def test_simple_pipeline_bg_off(debug):
    h5path = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = h5path.with_name("test.hdf5")
    with read.concatenated_hdf5_data(101 * [h5path], path_out=path):
        # This creates HDF5 chunks of size 32. Total length is 400.
        # There will be one "remainder" chunk of size `400 % 32 = 16`.
        pass

    with h5py.File(path) as h5:
        assert "bg_off" not in h5["events"]

    job = logic.DCNumPipelineJob(
        path_in=path,
        debug=debug,
    )

    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with h5py.File(job["path_out"]) as h5:
        assert "bg_off" in h5["events"]
        assert len(h5["events/bg_off"]) == 5555
        assert np.allclose(h5["events/bg_off"][0], -0.3795000000000073,
                           atol=1e-8, rtol=0)
        assert np.allclose(h5["events/bg_off"][5554], -0.17625000000001023,
                           atol=1e-8, rtol=0)


def test_simple_pipeline_bg_off_thresh_segmenter():
    """In dcnum < 0.27.0, incorrect bg_off was used for bg correction

    https://github.com/DC-analysis/dcnum/issues/47

    This only applied to indices beyond the first chunk.
    This only applied to segmentation, not feature extraction.
    """
    h5path = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = h5path.with_name("test.hdf5")
    with read.concatenated_hdf5_data(101 * [h5path], path_out=path):
        # This creates HDF5 chunks of size 32. Total length is 400.
        # There will be one "remainder" chunk of size `400 % 32 = 16`.
        pass

    with h5py.File(path, "a") as h5:
        assert "bg_off" not in h5["events"]

        # artificially modify the images for a few frames
        # (simulates flickering).
        images = h5["events/image"][:]
        # misuse the persistent temperature feature for tracking
        temp = np.zeros(images.shape[0])
        del h5["events/image"]
        images[1000] = images[10]
        flicker_idx = [10, 130, 1000, 3001, 3999, 4024]
        for idx in flicker_idx:
            images[idx] += 5
            temp[idx] = idx
        h5["events/image"] = images
        h5["events/temp"] = temp

    job = logic.DCNumPipelineJob(
        path_in=path,
        segmenter_code="thresh",
        segmenter_kwargs={"thresh": -6},
        debug=True,
    )

    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    segmenter = segm.segm_thresh.SegmentThresh(thresh=-6)

    with read.HDF5Data(job["path_out"]) as hd:
        assert "bg_off" in hd
        for idx in flicker_idx:
            fidx = np.where(hd["temp"] == idx)[0]
            print(idx, fidx)
            assert len(fidx), "make sure we have something to test against"

            # sanity check for mask
            labels_sc = segmenter.segment_single_with_labeling(
                image=hd.image_corr[fidx[0]+10],
                bg_off=hd["bg_off"][fidx[0]+10])
            for ii in range(1, np.max(labels_sc) + 1):
                if np.all((labels_sc == ii) == hd["mask"][fidx[0] + 10]):
                    break
            else:
                assert False, f"Sanity mask {fidx[0] + 10} not matching"

            # check the masks by reproducing the segmentation
            labels = segmenter.segment_single_with_labeling(
                image=hd.image_corr[fidx[0]],
                bg_off=hd["bg_off"][fidx[0]])

            for fid in fidx:
                # check the mask
                for ii in range(1, np.max(labels)+1):
                    if np.all((labels == ii) == hd["mask"][fid]):
                        break
                else:
                    assert False, f"Mask {fid} not matching"

                # check the features as well
                assert hd["bg_off"][fid] > 3.8

                # sanity check for features
                assert abs(hd["bg_off"][fid-10]) < 1.5
                assert abs(hd["bg_off"][fid+10]) < 1.5


@pytest.mark.parametrize("debug", [True, False])
def test_pipeline_duplicate_images(debug):
    """Make sure that duplicate images are not analyzed twice"""
    h5path = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = h5path.with_name("test.hdf5")
    with read.concatenated_hdf5_data(101 * [h5path], path_out=path):
        # This creates HDF5 chunks of size 32. Total length is 400.
        # There will be one "remainder" chunk of size `400 % 32 = 16`.
        pass

    with h5py.File(path, "a") as h5:
        # first, make sure all images are unique
        images = h5["events/image"][:]
        counter = 0
        index = [0, 0]
        for ii in range(len(images)):
            counter += 1
            images[ii][index] += counter
            if counter > 10:
                counter = 0
                index[0] += 1
                if index[0] > 50:
                    index[0] = 0
                    index[1] += 1
            print(counter, index)

        # Then, make a few of the images non-unique
        frames = np.arange(4040)
        same_indices = [500, 1000, 1999, 3001, 4000, 4020, 4039]
        valid_image = images[20]

        for idx in same_indices:
            frames[idx] = frames[idx-1]
            images[idx] = valid_image
            images[idx-1] = valid_image

        # write the modified data to the file
        del h5["events/frame"]
        h5["events/frame"] = frames
        del h5["events/image"]
        h5["events/image"] = images

    job = logic.DCNumPipelineJob(
        path_in=path,
        # Use rolling-median background correction, so we don't have
        # different values of "bg_off".
        background_code="rollmed",
        debug=debug,
    )
    with logic.DCNumJobRunner(job=job) as runner:
        # make sure the chunk size is set to 1000
        # (important for the indices that we chose)
        assert runner.dtin.image.chunk_size == 1000
        runner.run()

    with h5py.File(job["path_out"]) as h5:

        for idx in same_indices:
            fri = frames[idx]
            # where are these frames
            loc = np.where(h5["events/frame"][:] == fri)[0]
            print("expecting duplicate frame at", idx, fri, loc)
            assert len(loc) == 3
            area_um = h5["events/area_um"][:][loc]
            assert len(area_um) == 3
            assert np.all(np.sort(area_um) == np.unique(area_um))


@pytest.mark.parametrize("basin_strategy", ["drain", "tap"])
def test_pipeline_one_event_per_frame_sparsemed(basin_strategy):
    """Internal sparsemed basin when output events match input frames

    When there is exactly one event per frame, "basinmap0" is not
    stored in the output file and "basinmap1" must be one-dimensional.
    """
    h5path = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = h5path.with_name("one_event_per_frame.rtdc")
    size = 60
    yy, xx = np.mgrid[0:80, 0:250]
    images = np.full((size, 80, 250), 100, dtype=np.uint8)
    for ii in range(size):
        cx = 40 + (ii * 3) % 170
        images[ii][((xx - cx) / 12) ** 2 + ((yy - 40) / 8) ** 2 < 1] = 50
    with h5py.File(h5path) as h5_src, h5py.File(path, "w") as h5:
        h5.attrs.update(h5_src.attrs)
        h5.attrs["experiment:event count"] = size
        h5["events/image"] = images
        h5["events/frame"] = np.arange(size) + 1
        h5["events/time"] = np.arange(size) * 0.01

    job = logic.DCNumPipelineJob(
        path_in=path,
        background_code="sparsemed",
        background_kwargs={"kernel_size": 20, "split_time": 0.1},
        segmenter_code="thresh",
        segmenter_kwargs={"thresh": -6},
        basin_strategy=basin_strategy,
        debug=True,
    )
    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with h5py.File(job["path_out"]) as h5:
        assert h5["events/deform"].shape == (size,)
        assert h5["events/basinmap1"].shape == (size,)

    with read.HDF5Data(job["path_out"]) as hd:
        assert len(hd) == size
        assert hd["image_bg"][0].shape == (80, 250)
        assert hd["image_bg"][:].shape == (size, 80, 250)


@pytest.mark.parametrize("debug", [True, False])
def test_simple_pipeline_no_offset_correction(debug):
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    with read.HDF5Data(path) as hd:
        assert len(hd) == 200, "sanity check"

    # this is the default pipeline
    gen_id = ppid.DCNUM_PPID_GENERATION
    dat_id = "hdf:p=0.2645^i=0"
    bg_id = "sparsemed:k=200^s=1^t=0^f=0.8^o=0"
    seg_id = "thresh:t=-6:cle=1^f=1^clo=0"
    feat_id = "legacy:b=1^h=1^v=1"
    gate_id = "norm:o=0^s=10"
    jobid = f"{gen_id}|{dat_id}|{bg_id}|{seg_id}|{feat_id}|{gate_id}"

    job = logic.DCNumPipelineJob(
        path_in=path,
        debug=debug,
        background_kwargs={"offset_correction": False},
        segmenter_kwargs={"kwargs_mask": {"closing_disk": 0}},
    )
    assert job.get_ppid() == jobid

    with logic.DCNumJobRunner(job=job) as runner:
        assert len(runner.draw) == 200
        runner.run()

        assert job["path_out"].exists(), "output file must exist"
        assert runner.path_temp_in.exists(), "tmp input still exists"

    assert not runner.path_temp_in.exists(), "tmp input file mustn't exist"
    assert not runner.path_temp_out.exists(), "tmp out file must not exist"

    with read.HDF5Data(job["path_out"]) as hd:
        assert "image" in hd
        assert "image_bg" in hd
        assert "deform" in hd
        assert "inert_ratio_prnc" in hd
        assert len(hd) == 395
        assert hd["nevents"][0] == 2
        assert np.all(hd["nevents"][:11] == [2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3])
        assert np.all(hd["frame"][:11] == [1, 1, 2, 2, 4, 4, 5, 5, 5, 6, 6])
        assert np.allclose(hd["area_um"][3], 36.694151125,
                           atol=0.5, rtol=0)
        assert np.allclose(hd["deform"][3], 0.29053587689236526,
                           atol=0.001, rtol=0)

    with h5py.File(job["path_out"]) as h5:
        assert h5.attrs["pipeline:dcnum generation"] == gen_id
        assert h5.attrs["pipeline:dcnum data"] == dat_id
        assert h5.attrs["pipeline:dcnum background"] == bg_id
        assert h5.attrs["pipeline:dcnum segmenter"] == seg_id
        assert h5.attrs["pipeline:dcnum feature"] == feat_id
        assert h5.attrs["pipeline:dcnum gate"] == gate_id
        assert h5.attrs["pipeline:dcnum yield"] == 395
        assert h5.attrs["experiment:event count"] == 395
        pp_hash = h5.attrs["pipeline:dcnum hash"]
        # test for general metadata
        assert h5.attrs["experiment:sample"] == "data"
        assert h5.attrs["experiment:date"] == "2022-04-21"
        assert h5.attrs["experiment:run identifier"] == \
            (f"d5a40aed-0b6c-0412-e87c-59789fdd28d0_"
             f"dcn-{pp_hash[:7]}")


def test_simple_pipeline_in_thread():
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    job = logic.DCNumPipelineJob(path_in=path, debug=True)

    # The context manager's __exit__ and runner.join both call runner.close()
    with logic.DCNumJobRunner(job=job) as runner:
        runner.start()
        runner.join()


@pytest.mark.parametrize("basin_strategy", ["drain", "tap"])
def test_recomputation_not_necessary_event_count(basin_strategy):
    """Event count must be preserved when the pipeline is not rerun

    In dcnum 0.31.1, running the pipeline on its own output with
    identical settings resulted in "pipeline:dcnum yield" and
    "experiment:event count" being set to zero.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass
    path_out1 = path_orig.with_name("out1.rtdc")
    path_out2 = path_orig.with_name("out2.rtdc")

    job1 = logic.DCNumPipelineJob(path_in=path,
                                  path_out=path_out1,
                                  basin_strategy=basin_strategy,
                                  debug=True)
    with logic.DCNumJobRunner(job=job1) as runner:
        runner.run()

    with h5py.File(path_out1) as h5:
        evyield = h5.attrs["pipeline:dcnum yield"]
        assert evyield > 0, "sanity check"
        assert h5.attrs["experiment:event count"] == evyield

    # The log names contain the start time in seconds.
    time.sleep(1.1)

    job2 = logic.DCNumPipelineJob(path_in=path_out1,
                                  path_out=path_out2,
                                  basin_strategy=basin_strategy,
                                  debug=True)
    with logic.DCNumJobRunner(job=job2) as runner:
        runner.run()

    with h5py.File(path_out2) as h5:
        assert h5.attrs["pipeline:dcnum yield"] == evyield
        assert h5.attrs["experiment:event count"] == evyield

    with read.HDF5Data(path_out2) as hd:
        assert len(hd) == evyield
        assert len(hd["deform"]) == evyield


@pytest.mark.parametrize("basin_strategy", ["drain", "tap"])
def test_recomputation_segmentation_only_internal_background(basin_strategy):
    """Rerun only segmentation for an input with internal "image_bg" basin

    In dcnum 0.31.1, the pipeline hung forever, because the background
    images were not accessible via the temporary input file.
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass
    path_out1 = path_orig.with_name("out1.rtdc")
    path_out2 = path_orig.with_name("out2.rtdc")

    job1 = logic.DCNumPipelineJob(path_in=path,
                                  path_out=path_out1,
                                  basin_strategy=basin_strategy,
                                  debug=True)
    with logic.DCNumJobRunner(job=job1) as runner:
        runner.run()

    with h5py.File(path_out1) as h5:
        # sparsemed background images are stored in an internal basin
        assert "image_bg" in h5["basin_events"], "sanity check"
        bg_id = h5.attrs["pipeline:dcnum background"]

    # The log names contain the start time in seconds.
    time.sleep(1.1)

    # different segmenter, same background
    job2 = logic.DCNumPipelineJob(path_in=path_out1,
                                  path_out=path_out2,
                                  segmenter_kwargs={"thresh": -4},
                                  basin_strategy=basin_strategy,
                                  debug=True)
    with logic.DCNumJobRunner(job=job2) as runner:
        runner.run()

    with h5py.File(path_out2) as h5:
        assert h5.attrs["pipeline:dcnum background"] == bg_id
        assert h5.attrs["pipeline:dcnum yield"] > 0
        assert "image_bg" in h5["basin_events"]
        basinmap0 = h5["events/basinmap0"][:]

    with read.HDF5Data(path_out1) as hd1, read.HDF5Data(path_out2) as hd2:
        assert "image_bg" in hd2
        for idx2, idx1 in enumerate(basinmap0):
            assert np.array_equal(hd2["image_bg"][idx2],
                                  hd1["image_bg"][idx1])


@pytest.mark.parametrize("attr,oldval,newbg", [
    # Changes that trigger computation of new background
    ["pipeline:dcnum generation", "1", True],
    ["pipeline:dcnum data", "hdf:p=0.2656^i=0", True],
    ["pipeline:dcnum background", "sparsemed:k=100^s=1^t=0^f=0.8^o=1", True],
    # Changes that don't trigger background computation
    ["pipeline:dcnum segmenter", "thresh:t=-1:cle=1^f=1^clo=2", False],
    ["pipeline:dcnum feature", "thresh:t=-1:cle=1^f=1^clo=2", False],
    ["pipeline:dcnum gate", "norm:o=0^s=5", False],
    ["pipeline:dcnum yield", 5000, False],
    ["pipeline:dcnum hash", "asdasd", False],
])
def test_recomputation_of_background_metadata_changed(attr, oldval, newbg):
    """Recompute background when one of these metadata change

    Background computation is only triggered when the following
    metadata do not match:
    - pipeline:dcnum generation
    - pipeline:dcnum data
    - pipeline:dcnum background
    """
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")

    # Create a concatenated output file
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    with h5py.File(path, "a") as h5:
        # marker for identifying recomputation of background
        h5["events/image_bg"][:, 0, 0] = 200

        # Set the default values
        h5.attrs["pipeline:dcnum generation"] = ppid.DCNUM_PPID_GENERATION
        h5.attrs["pipeline:dcnum data"] = "hdf:p=0.2645^i=0"
        h5.attrs["pipeline:dcnum background"] = \
            "sparsemed:k=200^s=1^t=0^f=0.8^o=1"
        h5.attrs["pipeline:dcnum segmenter"] = "thresh:t=-6:cle=1^f=1^clo=2"
        h5.attrs["pipeline:dcnum feature"] = "legacy:b=1^h=1^v=1"
        h5.attrs["pipeline:dcnum gate"] = "norm:o=0^s=10"
        h5.attrs["pipeline:dcnum yield"] = h5["events/image"].shape[0]

        if attr == "pipeline:dcnum hash":
            # set just the pipeline hash
            h5.attrs["pipeline:dcnum hash"] = oldval
        else:
            # set the test value
            h5.attrs[attr] = oldval
            # compute a valid pipeline hash
            job = logic.DCNumPipelineJob(path_in=path_orig)
            _, h5.attrs["pipeline:dcnum hash"] = job.get_ppid(ret_hash=True)

    job = logic.DCNumPipelineJob(path_in=path,
                                 debug=True)

    with logic.DCNumJobRunner(job=job) as runner:
        runner.run()

    with h5py.File(job["path_out"]) as h5:
        assert h5.attrs[attr] != oldval, "sanity check"
        if "image_bg" in h5.get("basin_events", {}):
            has_old_bg = np.all(h5["basin_events/image_bg"][:, 0, 0] == 200)
        else:
            has_old_bg = np.all(h5["events/image_bg"][:, 0, 0] == 200)
        assert has_old_bg != newbg


def test_temporary_files_atexit_registered_once():
    """In dcnum 0.31.0, atexit was called on every temporary path access"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    job = logic.DCNumPipelineJob(path_in=path_orig, debug=True)
    ncallbacks = atexit._ncallbacks()
    with logic.DCNumJobRunner(job=job) as runner:
        for _ in range(10):
            _ = runner.path_temp_in
            _ = runner.path_temp_out
        assert atexit._ncallbacks() - ncallbacks <= 2
        runner.run()
        # Other libraries may register callbacks during the run.
        ncallbacks_run = atexit._ncallbacks()
        for _ in range(10):
            _ = runner.path_temp_in
            _ = runner.path_temp_out
        assert atexit._ncallbacks() == ncallbacks_run


def test_task_background():
    """Just test this one task, without running the full job"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    with read.HDF5Data(path_orig) as hd:
        assert "image" in hd
        assert "image_bg" in hd
        assert np.allclose(np.mean(hd["image"][0]), 180.772375)
        assert np.allclose(np.mean(hd["image_bg"][0]),
                           180.4453125,
                           rtol=0,
                           atol=0.01)

    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    # this is the default pipeline
    gen_id = ppid.DCNUM_PPID_GENERATION
    dat_id = "hdf:p=0.2645^i=0"
    bg_id = "sparsemed:k=200^s=1^t=0^f=0.8^o=1"
    seg_id = "thresh:t=-6:cle=1^f=1^clo=2"
    feat_id = "legacy:b=1^h=1^v=1"
    gate_id = "norm:o=0^s=10"
    jobid = f"{gen_id}|{dat_id}|{bg_id}|{seg_id}|{feat_id}|{gate_id}"

    job = logic.DCNumPipelineJob(path_in=path, debug=True)
    assert job.get_ppid() == jobid

    with logic.DCNumJobRunner(job=job) as runner:
        assert not runner.path_temp_in.exists()
        runner.task_background()
        assert runner.path_temp_in.exists(), "running bg task creates basin"
        assert not runner.path_temp_out.exists()

        with h5py.File(runner.path_temp_in) as h5:
            assert "image" not in h5["events"], "image is in the basin file"
            image_bg = h5["basin_events/image_bg"]
            assert image_bg.attrs["dcnum ppid background"] == bg_id
            assert image_bg.attrs["dcnum ppid generation"] == gen_id

        with read.HDF5Data(runner.path_temp_in) as hd:
            assert "image" in hd, "image is in the basin file"
            assert "image_bg" in hd
            assert np.allclose(np.mean(hd["image_bg"][0]),
                               180.5675625,
                               rtol=0, atol=0.01)


def test_task_background_close_input_file_on_demand():
    """Tests whether the background task can close the input file"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    with h5py.File(path, "a") as h5:
        # marker for identifying recomputation of background
        h5["events/image_bg"][:, 0, 0] = 200

    job = logic.DCNumPipelineJob(path_in=path, debug=True)

    with logic.DCNumJobRunner(job=job) as runner:
        assert runner.dtin  # access the temporary input file
        assert runner._data_temp_in is not None

        runner.task_background()

        assert runner._data_temp_in is None
        assert runner.path_temp_in.exists()

        with read.HDF5Data(runner.path_temp_in) as hd:
            assert "image_bg" in hd
            assert "image_bg" not in hd.h5["events"]
            assert "image_bg" in hd.h5["basin_events"]


def test_task_background_data_properties():
    """.draw and .dtin should return reasonable values"""
    path_orig = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")
    path = path_orig.with_name("input.rtdc")
    with read.concatenated_hdf5_data(5 * [path_orig], path_out=path):
        pass

    with h5py.File(path, "a") as h5:
        # marker for identifying recomputation of background
        h5["events/image_bg"][:, 0, 0] = 200

    job = logic.DCNumPipelineJob(path_in=path, debug=True)

    with logic.DCNumJobRunner(job=job) as runner:
        runner.task_background()

        assert runner._data_temp_in is None
        assert runner.path_temp_in.exists()

        with read.HDF5Data(runner.path_temp_in) as hd:
            assert "image_bg" in hd
            assert "image_bg" not in hd.h5["events"]
            assert "image_bg" in hd.h5["basin_events"]

        assert "image_bg" in runner.dtin.h5["basin_events"]

        assert np.all(runner.draw.h5["events/image_bg"][:, 0, 0] == 200)
        assert not np.all(
            runner.dtin.h5["basin_events/image_bg"][:, 0, 0] == 200)
