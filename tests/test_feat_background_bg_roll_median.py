import threading

import h5py
import numpy as np
import pytest

from dcnum.feat.feat_background import bg_roll_median

from helper_methods import retrieve_data


def test_compute_median_for_slice():
    # events in shared arrays: 100
    # image shape: 5 * 7
    shared_input = np.arange(5*7).reshape(1, 5*7) * np.ones((100, 1))
    assert shared_input.size == 100 * 5 * 7
    assert np.all(shared_input[:, 0] == 0)  # pixel 0
    assert np.all(shared_input[:, 1] == 1)  # pixel 1

    shared_output = np.zeros((100, 5 * 7))

    job_slice = slice(1, 4)

    batch_size = 90
    kernel_size = 10

    bg_roll_median.compute_median_for_slice(
        shared_input=shared_input,
        shared_output=shared_output,
        job_slice=job_slice,
        output_size=batch_size,
        kernel_size=kernel_size,
    )

    # compare input and output at batch size
    assert np.all(shared_input[:90, 1:4] == shared_input[:90, 1:4])

    # sanity check with boundary values
    comp_in_b = shared_input.reshape(-1, 100)[1:4, 90:]
    comp_out_b = shared_output.reshape(-1, 100)[1:4, 90:]
    assert not np.all(comp_in_b == comp_out_b)


@pytest.mark.filterwarnings(
    "ignore::dcnum.write.writer.CreatingFileWithoutBasinWarning")
@pytest.mark.parametrize("event_count", [720, 730])  # should be independent
def test_median_map_iterator(tmp_path, event_count):
    output_path = tmp_path / "test.h5"
    # batch size: 90
    # image shape: 5 * 7
    # kernel size: 10
    input_data = np.arange(5*7).reshape(1, 5, 7) * np.ones((event_count, 1, 1))
    assert np.all(input_data[0] == input_data[1])
    assert np.all(input_data[0].flatten() == np.arange(5*7))

    with bg_roll_median.BackgroundRollMed(input_data=input_data,
                                          output_path=output_path,
                                          kernel_size=10,
                                          batch_size=90,
                                          ) as mic:
        assert len(mic.shared_input_raw) == (10 + 90) * 5 * 7

        jobs = list(mic.map_iterator())
    assert len(jobs) == 7
    assert jobs[1].start == 1 * 5
    assert jobs[1].stop == 2 * 5
    assert jobs[2].start == 2 * 5
    assert jobs[2].stop == 3 * 5
    assert jobs[6].stop == 7 * 5


@pytest.mark.filterwarnings(
    "ignore::dcnum.write.writer.CreatingFileWithoutBasinWarning")
@pytest.mark.parametrize("event_count", [720, 730])
def test_median_process_next_batch(tmp_path, event_count):
    output_path = tmp_path / "test.h5"
    # batch size: 90
    # image shape: 5 * 7
    # kernel size: 10
    input_data = np.arange(5*7).reshape(1, 5, 7) * np.ones((event_count, 1, 1))
    input_data = np.array(input_data, dtype=np.uint8)
    assert np.all(input_data[0] == input_data[1])
    assert np.all(input_data[0].flatten() == np.arange(5*7))

    with bg_roll_median.BackgroundRollMed(input_data=input_data,
                                          output_path=output_path,
                                          kernel_size=10,
                                          batch_size=90,
                                          ) as mic:
        assert len(mic.shared_input_raw) == (10 + 90) * 5 * 7

        assert mic.current_batch == 0
        assert mic.get_progress() == 0
        mic.process_next_batch()
        assert mic.get_progress() == 90 / event_count

        assert mic.current_batch == 1

    with h5py.File(output_path) as h5:
        ds = h5["events/image_bg"]
        assert ds.shape == (90, 5, 7)
        assert np.all(ds[90:] == 0), "not processed"
        assert np.all(ds[:90, 0, 0] == 0)
        assert np.all(ds[:90, 0, 1] == 1)
        assert np.all(ds[:90, 0, 2] == 2)
        assert np.all(ds[:90, 1, 0] == 7)


@pytest.mark.filterwarnings(
    "ignore::dcnum.write.writer.CreatingFileWithoutBasinWarning")
@pytest.mark.parametrize("event_count, chunk_count", [[720, 8], [730, 9]])
def test_median_process_full(tmp_path, event_count, chunk_count):
    output_path = tmp_path / "test.h5"
    # batch size: 90
    # image shape: 5 * 7
    # kernel size: 10
    input_data = np.arange(5*7).reshape(1, 5, 7) * np.ones((event_count, 1, 1))
    input_data = np.array(input_data, dtype=np.uint8)
    assert np.all(input_data[0] == input_data[1])
    assert np.all(input_data[0].flatten() == np.arange(5*7))

    with bg_roll_median.BackgroundRollMed(input_data=input_data,
                                          output_path=output_path,
                                          kernel_size=10,
                                          batch_size=90,
                                          ) as mic:
        assert len(mic.shared_input_raw) == (10 + 90) * 5 * 7
        # output array is smaller
        assert len(mic.shared_output_raw) == 90 * 5 * 7

        assert mic.current_batch == 0
        mic.process()
        assert mic.current_batch == chunk_count

    with h5py.File(output_path) as h5:
        ds = h5["events/image_bg"]
        assert ds.shape == (event_count, 5, 7)
        assert np.all(ds[:90, 0, 0] == 0)
        assert np.all(ds[:90, 0, 1] == 1)
        assert np.all(ds[:90, 0, 2] == 2)
        assert np.all(ds[:90, 1, 0] == 7)
        assert np.all(ds[690:, 0, 0] == 0)
        assert np.all(ds[690:, 0, 1] == 1)


def test_median_rollmed_full_with_file_no_time_no_frame(tmp_path):
    path_in = retrieve_data("fmt-hdf5_cytoshot_full-features_2023.zip")

    with h5py.File(path_in, "a") as h5:
        del h5["/events/image_bg"]
        del h5["/events/time"]
        del h5["/events/frame"]
        h5.attrs["imaging:frame rate"] = 5000
        assert h5["events/deform"].size == 40

    output_path = tmp_path / "test.h5"

    with bg_roll_median.BackgroundRollMed(input_data=path_in,
                                          output_path=output_path,
                                          kernel_size=8,
                                          batch_size=20,
                                          ) as bic:
        assert len(bic.shared_input_raw) == 28 * 80 * 400
        assert bic.kernel_size == 8
        # process the data
        bic.process()

    assert output_path.exists()
    with h5py.File(output_path) as h5:
        assert "image_bg" in h5["/events"]
        assert "basin_events" not in h5
        assert h5["events/image_bg"].shape == (40, 80, 400)


@pytest.mark.filterwarnings(
    "ignore::dcnum.write.writer.CreatingFileWithoutBasinWarning")
@pytest.mark.filterwarnings(
    "ignore::dcnum.write.writer.CreatingFileWithoutBasinWarning")
def test_median_rollmed_kernel_size_equals_data_size(tmp_path):
    """No rolling window is computed when the kernel spans all images"""
    event_count = 20
    kernel_size = 20
    output_path = tmp_path / "test.h5"
    rng = np.random.default_rng(42)
    input_data = rng.integers(0, 255, size=(event_count, 5, 7),
                              dtype=np.uint8)
    with bg_roll_median.BackgroundRollMed(input_data=input_data,
                                          output_path=output_path,
                                          kernel_size=kernel_size,
                                          batch_size=50,
                                          num_cpus=1,
                                          ) as bic:
        bic.process()

    with h5py.File(output_path) as h5:
        image_bg = h5["events/image_bg"][:]
    assert image_bg.shape == (event_count, 5, 7)
    assert image_bg.dtype == np.uint8
    # median of all images
    ref = np.round(np.median(input_data, axis=0))
    assert np.all(image_bg == ref[np.newaxis])


@pytest.mark.filterwarnings(
    "ignore::dcnum.write.writer.CreatingFileWithoutBasinWarning")
def test_median_rollmed_small_file(tmp_path):
    event_count = 34
    kernel_size = 200
    output_path = tmp_path / "test.h5"
    # image shape: 5 * 7
    input_data = np.arange(5*7).reshape(1, 5, 7) * np.ones((event_count, 1, 1))
    assert np.all(input_data[0] == input_data[1])
    assert np.all(input_data[0].flatten() == np.arange(5*7))
    assert np.median(np.arange(5*7)) == 17, "sanity check"

    with (pytest.raises(ValueError, match="Cannot compute background"),
          bg_roll_median.BackgroundRollMed(input_data=input_data,
                                           output_path=output_path,
                                           kernel_size=kernel_size,
                                           batch_size=1000,
                                           )):
        pass


@pytest.mark.filterwarnings(
    "ignore::dcnum.write.writer.CreatingFileWithoutBasinWarning")
def test_median_rollmed_worker(tmp_path):
    event_count = 720
    kernel_size = 100
    batch_size = 200
    output_path = tmp_path / "test.h5"
    # image shape: 5 * 7
    input_data = np.arange(5*7).reshape(1, 5, 7) * np.ones((event_count, 1, 1))
    assert np.all(input_data[0] == input_data[1])
    assert np.all(input_data[0].flatten() == np.arange(5*7))

    with bg_roll_median.BackgroundRollMed(input_data=input_data,
                                          output_path=output_path,
                                          kernel_size=kernel_size,
                                          batch_size=batch_size,
                                          ) as bic:
        # make all workers join
        bic.worker_counter.value = -1000
        [w.join() for w in bic.workers]
        bic.worker_counter.value = 0
        # create our own worker
        worker = bg_roll_median.WorkerRollMed(
            job_queue=bic.queue,
            counter=bic.worker_counter,
            shared_input=bic.shared_input_raw,
            shared_output=bic.shared_output_raw,
            kernel_size=bic.kernel_size,
            batch_size=batch_size
        )
        # run the worker in a thread
        thr = threading.Thread(target=worker.run)
        thr.start()
        # request the worker to do its thing
        bic.process()
        bic.worker_counter.value = -1000
        thr.join()

    assert output_path.exists()
    with h5py.File(output_path) as h5:
        assert len(h5["events/image_bg"]) == 720
        assert np.median(h5["events/image_bg"][0]) == 17


@pytest.mark.filterwarnings(
    "ignore::dcnum.write.writer.CreatingFileWithoutBasinWarning")
def test_median_rollmed_worker_thread(tmp_path):
    """Run the worker loop in a thread (it normally runs in a process)"""
    event_count = 720
    input_data = np.arange(5*7).reshape(1, 5, 7) * np.ones((event_count, 1, 1))
    input_data = np.array(input_data, dtype=np.uint8)
    with bg_roll_median.BackgroundRollMed(input_data=input_data,
                                          output_path=tmp_path / "test.h5",
                                          kernel_size=10,
                                          batch_size=90,
                                          num_cpus=1,
                                          ) as mic:
        # make all workers join
        mic.worker_counter.value = -1000
        [w.join() for w in mic.workers]
        mic.worker_counter.value = 0
        # create our own worker and run it in a thread
        worker = bg_roll_median.WorkerRollMed(
            job_queue=mic.queue,
            counter=mic.worker_counter,
            shared_input=mic.shared_input_raw,
            shared_output=mic.shared_output_raw,
            batch_size=mic.batch_size,
            kernel_size=mic.kernel_size)
        thr = threading.Thread(target=worker.run)
        thr.start()
        mic.process_next_batch()
        mic.worker_counter.value = -1000
        thr.join()
        assert mic.get_progress() == 90 / event_count

    with h5py.File(tmp_path / "test.h5") as h5:
        ds = h5["events/image_bg"]
        assert np.all(ds[:90, 0, 1] == 1)
        assert np.all(ds[:90, 1, 0] == 7)


class KeyboardInterruptQueue:
    """Queue whose `get` method raises KeyboardInterrupt"""
    def cancel_join_thread(self):
        pass

    def get(self, *args, **kwargs):
        raise KeyboardInterrupt


def test_median_rollmed_worker_keyboard_interrupt():
    """Workers exit silently when the user presses Ctrl+C"""
    counter = bg_roll_median.mp_spawn.Value("l", 0)
    worker = bg_roll_median.WorkerRollMed(
        job_queue=KeyboardInterruptQueue(),
        counter=counter,
        shared_input=bg_roll_median.mp_spawn.RawArray("B", (90 + 10) * 35),
        shared_output=bg_roll_median.mp_spawn.RawArray("B", 90 * 35),
        batch_size=90,
        kernel_size=10)
    # returns without error
    worker.run()
    assert counter.value == 0
