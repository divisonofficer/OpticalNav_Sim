"""A finished or flushed job of the render thread's loop keeps nothing of its scene (an evicted scene stayed in GPU
and host memory while the next one loaded)."""
import gc
import queue
import threading
import weakref

from opticalnav_sim.server import MainThreadExecutor


class Scene:
    pass


def _loop():
    made: "queue.Queue[MainThreadExecutor]" = queue.Queue()

    def run():
        ex = MainThreadExecutor()
        made.put(ex)
        ex.run_forever()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return made.get(timeout=10), thread


def _job(scene):
    def start():
        return lambda: id(scene)   # finish() holds the scene, as Renderer._start's does
    return start


def test_a_finished_job_lets_its_scene_go():
    ex, thread = _loop()
    scene = Scene()
    gone = weakref.ref(scene)
    done = ex.submit_pipelined(_job(scene))
    del scene
    done.result(timeout=10)
    ex.submit(gc.collect).result(timeout=10)
    assert ex.submit(lambda: (gc.collect(), gone())[1]).result(timeout=10) is None
    ex.jobs.put((None, None, None, False))
    thread.join(timeout=10)


def test_flush_lets_the_job_in_flight_go():
    ex, thread = _loop()
    scene = Scene()
    gone = weakref.ref(scene)
    hold = threading.Event()
    ex.submit_pipelined(lambda: (hold.wait(10), lambda: None)[1])   # so both jobs are queued before either starts
    ex.submit_pipelined(_job(scene))
    del scene

    def evict():   # the next view's start: the scene before it is in flight
        ex.flush()
        gc.collect()
        seen = gone()
        return lambda: seen

    after = ex.submit_pipelined(evict)
    hold.set()
    assert after.result(timeout=10) is None
    ex.jobs.put((None, None, None, False))
    thread.join(timeout=10)
