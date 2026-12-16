import multiprocessing
from multiprocessing.shared_memory import SharedMemory


def read_flag(name, pipe):
    flag = SharedMemory(name=name)
    pipe.send(int(flag.buf[0]))
    flag.close()
    pipe.close()


def test_multiprocess_cancellation_flag_and_retirement():
    from vllm_omni.diffusion.cancellation import RequestCancellationRegistry

    registry = RequestCancellationRegistry()
    name = registry.create("old-request")
    registry.cancel(["old-request"])
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=read_flag, args=(name, child))
    process.start()
    assert parent.poll(5)
    assert parent.recv() == 1
    process.join(5)
    assert process.exitcode == 0
    registry.finish("old-request")
    registry.close()
