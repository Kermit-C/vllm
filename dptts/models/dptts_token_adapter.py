import numpy as np
from vllm.logger import init_logger
from threading import Lock
from multiprocessing import shared_memory

logger = init_logger(__name__)

_channel_size = 2
_max_seq_len = 2048
_max_fake_token = 10000
_real_token_num = 8
_invalid_fake_token = (0, 1)

fake_token_size = (_max_seq_len, _max_fake_token, _real_token_num)
last_gen_token_size = (_channel_size, _max_seq_len)
# 多进程间共享内存
fake_token_shm = shared_memory.SharedMemory(
    create=True, size=np.zeros(fake_token_size, dtype=np.int32).nbytes
)
last_gen_shm = shared_memory.SharedMemory(
    create=True, size=np.zeros(last_gen_token_size, dtype=np.int32).nbytes
)
gen_lock = None


def _gen_fake_token(position: int, channel: int) -> int:
    global gen_lock
    if gen_lock is None:
        gen_lock = Lock()
    _last_gen_fake_token = np.ndarray(
        last_gen_token_size, dtype=np.int32, buffer=last_gen_shm.buf
    )
    with gen_lock:
        fake_token = (_last_gen_fake_token[channel, position].item() + 1) % (
            _max_fake_token // _channel_size
        ) + (_max_fake_token // _channel_size) * channel
        while fake_token in _invalid_fake_token:
            fake_token = (fake_token + 1) % (_max_fake_token // _channel_size) + (
                _max_fake_token // _channel_size
            ) * channel
        _last_gen_fake_token[channel, position] = fake_token
        return fake_token


def set_fake_token(tokens: list[int], position: int, channel: int) -> int:
    assert len(tokens) == _real_token_num
    new_fake_token = _gen_fake_token(position, channel)
    _fake_token = np.ndarray(fake_token_size, dtype=np.int32, buffer=fake_token_shm.buf)
    _fake_token[position, new_fake_token] = np.array(tokens, dtype=np.int32)
    return new_fake_token


def get_real_tokens(fake_token: int, position: int) -> list[int]:
    # 因为 tokenizer.model 是使用的其他模型的超大 tokenizer
    # 所以有预热的超出 id 的情况
    fake_token = fake_token % _max_fake_token
    _fake_token = np.ndarray(fake_token_size, dtype=np.int32, buffer=fake_token_shm.buf)
    return _fake_token[position, fake_token].tolist()
