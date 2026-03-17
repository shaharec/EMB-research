import torch
from ebm.samplers.langevin import LangevinSampler
from ebm.samplers.replay_buffer import ReplayBuffer


def test_langevin_output_shape(tiny_image_batch, tiny_mlp_model):
    sampler = LangevinSampler(n_steps=5, step_size=1.0)
    samples = sampler.sample(tiny_mlp_model, tiny_image_batch, n_steps=5)
    assert samples.shape == tiny_image_batch.shape


def test_langevin_clamps(tiny_image_batch, tiny_mlp_model):
    sampler = LangevinSampler(n_steps=10, step_size=1.0, clamp_min=-1.0, clamp_max=1.0)
    samples = sampler.sample(tiny_mlp_model, tiny_image_batch)
    assert samples.min() >= -1.0 - 1e-6
    assert samples.max() <= 1.0 + 1e-6


def test_replay_buffer_push_sample():
    buf = ReplayBuffer(max_size=100, replay_prob=1.0, image_shape=(3, 8, 8))
    data = torch.rand(10, 3, 8, 8)
    buf.push(data)
    assert len(buf) == 10
    sample = buf.sample(4)
    assert sample.shape == (4, 3, 8, 8)


def test_replay_buffer_cold_start():
    buf = ReplayBuffer(max_size=100, replay_prob=0.0, image_shape=(3, 8, 8))
    # Buffer is empty, should always return uniform noise
    sample = buf.sample(4)
    assert sample.shape == (4, 3, 8, 8)
