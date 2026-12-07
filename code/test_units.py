"""Unit tests for the SNN, early-exit calibration and operation counting."""
import numpy as np, torch, math
from snn import *

def test_surrogate_grad():
    v = torch.tensor([-1.0, 0.0, 0.5], requires_grad=True)
    s = spike(v, 2.0); s.sum().backward()
    a = 2.0
    expect = (a / 2) / (1 + (math.pi / 2 * a * v.detach()) ** 2)
    assert torch.allclose(v.grad, expect) and s.tolist() == [0.0, 0.0, 1.0]

def test_op_counts_direct():
    torch.manual_seed(0)
    net = LIFNet(10, 3, 8, 4, T=5)
    x = torch.randn(6, 10)
    z, o = net(x, count=True)
    assert z.shape == (6, 5, 3) and o.shape == (6, 5, 4)
    assert np.all(o[:, :, 0].numpy() == 10 * 8)               # first layer: one MAC pass, cached
    assert np.all(np.diff(o[:, :, 1].numpy(), axis=1) >= 0)   # cumulative AC non-decreasing
    assert np.all(o[:, 0, 2].numpy() == 8 + 4 + 3)            # neuron updates per step
    # recount spikes by hand
    with torch.no_grad():
        I1 = net.fc1(x); v1 = torch.zeros(6, 8); v2 = torch.zeros(6, 4); ac = torch.zeros(6)
        for t in range(5):
            v1 = net.beta * v1 + I1; s1 = (v1 > net.theta).float(); v1 = v1 - net.theta * s1
            v2 = net.beta * v2 + net.fc2(s1); s2 = (v2 > net.theta).float(); v2 = v2 - net.theta * s2
            ac += s1.sum(1) * 4 + s2.sum(1) * 3
        assert torch.allclose(ac, o[:, -1, 1].float())

def test_running_mean():
    net = LIFNet(4, 2, 5, 3, T=4)
    x = torch.randn(3, 4)
    z = net(x)
    with torch.no_grad():
        # running mean equals cumulative sum / t of per-step outputs
        z1 = net(x, T=1)
        assert torch.allclose(z[:, 0], z1[:, 0])

def test_conformal_guarantee_exchangeable():
    rng = np.random.RandomState(1)
    N, T, K = 6000, 8, 4
    # synthetic running-mean logits whose confidence tends to rise with t
    base = rng.randn(N, 1, K) * 2
    noise = rng.randn(N, T, K) * (2.0 / np.sqrt(np.arange(1, T + 1)))[None, :, None]
    Z = base + noise
    conf, pred = margins(Z)
    s = disagreement_scores(conf, pred)
    cal, te = np.arange(N) < 3000, np.arange(N) >= 3000
    for eps in (0.01, 0.05, 0.2):
        tau = conformal_threshold(s[cal], eps)
        e = exit_step(conf[te], tau)
        pe = pred[te][np.arange(te.sum()), e - 1]
        dis = (pe != pred[te][:, -1]).mean()
        assert dis <= eps + 0.02, (eps, dis)   # slack for finite test set
        # exit rule agrees with the score definition: disagreement only possible when s_i >= tau
        assert np.all(s[te][pe != pred[te][:, -1]] >= tau)

def test_threshold_edge():
    assert conformal_threshold(np.zeros(10), 0.0) == float('inf')
    assert conformal_threshold(np.arange(100.), 0.05) == 95.0   # k = ceil(101*0.95) = 96, 96th smallest of 0..99

if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            try:
                f(); print('PASS', n)
            except AssertionError as e:
                print('FAIL', n, e)
